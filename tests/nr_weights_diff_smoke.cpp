// x64 MSVC: cl /std:c++20 /EHsc /W4 /WX /O2 tests/nr_weights_diff_smoke.cpp cabinet.lib
// Model weights difference file (OptiScaler/dlssnr/DlssNr_WeightsDiff.h): a good file rebuilds the weights byte for
// byte; a truncated, mislabelled, wrong-size, wrong-DLL, wrong-result or damaged file is refused with the right reason
// and leaves no output. Also runs the real Windows unpacker (LZMS) the forwarder uses.
#include "../OptiScaler/dlssnr/DlssNr_WeightsUnpack.h"
#include "../OptiScaler/dlssnr/DlssNr_WeightsRules.h"

#include <windows.h>
#include <compressapi.h>
#include <cstdio>

using namespace DlssNr::WeightsDiff;

static int failures = 0;
#define CHECK(c)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            printf("FAIL line %d: %s\n", __LINE__, #c);                                                                \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

using Bytes = std::vector<unsigned char>;

// A stand-in packer for the pure tests: payload stored as is (the unpack just copies)
static Unpacked CopyUnpack(const unsigned char* p, size_t n, unsigned char* out, size_t outSize)
{
    if (n != outSize)
        return { UnpackResult::Damaged, 0 };
    memcpy(out, p, n);
    return { UnpackResult::Ok, 0 };
}

// The forwarder's own unpacker (DlssNr_WeightsUnpack.h)
static Unpacked WindowsUnpack(const unsigned char* p, size_t n, unsigned char* out, size_t outSize)
{
    return UnpackLzms(p, n, out, outSize);
}

static Bytes WindowsPack(const Bytes& data)
{
    COMPRESSOR_HANDLE h = nullptr;
    CreateCompressor(COMPRESS_ALGORITHM_LZMS, nullptr, &h);
    Bytes out(data.size() + 4096);
    SIZE_T n = 0;
    const BOOL ok = Compress(h, data.data(), data.size(), out.data(), out.size(), &n);
    CloseCompressor(h);
    if (!ok)
        return {};
    out.resize(n);
    return out;
}

struct Case
{
    Bytes stock, full, file;
    uint32_t stockCrc = 0;
};

// A weights stand-in: mostly unchanged bytes, some changed (so the difference has zero runs and non-zero ones)
static Case Make(size_t size, bool windowsPack)
{
    Case c;
    c.stock.resize(size);
    c.full.resize(size);
    unsigned x = 12345;
    for (size_t i = 0; i < size; i++)
    {
        x = x * 1664525u + 1013904223u;
        c.stock[i] = (unsigned char) (x >> 24);
        c.full[i] = (i % 5 == 0) ? (unsigned char) (c.stock[i] + (x >> 16) % 7 + 1) : c.stock[i];
    }
    Bytes diff(size);
    for (size_t i = 0; i < size; i++)
        diff[i] = (unsigned char) (c.full[i] - c.stock[i]);
    const Bytes packed = windowsPack ? WindowsPack(diff) : diff;
    c.stockCrc = Crc32(c.stock.data(), size);
    c.file = MakeHeader(size, c.stockCrc, Crc32(c.full.data(), size), packed.size());
    c.file.insert(c.file.end(), packed.begin(), packed.end());
    return c;
}

static Status Run(const Case& c, const Bytes& file, const Unpack& u, Bytes& out)
{
    return Rebuild(file.data(), file.size(), c.stock.data(), c.stock.size(), c.stockCrc, u, out);
}

int main()
{
    Bytes out;
    // the CRC: the standard check value, and a length that is not a multiple of 8
    CHECK(Crc32((const unsigned char*) "123456789", 9) == 0xCBF43926u);
    CHECK(Crc32(nullptr, 0) == 0);
    // good file, stand-in packer and the real LZMS one
    {
        Case c = Make(10000, false);
        CHECK(Run(c, c.file, CopyUnpack, out) == Status::Ok && out == c.full);
        Case w = Make(300000, true);
        CHECK(!w.file.empty());
        CHECK(Run(w, w.file, WindowsUnpack, out) == Status::Ok && out == w.full);
        // the difference of unchanged bytes is zero, so a real packer makes it much smaller than the weights
        CHECK(w.file.size() < w.full.size());
    }
    Case c = Make(4096, false);
    // truncated at every length that matters
    for (size_t cut : {size_t(0), size_t(1), size_t(31), size_t(32), size_t(33), c.file.size() - 1})
    {
        Bytes f(c.file.begin(), c.file.begin() + cut);
        const Status s = Run(c, f, CopyUnpack, out);
        CHECK(s != Status::Ok && out.empty());
        if (cut < 32)
            CHECK(s == Status::TooSmall);
        else
            CHECK(s == Status::BadPayloadSize);
    }
    // extra bytes at the end
    {
        Bytes f = c.file;
        f.push_back(0);
        CHECK(Run(c, f, CopyUnpack, out) == Status::BadPayloadSize);
    }
    // wrong magic / version
    {
        Bytes f = c.file;
        f[0] ^= 1;
        CHECK(Run(c, f, CopyUnpack, out) == Status::BadMagic);
        f = c.file;
        f[4] = 2;
        CHECK(Run(c, f, CopyUnpack, out) == Status::BadVersion);
    }
    // wrong full size: smaller, larger, and a huge claim that must not be allocated
    {
        Bytes f = c.file;
        f[9] = 0; // 4096 is 0x1000: clearing the second byte makes it 0
        CHECK(Run(c, f, CopyUnpack, out) == Status::WrongFullSize);
        f = c.file;
        f[15] = 0x7F; // ~9e18
        Bytes fresh;
        CHECK(Run(c, f, CopyUnpack, fresh) == Status::WrongFullSize && fresh.capacity() == 0);
        f = c.file;
        f[10] = 1; // 4096 + 65536
        CHECK(Run(c, f, CopyUnpack, out) == Status::WrongFullSize);
    }
    // a payload size that claims more or less than the file holds
    {
        Bytes f = c.file;
        f[31] = 0x7F;
        CHECK(Run(c, f, CopyUnpack, out) == Status::BadPayloadSize);
        f = c.file;
        f[24]--;
        CHECK(Run(c, f, CopyUnpack, out) == Status::BadPayloadSize);
    }
    // made against another DLL (the file's stock CRC, then the caller's)
    {
        Bytes f = c.file;
        f[16] ^= 1;
        CHECK(Run(c, f, CopyUnpack, out) == Status::WrongStockCrc);
        Case other = c;
        other.stockCrc ^= 0x100;
        CHECK(Run(other, c.file, CopyUnpack, out) == Status::WrongStockCrc);
        // the same CRC but a DLL of another size
        CHECK(Rebuild(c.file.data(), c.file.size(), c.stock.data(), c.stock.size() - 1, c.stockCrc, CopyUnpack, out) ==
              Status::WrongFullSize);
    }
    // wrong result CRC; and the stock differing from what the file was made against while its CRC is claimed to match
    {
        Bytes f = c.file;
        f[20] ^= 1;
        CHECK(Run(c, f, CopyUnpack, out) == Status::WrongResultCrc && out.empty());
        Case bad = c;
        bad.stock[7] ^= 0x55;
        CHECK(Run(bad, c.file, CopyUnpack, out) == Status::WrongResultCrc && out.empty());
    }
    // corrupt payload: stand-in packer (flip a byte -> result CRC), real LZMS (flip bytes -> unpack or CRC fails)
    {
        Bytes f = c.file;
        f[40] ^= 0x10;
        CHECK(Run(c, f, CopyUnpack, out) == Status::WrongResultCrc);
        Case w = Make(300000, true);
        for (size_t at : {size_t(40), w.file.size() / 2, w.file.size() - 3})
        {
            Bytes g = w.file;
            for (int k = 0; k < 4; k++)
                g[at + k] ^= 0xA5;
            const Status s = Run(w, g, WindowsUnpack, out);
            CHECK((s == Status::UnpackFailed || s == Status::WrongResultCrc) && out.empty());
        }
        Bytes junk = w.file;
        for (size_t i = 32; i < junk.size(); i++)
            junk[i] = (unsigned char) (i * 31);
        CHECK(Run(w, junk, WindowsUnpack, out) == Status::UnpackFailed && out.empty());
        // an unpacker that throws must not leak the exception
        const Unpack thrower = [](const unsigned char*, size_t, unsigned char*, size_t) -> Unpacked { throw 1; };
        CHECK(Run(c, c.file, thrower, out) == Status::UnpackFailed && out.empty());
        const Unpack thrownOom = [](const unsigned char*, size_t, unsigned char*, size_t) -> Unpacked
        { throw std::bad_alloc(); };
        CHECK(Run(c, c.file, thrownOom, out) == Status::OutOfMemory && out.empty());
        // an unpacker that reports success without filling: the result CRC catches it
        const Unpack liar = [](const unsigned char*, size_t, unsigned char*, size_t) -> Unpacked
        { return { UnpackResult::Ok, 0 }; };
        CHECK(Run(c, c.file, liar, out) == Status::WrongResultCrc);
        // the system's fault and the memory's are not the file's: other statuses, other menu words, the error is passed on
        const Unpack system = [](const unsigned char*, size_t, unsigned char*, size_t) -> Unpacked
        { return { UnpackResult::System, 126 }; };
        unsigned long err = 0;
        CHECK(Rebuild(c.file.data(), c.file.size(), c.stock.data(), c.stock.size(), c.stockCrc, system, out, &err) ==
                  Status::CannotUnpack &&
              err == 126);
        const Unpack memory = [](const unsigned char*, size_t, unsigned char*, size_t) -> Unpacked
        { return { UnpackResult::OutOfMemory, 8 }; };
        CHECK(Run(c, c.file, memory, out) == Status::OutOfMemory);
        CHECK(Run(c, c.file, Unpack {}, out) == Status::CannotUnpack);
    }
    // the set list in the menu counts a .diff file like a .bin, and knows a model that has only a difference file
    {
        DlssNr::WeightsRules::Models m;
        DlssNr::WeightsRules::NoteFile(m, "WEIGHTS_CC_SMALL_FP8.B363EDC9.diff");
        CHECK(!m.a && m.b && !m.bBin);
        DlssNr::WeightsRules::NoteFile(m, "WEIGHTS_CC_SMALL_FP8.B363EDC9.BIN");
        CHECK(m.bBin);
    }
    // the words: every failure has one, in use / not read yet has none, and each status maps to its own kind
    {
        using K = DlssNr::WeightsOutcome::Kind;
        for (int k = (int) K::NoFile; k <= (int) K::NoModel; k++)
        {
            CHECK(DlssNr::WeightsOutcome::NotInUse((K) k));
            CHECK(strncmp(DlssNr::WeightsOutcome::MenuLine((K) k), "Not in use: ", 12) == 0);
            CHECK(*DlssNr::WeightsOutcome::ShortText((K) k) != 0);
        }
        CHECK(!DlssNr::WeightsOutcome::NotInUse(K::None) && !DlssNr::WeightsOutcome::NotInUse(K::Served));
        CHECK(*DlssNr::WeightsOutcome::MenuLine(K::Served) == 0);
        CHECK(strstr(DlssNr::WeightsOutcome::MenuLine(K::NoModel), "no Preset B model") != nullptr);
        for (int k = (int) K::NoFile; k <= (int) K::NoModel; k++) // one wording for "the DLL's own weights run"
            CHECK(strstr(DlssNr::WeightsOutcome::MenuLine((K) k), "The DLL's own weights run.") != nullptr);
        CHECK(OutcomeOf(Status::WrongStockCrc) == K::OtherDll && OutcomeOf(Status::WrongFullSize) == K::OtherDll);
        CHECK(OutcomeOf(Status::WrongResultCrc) == K::Damaged && OutcomeOf(Status::UnpackFailed) == K::Damaged);
        CHECK(OutcomeOf(Status::BadMagic) == K::Damaged && OutcomeOf(Status::BadPayloadSize) == K::Damaged);
        CHECK(OutcomeOf(Status::BadVersion) == K::NewerFormat && OutcomeOf(Status::CannotUnpack) == K::CannotUnpack);
        CHECK(OutcomeOf(Status::OutOfMemory) == K::OutOfMemory && OutcomeOf(Status::Ok) == K::Served);
    }
    printf(failures ? "FAILED %d\n" : "nr_weights_diff_smoke OK\n", failures);
    return failures ? 1 : 0;
}
