// x64 MSVC: cl /std:c++20 /EHsc /W4 /WX /O2 tests/nr_weights_diff_smoke.cpp cabinet.lib
// Model weights difference file (OptiScaler/dlssnr/DlssNr_WeightsDiff.h): a good file rebuilds the weights byte for
// byte; a truncated, mislabelled, wrong-size, wrong-DLL, wrong-result or damaged file is refused with the right reason
// and leaves no output. Also runs the real Windows unpacker (LZMS) the forwarder uses.
#include "../OptiScaler/dlssnr/DlssNr_WeightsDiff.h"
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
static bool CopyUnpack(const unsigned char* p, size_t n, unsigned char* out, size_t outSize)
{
    if (n != outSize)
        return false;
    memcpy(out, p, n);
    return true;
}

static bool WindowsUnpack(const unsigned char* p, size_t n, unsigned char* out, size_t outSize)
{
    DECOMPRESSOR_HANDLE h = nullptr;
    if (!CreateDecompressor(COMPRESS_ALGORITHM_LZMS, nullptr, &h))
        return false;
    SIZE_T got = 0;
    const BOOL ok = Decompress(h, p, n, out, outSize, &got);
    CloseDecompressor(h);
    return ok && got == outSize;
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
        const Unpack thrower = [](const unsigned char*, size_t, unsigned char*, size_t) -> bool { throw 1; };
        CHECK(Run(c, c.file, thrower, out) == Status::UnpackFailed && out.empty());
        // an unpacker that reports success without filling: the result CRC catches it
        const Unpack liar = [](const unsigned char*, size_t, unsigned char*, size_t) { return true; };
        CHECK(Run(c, c.file, liar, out) == Status::WrongResultCrc);
    }
    // the set list in the menu counts a .diff file like a .bin
    {
        DlssNr::WeightsRules::Models m;
        DlssNr::WeightsRules::NoteFile(m, "WEIGHTS_CC_SMALL_FP8.B363EDC9.diff");
        CHECK(!m.a && m.b);
    }
    printf(failures ? "FAILED %d\n" : "nr_weights_diff_smoke OK\n", failures);
    return failures ? 1 : 0;
}
