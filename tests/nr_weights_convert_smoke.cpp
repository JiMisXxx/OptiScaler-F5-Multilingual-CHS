// Weights rewritten by a map (OptiScaler/dlssnr/forwarder/weights_convert.h), with small made-up maps.
#include "../OptiScaler/dlssnr/forwarder/weights_convert.h"

#include <cstdio>

using namespace ksetconvert;
static int failed = 0;
#define CHECK(x)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(x))                                                                                                      \
        {                                                                                                              \
            printf("FAIL line %d: %s\n", __LINE__, #x);                                                                \
            failed++;                                                                                                  \
        }                                                                                                              \
    } while (0)

using Bytes = std::vector<unsigned char>;

// What Parse reads, put together again
static Bytes Pack(Map m)
{
    Header& h = m.head;
    memcpy(h.magic, "NRWM", 4);
    if (h.version == 0)
        h.version = 1;
    h.literals = (uint32_t) m.literals.size();
    h.literalBytes = (uint32_t) m.literalBytes.size();
    h.copies = (uint32_t) m.copies.size();
    h.tilePatterns = (uint32_t) (m.tilePatterns.size() / kValues);
    h.tiles = (uint32_t) m.tiles.size();
    h.columnPatterns = (uint32_t) (m.columnPatterns.size() / kValues);
    h.columns = (uint32_t) m.columns.size();
    Bytes out;
    const auto put = [&](const void* p, size_t n)
    { out.insert(out.end(), (const unsigned char*) p, (const unsigned char*) p + n); };
    put(&h, sizeof(h));
    put(m.table, sizeof(m.table));
    put(m.literals.data(), m.literals.size() * sizeof(Literal));
    put(m.literalBytes.data(), m.literalBytes.size());
    put(m.copies.data(), m.copies.size() * sizeof(Copy));
    put(m.tilePatterns.data(), m.tilePatterns.size() * 4);
    put(m.tiles.data(), m.tiles.size() * sizeof(Tile));
    put(m.columnPatterns.data(), m.columnPatterns.size() * 4);
    put(m.columns.data(), m.columns.size() * sizeof(Column));
    return out;
}

static bool Reads(const Map& m)
{
    const Bytes b = Pack(m);
    Map out;
    std::string why;
    const bool ok = Parse(b.data(), b.size(), out, why);
    CHECK(ok == why.empty());
    return ok;
}

int main()
{
    // 300 source bytes -> 2 literal, 4 copied, one tile (512), one column (256) and its scale (4), 2 untouched
    Map m;
    m.head.fromSize = 300;
    m.head.toSize = 780;
    for (int i = 0; i < 256; i++)
        m.table[i] = (uint16_t) (0x3c00 + i); // 1.0 and up
    m.literals = { { 0, 2 } };
    m.literalBytes = { 0xAA, 0xBB };
    m.copies = { { 2, 296, 4 } };
    for (uint32_t k = 0; k < kValues; k++)
        m.tilePatterns.push_back(255 - k);
    m.tiles = { { 6, 1, 0 } };
    for (uint32_t k = 0; k < kValues; k++)
        m.columnPatterns.push_back(k);
    for (uint32_t k = 0; k < kValues; k++)
        m.columnPatterns.push_back(255 - k);
    m.columns = { { 0, 0, 518, 1, 774 } };
    Bytes from(300);
    for (size_t i = 0; i < from.size(); i++)
        from[i] = (unsigned char) (i * 7);

    const Bytes file = Pack(m);
    Map read;
    std::string why;
    CHECK(Parse(file.data(), file.size(), read, why));
    for (unsigned threads : { 1u, 4u })
    {
        const Bytes to = Convert(read, from.data(), threads);
        CHECK(to.size() == 780 && to[0] == 0xAA && to[1] == 0xBB && to[778] == 0 && to[779] == 0);
        CHECK(memcmp(to.data() + 2, from.data() + 296, 4) == 0);
        bool tile = true, column = true;
        float scale = 0;
        memcpy(&scale, to.data() + 774, 4);
        for (uint32_t k = 0; k < kValues; k++)
        {
            uint16_t v = 0;
            memcpy(&v, to.data() + 6 + 2 * k, 2);
            tile = tile && v == m.table[from[1 + 255 - k]];
            const double value = 1.0 + from[k] / 1024.0;
            column = column && (signed char) to[518 + 255 - k] == (int) std::floor(value / (double) scale + 0.5);
        }
        CHECK(tile && column);
        CHECK(scale == (float) ((1.0 + 255 / 1024.0) / 127.0));
    }

    // Rounding: halves go up on both sides of zero, the largest value is 127, a column of zeros stays zero
    {
        float values[kValues] = { 127.0f, -127.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.4f, -2.6f };
        signed char out[kValues];
        float scale = 0;
        RoundColumn(values, out, scale);
        CHECK(scale == 1.0f && out[0] == 127 && out[1] == -127);
        CHECK(out[2] == 1 && out[3] == 0 && out[4] == 2 && out[5] == -1 && out[6] == 2 && out[7] == -3);
        float zeros[kValues] = {};
        RoundColumn(zeros, out, scale);
        CHECK(scale == 0.0f && out[0] == 0 && out[255] == 0);
    }
    CHECK(HalfToFloat(0x3c00) == 1.0f && HalfToFloat(0xc000) == -2.0f && HalfToFloat(0x0001) == std::ldexp(1.0f, -24));

    // Nothing that reaches outside a buffer is accepted: each range one past its end, and numbers that would wrap
    CHECK(Reads(m));
    const auto bad = [&](auto change)
    {
        Map b = m;
        change(b);
        return !Reads(b);
    };
    CHECK(bad([](Map& b) { b.literals[0].to = 779; }));
    CHECK(bad([](Map& b) { b.literals[0].size = 3; }));
    CHECK(bad([](Map& b) { b.copies[0].from = 297; }));
    CHECK(bad([](Map& b) { b.copies[0].to = 0xfffffffe; }));
    CHECK(bad([](Map& b) { b.copies[0].size = 0xffffffff; }));
    CHECK(bad([](Map& b) { b.tiles[0].to = 780 - 511; }));
    CHECK(bad([](Map& b) { b.tiles[0].from = 300 - 255; }));
    CHECK(bad([](Map& b) { b.tiles[0].from = 0xffffffff; }));
    CHECK(bad([](Map& b) { b.tiles[0].pattern = 1; }));
    CHECK(bad([](Map& b) { b.tilePatterns[9] = 0xffffffff; }));
    CHECK(bad([](Map& b) { b.columns[0].from = 300 - 255; }));
    CHECK(bad([](Map& b) { b.columns[0].to = 780 - 255; }));
    CHECK(bad([](Map& b) { b.columns[0].scaleTo = 777; }));
    CHECK(bad([](Map& b) { b.columns[0].toPattern = 2; }));
    CHECK(bad([](Map& b) { b.head.fromSize = 0; }));
    CHECK(bad([](Map& b) { b.head.toSize = 0x80000000ull; }));
    CHECK(bad([](Map& b) { b.head.version = 2; }));

    // A cut or longer file, another file, and counts that do not fit the file
    CHECK(!Parse(file.data(), file.size() - 1, read, why));
    CHECK(!Parse(file.data(), 10, read, why));
    Bytes other = file;
    other.push_back(0);
    CHECK(!Parse(other.data(), other.size(), read, why));
    other = file;
    other[0] = 'X';
    CHECK(!Parse(other.data(), other.size(), read, why));
    other = file;
    memset(other.data() + offsetof(Header, tiles), 0xff, 4);
    CHECK(!Parse(other.data(), other.size(), read, why));

    printf(failed ? "%d failed\n" : "nr_weights_convert_smoke: all passed\n", failed);
    return failed ? 1 : 0;
}
