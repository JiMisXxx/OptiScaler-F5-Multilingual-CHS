#pragma once
// Rewrites a weights resource into the layout another kernel set reads, in memory, as a map file of the kernel set pack
// says (the forwarder includes this, and tests/nr_weights_convert_smoke.cpp runs it). Nothing here knows a layout: the
// map lists what goes where, and this does four plain things with it:
//   literal  bytes from the map itself
//   copy     bytes from the source, unchanged
//   tile     256 values: each one source byte looked up in the map's table of 16-bit values
//   column   256 values of such bytes rounded to 8 bits with one shared scale (largest value / 127), and that scale
// The map is input data: every range is checked against both buffers before anything is written.
//
// File (little endian): Header, table[256] u16, literals {to, size}, literal bytes, copies {to, from, size},
// tile patterns u32[256], tiles {to, from, pattern}, column patterns u32[256],
// columns {from, from pattern, to, to pattern, scale to}.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace ksetconvert
{
struct Header
{
    char magic[4]; // NRWM
    uint32_t version;
    uint64_t fromSize;
    uint64_t toSize;
    uint32_t fromCrc; // of the model DLL's own resource
    uint32_t toCrc;   // of that resource converted
    uint32_t literals, literalBytes, copies, tilePatterns, tiles, columnPatterns, columns, unused;
};
static_assert(sizeof(Header) == 64);

struct Literal
{
    uint32_t to, size;
};
struct Copy
{
    uint32_t to, from, size;
};
struct Tile
{
    uint32_t to, from, pattern;
};
struct Column
{
    uint32_t from, fromPattern, to, toPattern, scaleTo;
};
constexpr uint32_t kValues = 256; // in a tile, in a column and in every pattern

struct Map
{
    Header head {};
    uint16_t table[256] {};
    std::vector<Literal> literals;
    std::vector<unsigned char> literalBytes;
    std::vector<Copy> copies;
    std::vector<uint32_t> tilePatterns;
    std::vector<Tile> tiles;
    std::vector<uint32_t> columnPatterns;
    std::vector<Column> columns;
};

inline float HalfToFloat(uint16_t h)
{
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp(m, -24) : e == 31 ? 0.0 : std::ldexp(1024 + m, e - 25);
    return (float) (h & 0x8000 ? -v : v);
}

// Reads and checks a map. False with `why` when it is not one, or when any entry reaches outside a buffer.
inline bool Parse(const unsigned char* data, size_t size, Map& map, std::string& why)
{
    map = {};
    why = "is not a weights map";
    if (size < sizeof(Header))
        return false;
    memcpy(&map.head, data, sizeof(Header));
    const Header& h = map.head;
    if (memcmp(h.magic, "NRWM", 4) != 0)
        return false;
    if (h.version != 1)
    {
        why = "needs a newer OptiScaler";
        return false;
    }
    if (h.fromSize == 0 || h.toSize == 0 || h.fromSize > 0x7fffffff || h.toSize > 0x7fffffff)
        return false;
    // 64-bit sums of 32-bit counts: they cannot wrap
    const uint64_t need = sizeof(Header) + sizeof(map.table) + (uint64_t) h.literals * sizeof(Literal) +
                          h.literalBytes + (uint64_t) h.copies * sizeof(Copy) +
                          (uint64_t) h.tilePatterns * kValues * 4 + (uint64_t) h.tiles * sizeof(Tile) +
                          (uint64_t) h.columnPatterns * kValues * 4 + (uint64_t) h.columns * sizeof(Column);
    if (need != size)
        return false;
    const unsigned char* at = data + sizeof(Header);
    const auto take = [&](void* to, size_t bytes)
    {
        if (bytes != 0)
            memcpy(to, at, bytes);
        at += bytes;
    };
    const auto list = [&](auto& v, size_t count)
    {
        v.resize(count);
        take(v.data(), count * sizeof(v[0]));
    };
    take(map.table, sizeof(map.table));
    list(map.literals, h.literals);
    list(map.literalBytes, h.literalBytes);
    list(map.copies, h.copies);
    list(map.tilePatterns, (size_t) h.tilePatterns * kValues);
    list(map.tiles, h.tiles);
    list(map.columnPatterns, (size_t) h.columnPatterns * kValues);
    list(map.columns, h.columns);

    why = "points outside the weights";
    const auto inside = [](uint64_t start, uint64_t length, uint64_t limit) { return start + length <= limit; };
    const auto reach = [](const std::vector<uint32_t>& patterns) // the last value each pattern touches
    {
        std::vector<uint64_t> last(patterns.size() / kValues);
        for (size_t i = 0; i < last.size(); i++)
            last[i] = *std::max_element(patterns.begin() + i * kValues, patterns.begin() + (i + 1) * kValues);
        return last;
    };
    uint64_t literalAt = 0;
    for (const Literal& l : map.literals)
    {
        if (!inside(l.to, l.size, h.toSize) || !inside(literalAt, l.size, h.literalBytes))
            return false;
        literalAt += l.size;
    }
    for (const Copy& c : map.copies)
        if (!inside(c.to, c.size, h.toSize) || !inside(c.from, c.size, h.fromSize))
            return false;
    const auto tileReach = reach(map.tilePatterns), columnReach = reach(map.columnPatterns);
    for (const Tile& t : map.tiles)
        if (t.pattern >= tileReach.size() || !inside(t.to, kValues * 2, h.toSize) ||
            !inside(t.from + tileReach[t.pattern], 1, h.fromSize))
            return false;
    for (const Column& c : map.columns)
        if (c.fromPattern >= columnReach.size() || c.toPattern >= columnReach.size() ||
            !inside(c.from + columnReach[c.fromPattern], 1, h.fromSize) ||
            !inside(c.to + columnReach[c.toPattern], 1, h.toSize) || !inside(c.scaleTo, 4, h.toSize))
            return false;
    why.clear();
    return true;
}

// One column: the scale is a float, the division and the rounding (halves go up) are done in double. The result must
// stay bit for bit what the files these maps replace hold.
inline void RoundColumn(const float* values, signed char* out, float& scale)
{
    float most = 0;
    for (uint32_t k = 0; k < kValues; k++)
        most = (std::max) (most, std::fabs(values[k]));
    scale = (float) ((double) most / 127.0);
    for (uint32_t k = 0; k < kValues; k++)
        out[k] = scale == 0.0f
                     ? (signed char) 0
                     : (signed char) std::clamp(std::floor((double) values[k] / (double) scale + 0.5), -127.0, 127.0);
}

// Runs work(first, last) over [0, count) on several threads. A thread that cannot start is no failure: the others, or
// this one alone, do its part. `work` must not throw.
template <class Work> void Share(size_t count, size_t step, unsigned threads, const Work& work)
{
    std::atomic<size_t> next { 0 };
    const auto run = [&]
    {
        for (size_t first; (first = next.fetch_add(step)) < count;)
            work(first, (std::min) (first + step, count));
    };
    std::vector<std::thread> pool;
    try
    {
        pool.reserve(threads);
        for (unsigned i = 1; i < threads; i++)
            pool.emplace_back(run);
    }
    catch (const std::exception&)
    {
    }
    run();
    for (auto& t : pool)
        t.join();
}

// `from` has map.head.fromSize bytes. The result has toSize bytes; throws std::bad_alloc before anything else.
inline std::vector<unsigned char> Convert(const Map& map, const unsigned char* from, unsigned threads)
{
    std::vector<unsigned char> result((size_t) map.head.toSize);
    unsigned char* to = result.data();
    size_t literalAt = 0;
    for (const Literal& l : map.literals)
    {
        if (l.size != 0)
            memcpy(to + l.to, map.literalBytes.data() + literalAt, l.size);
        literalAt += l.size;
    }
    for (const Copy& c : map.copies)
        memcpy(to + c.to, from + c.from, c.size);
    Share(map.tiles.size(), 4096, threads,
          [&](size_t first, size_t last)
          {
              uint16_t values[kValues];
              for (size_t i = first; i < last; i++)
              {
                  const Tile& t = map.tiles[i];
                  const uint32_t* pattern = map.tilePatterns.data() + (size_t) t.pattern * kValues;
                  for (uint32_t k = 0; k < kValues; k++)
                      values[k] = map.table[from[(size_t) t.from + pattern[k]]];
                  memcpy(to + t.to, values, sizeof(values));
              }
          });
    // After the tiles: a column's 8-bit values go over the front part of what the tiles wrote
    float asFloat[256];
    for (int i = 0; i < 256; i++)
        asFloat[i] = HalfToFloat(map.table[i]);
    Share(map.columns.size(), 64, threads,
          [&](size_t first, size_t last)
          {
              float values[kValues];
              signed char rounded[kValues];
              for (size_t i = first; i < last; i++)
              {
                  const Column& c = map.columns[i];
                  const uint32_t* read = map.columnPatterns.data() + (size_t) c.fromPattern * kValues;
                  const uint32_t* write = map.columnPatterns.data() + (size_t) c.toPattern * kValues;
                  for (uint32_t k = 0; k < kValues; k++)
                      values[k] = asFloat[from[(size_t) c.from + read[k]]];
                  float scale = 0;
                  RoundColumn(values, rounded, scale);
                  for (uint32_t k = 0; k < kValues; k++)
                      to[(size_t) c.to + write[k]] = (unsigned char) rounded[k];
                  memcpy(to + c.scaleTo, &scale, 4);
              }
          });
    return result;
}

inline unsigned Threads() { return std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u); }
} // namespace ksetconvert
