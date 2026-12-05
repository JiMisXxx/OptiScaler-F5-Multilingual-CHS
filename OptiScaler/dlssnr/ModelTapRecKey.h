#pragma once

// Names a model file by its content: a list of weight records (length, hash of the first 64 bytes, hash of all bytes),
// taken from the network the readout belongs to. RecScan finds every listed record in a block of memory by content: it
// slides a 64-byte window over it with a rolling hash, and where the window hash equals a record's prefix hash it
// checks the hash of the whole record. No offsets and no knowledge of the file's format are needed, so two builds of
// the DLL that carry the same network (different code, different layout) both match. The list holds hashes only, no
// bytes of any model. Plain code, so tests/model_tap_core_smoke.cpp runs it.
#include <algorithm>
#include <utility>
#include <vector>

namespace ModelTap
{
struct RecEntry
{
    unsigned long long len, prefix, full;
};

// rolling hash: h(window) = sum over i of b[i] * P^(63 - i), modulo 2^64
inline constexpr unsigned long long kRecP = 0x100000001B3ull;

inline unsigned long long RecFnv(const unsigned char* p, unsigned long long n)
{
    unsigned long long h = 1469598103934665603ull;
    for (unsigned long long i = 0; i < n; i++)
    {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}
inline unsigned long long RecPrefix(const unsigned char* p)
{
    unsigned long long h = 0;
    for (int i = 0; i < 64; i++)
        h = h * kRecP + p[i];
    return h;
}
inline RecEntry RecMake(const unsigned char* p, unsigned long long n) { return { n, RecPrefix(p), RecFnv(p, n) }; }

// Number of the listed records found in [base, base + size). Raw pointers only, so a caller can put it behind an SEH
// guard (a read error in a mapped file raises an exception).
inline int RecScan(const unsigned char* base, unsigned long long size, const RecEntry* recs, int nrec)
{
    if (size < 64 || nrec <= 0)
        return 0;
    std::vector<std::pair<unsigned long long, int>> sorted;
    std::vector<unsigned> filter(1u << 15, 0u); // 20-bit filter
    std::vector<char> found(nrec, 0);
    for (int i = 0; i < nrec; i++)
    {
        sorted.push_back({ recs[i].prefix, i });
        const unsigned bit = (unsigned) (recs[i].prefix >> 44);
        filter[bit >> 5] |= 1u << (bit & 31);
    }
    std::sort(sorted.begin(), sorted.end());
    unsigned long long p64 = 1;
    for (int i = 0; i < 64; i++)
        p64 *= kRecP;
    int got = 0;
    unsigned long long h = RecPrefix(base);
    for (unsigned long long pos = 0;; pos++)
    {
        const unsigned bit = (unsigned) (h >> 44);
        if (filter[bit >> 5] & (1u << (bit & 31)))
        {
            auto lo = std::lower_bound(sorted.begin(), sorted.end(), std::make_pair(h, -1));
            for (; lo != sorted.end() && lo->first == h; ++lo)
            {
                const RecEntry& r = recs[lo->second];
                if (!found[lo->second] && r.len <= size - pos && RecFnv(base + pos, r.len) == r.full)
                {
                    found[lo->second] = 1;
                    ++got;
                }
            }
            if (got == nrec)
                return got;
        }
        if (pos + 64 >= size)
            break;
        h = h * kRecP - base[pos] * p64 + base[pos + 64];
    }
    return got;
}
} // namespace ModelTap
