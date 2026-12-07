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

// Streaming scan: feed a file (or memory) in pieces, in order, with Feed(); Found() is the number of listed records
// seen so far. A record may start in one piece and end in the next. Plain code on plain buffers: no memory mapping, so
// a read error of the file is the caller's ReadFile failing, never an exception in here.
class RecScanner
{
  public:
    RecScanner(const RecEntry* recs, int nrec) : recs_(recs), nrec_(nrec), found_(nrec > 0 ? nrec : 0, 0)
    {
        filter_.assign(1u << 15, 0u); // 20-bit filter
        for (int i = 0; i < nrec; i++)
        {
            sorted_.push_back({ recs[i].prefix, i });
            const unsigned bit = (unsigned) (recs[i].prefix >> 44);
            filter_[bit >> 5] |= 1u << (bit & 31);
        }
        std::sort(sorted_.begin(), sorted_.end());
        for (int i = 0; i < 64; i++)
            p64_ *= kRecP;
    }
    int Found() const { return got_; }
    bool Done() const { return nrec_ <= 0 || got_ == nrec_; }

    void Feed(const unsigned char* p, unsigned long long n)
    {
        for (unsigned long long k = 0; k < n && !Done(); k++)
        {
            const unsigned char b = p[k];
            for (size_t c = 0; c < open_.size();)
            { // records that started earlier and are still being hashed
                Open& o = open_[c];
                o.fnv ^= b;
                o.fnv *= 1099511628211ull;
                if (--o.left == 0)
                {
                    if (o.fnv == recs_[o.rec].full && !found_[o.rec])
                    {
                        found_[o.rec] = 1;
                        ++got_;
                    }
                    open_[c] = open_.back();
                    open_.pop_back();
                }
                else
                    ++c;
            }
            const unsigned long long idx = seen_++;
            if (idx < 64)
                h_ = h_ * kRecP + b;
            else
                h_ = h_ * kRecP - ring_[idx & 63] * p64_ + b;
            ring_[idx & 63] = b;
            if (idx < 63)
                continue;
            const unsigned bit = (unsigned) (h_ >> 44);
            if (!(filter_[bit >> 5] & (1u << (bit & 31))))
                continue;
            auto lo = std::lower_bound(sorted_.begin(), sorted_.end(), std::make_pair(h_, -1));
            for (; lo != sorted_.end() && lo->first == h_; ++lo)
            { // the window is the record's first 64 bytes: hash them, then the rest as they come
                const RecEntry& r = recs_[lo->second];
                if (found_[lo->second] || r.len < 64)
                    continue;
                unsigned long long f = 1469598103934665603ull;
                for (unsigned long long i = idx - 63; i <= idx; i++)
                {
                    f ^= ring_[i & 63];
                    f *= 1099511628211ull;
                }
                if (r.len == 64)
                {
                    if (f == r.full)
                    {
                        found_[lo->second] = 1;
                        ++got_;
                    }
                }
                else if (open_.size() < 64)
                    open_.push_back({ lo->second, r.len - 64, f });
            }
        }
    }

  private:
    struct Open
    {
        int rec;
        unsigned long long left, fnv;
    };
    const RecEntry* recs_;
    int nrec_, got_ = 0;
    std::vector<std::pair<unsigned long long, int>> sorted_;
    std::vector<unsigned> filter_;
    std::vector<char> found_;
    std::vector<Open> open_;
    unsigned char ring_[64] = {};
    unsigned long long h_ = 0, p64_ = 1, seen_ = 0;
};

// Number of the listed records found in [base, base + size) (one piece)
inline int RecScan(const unsigned char* base, unsigned long long size, const RecEntry* recs, int nrec)
{
    if (size < 64 || nrec <= 0)
        return 0;
    RecScanner s(recs, nrec);
    s.Feed(base, size);
    return s.Found();
}
} // namespace ModelTap
