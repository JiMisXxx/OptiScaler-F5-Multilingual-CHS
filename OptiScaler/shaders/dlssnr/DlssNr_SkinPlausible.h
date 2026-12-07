// Is the model's skin map believable? A model that is not one the reader was tested with (or has other weights) can
// make a stage tensor whose readout is noise. A real skin map is smooth: neighbouring tokens (a face, an arm) score
// alike. Noise and layouts that scramble which token a value belongs to are not: a token differs from its neighbour as
// much as from a token far away. The rule measures exactly that on the picture's own tokens (not the padding):
//   ratio = mean |difference of neighbouring tokens| / mean |difference of far-apart tokens|
// Checked offline on 21 correct maps (port tensors and in-game maps: 0.30 .. 0.69, nearly empty ones 0.29 .. 0.68),
// 12 maps with a torn lower band (up to 0.78), and wrong ones: gaussian noise and per-token noise 0.99 .. 1.01, fp16
// values read as fp8 0.99 .. 1.01, token order scrambled by a planar or token-major layout 0.76 .. 0.96. What it does
// NOT catch: a wrong channel mix-up (random channel permutations, 16-channel instead of 8-channel tiles, fp8 values
// read as fp16 and a transposed or skewed grid keep the maps smooth: 0.29 .. 0.75). Those need the colour test to be
// chosen by hand. The share of tokens marked as skin plays no part: a face close-up or a scene without anybody is a
// real map.
//
// The renderer samples the scores now and then (a copy into a readback buffer, looked at a few samples later) and feeds
// the verdict here. A bad run falls back to the colour test (DlssNr_SkinMask.h, Why::Implausible) for models that are
// not verified; several good samples in a row bring the model's mask back. Verified reads (a listed kernel set and the
// stock weights) never fall back. A map with too little signal (nearly flat) gives no verdict at all.
//
// Host-testable, no GPU: tests/nr_skin_plausible_smoke.cpp.
#pragma once

#include <cmath>
#include <cstdint>

#include "DlssNr_SkinMask.h"

namespace DlssNrSkinMask
{
constexpr float kBadRatio = 0.90f;               // above this: as scattered as noise (correct maps stay under 0.78)
constexpr float kGoodRatio = 0.85f;              // at or below this: a smooth map (between the two: no verdict)
constexpr float kMinSignal = 0.03f;              // mean difference of far-apart tokens below this: too flat to judge
constexpr uint32_t kSampleEvery = 8;             // a fresh map in this many is copied for the rule
constexpr uint32_t kMaxSampleTokens = 512 * 512; // the reader's largest token grid
constexpr uint32_t kBadRun = 30;                 // this many bad samples in a row make the map implausible
constexpr uint32_t kGoodRun = 5;                 // this many good samples in a row clear it again
constexpr uint32_t kSamplesBehind = 4; // a copy is looked at this many samples later, so the GPU has long finished it

struct Verdict
{
    int sign = 0;        // -1 bad, 0 no verdict (too little signal, or between the two limits), +1 good
    bool finite = true;  // every score of the picture is a number
    float ratio = 1.0f;  // neighbour difference / far difference
    float spread = 0.0f; // mean difference of far-apart tokens
};

// The picture's own tokens are the first picCols x picRows of a grid of cols x rows (the rest is padding)
inline Verdict Judge(const float* scores, uint32_t cols, uint32_t rows, uint32_t picCols, uint32_t picRows)
{
    Verdict v;
    if (!scores || cols == 0 || rows == 0)
        return v;
    if (picCols == 0 || picCols > cols)
        picCols = cols;
    if (picRows == 0 || picRows > rows)
        picRows = rows;
    const uint64_t n = (uint64_t) picCols * picRows;
    double nearSum = 0.0, farSum = 0.0; // (not near / far: windows.h defines those)
    uint64_t nearN = 0;
    for (uint32_t y = 0; y < picRows; ++y)
        for (uint32_t x = 0; x < picCols; ++x)
        {
            const float s = scores[(size_t) y * cols + x];
            if (!std::isfinite(s))
            {
                v.finite = false;
                v.sign = -1;
                return v;
            }
            if (x + 1 < picCols)
            {
                nearSum += std::fabs((double) s - scores[(size_t) y * cols + x + 1]);
                ++nearN;
            }
            if (y + 1 < picRows)
            {
                nearSum += std::fabs((double) s - scores[(size_t) (y + 1) * cols + x]);
                ++nearN;
            }
            // a fixed far partner of this token (a scatter that does not depend on the picture)
            const uint64_t i = (uint64_t) y * picCols + x;
            const uint64_t k = (i * 7919ull + 104729ull) % n;
            const float partner = scores[(size_t) (k / picCols) * cols + (size_t) (k % picCols)];
            farSum += std::fabs((double) s - partner);
        }
    if (nearN == 0 || n < 64)
        return v;
    v.spread = (float) (farSum / (double) n);
    if (!(v.spread >= kMinSignal))
        return v; // too flat to say anything: not bad, not good
    v.ratio = (float) ((nearSum / (double) nearN) / (double) v.spread);
    v.sign = v.ratio > kBadRatio ? -1 : (v.ratio <= kGoodRatio ? 1 : 0);
    return v;
}

struct Plausibility
{
    uint32_t badRun = 0;  // bad samples in a row
    uint32_t goodRun = 0; // good samples in a row
    bool bad = false;     // the map is implausible now
    bool said = false;    // the log line was written for this bad run
};

// One verdict in; returns true when `bad` just turned on (for the one log line)
inline bool Feed(Plausibility& p, const Verdict& v)
{
    if (v.sign < 0)
    {
        p.goodRun = 0;
        if (p.badRun < 1000000u)
            ++p.badRun;
        if (p.badRun >= kBadRun && !p.bad)
        {
            p.bad = true;
            return true;
        }
    }
    else if (v.sign > 0)
    {
        p.badRun = 0;
        if (p.goodRun < 1000000u)
            ++p.goodRun;
        if (p.bad && p.goodRun >= kGoodRun)
        {
            p.bad = false;
            p.said = false;
        }
    }
    return false;
}

inline void Reset(Plausibility& p) { p = Plausibility(); }

// The verdict belongs to one model: its file, kernel set, network and storage (modelKey from ModelTap::Output), the
// token grid, and whether the read is verified. When any of them changes the verdict starts over.
inline unsigned long long VerdictKey(unsigned long long modelKey, uint32_t cols, uint32_t rows, bool verified)
{
    unsigned long long key = 1469598103934665603ull;
    for (unsigned long long x :
         { modelKey, (unsigned long long) cols, (unsigned long long) rows, (unsigned long long) (verified ? 1 : 0) })
        for (int b = 0; b < 8; ++b)
            key = (key ^ ((x >> (8 * b)) & 0xFF)) * 1099511628211ull;
    return key;
}

// Follows the key: true when it changed (the caller drops its pending samples too)
inline bool Follow(Plausibility& p, unsigned long long& have, unsigned long long key)
{
    if (key == have)
        return false;
    Reset(p);
    have = key;
    return true;
}

// Does the verdict send this read to the colour test? A verified read never does.
inline bool Fallback(const Plausibility& p, bool verified) { return !verified && p.bad; }
} // namespace DlssNrSkinMask
