// Is the model's skin map believable? A model that is not one the reader was tested with (or has other weights) can
// make a stage tensor whose readout is noise; the rule below catches the two ways noise shows in the skin map: almost
// no token above the ramp's midpoint for a long time, or most of them. The renderer samples the scores now and then
// (a copy into a readback buffer, looked at a few calls later) and feeds the fraction here. A bad run falls back to the
// colour test (DlssNr_SkinMask.h, Why::Implausible); the first good sample brings the model's mask back.
//
// Host-testable, no GPU: tests/nr_skin_plausible_smoke.cpp.
#pragma once

#include <cmath>
#include <cstdint>

#include "DlssNr_SkinMask.h"

namespace DlssNrSkinMask
{
constexpr float kPlausibleMid = kRampCentre;     // a token above this is marked as skin by the ramp
constexpr float kPlausibleHigh = 0.60f;          // more than this share of the tokens marked as skin is not a picture
constexpr uint32_t kSampleEvery = 8;             // a fresh map in this many is copied for the rule
constexpr uint32_t kMaxSampleTokens = 512 * 512; // the reader's largest token grid
constexpr uint32_t kBadRun = 30;       // this many bad samples in a row (about a few seconds) make the map implausible
constexpr uint32_t kSamplesBehind = 4; // a copy is looked at this many samples later, so the GPU has long finished it

// The share of tokens above the midpoint; `finite` is false when any score is not a number
inline float FractionAbove(const float* scores, uint32_t count, bool& finite)
{
    finite = true;
    if (!scores || count == 0)
        return 0.0f;
    uint32_t above = 0;
    for (uint32_t i = 0; i < count; ++i)
    {
        const float v = scores[i];
        if (!std::isfinite(v))
            finite = false;
        else if (v > kPlausibleMid)
            ++above;
    }
    return (float) above / (float) count;
}

inline bool SampleIsBad(float fraction, bool finite)
{
    return !finite || !(fraction > 0.0f) || fraction > kPlausibleHigh;
}

struct Plausibility
{
    uint32_t run = 0;  // bad samples in a row
    bool bad = false;  // the map is implausible now
    bool said = false; // the log line was written for this bad run
};

// One sample in; returns true when `bad` just turned on (for the one log line)
inline bool Feed(Plausibility& p, float fraction, bool finite)
{
    if (SampleIsBad(fraction, finite))
    {
        if (p.run < 1000000u)
            ++p.run;
        if (p.run >= kBadRun && !p.bad)
        {
            p.bad = true;
            return true;
        }
        return false;
    }
    p.run = 0;
    p.bad = false;
    p.said = false;
    return false;
}

inline void Reset(Plausibility& p) { p = Plausibility(); }
} // namespace DlssNrSkinMask
