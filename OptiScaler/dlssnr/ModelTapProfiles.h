#pragma once

// The model profiles: the one place that says what the skin readout may run on. A profile is one network of the
// Neural Rendering model with the readout fitted for it:
//   name            what the log and the menu call it
//   net             0 = the main network (Model A), 1 = the small one (Model B)
//   stageBlocks     how many "chained" 256-channel launches sit between the 256-channel upsample and the writer
//   elem            bytes per value of the stage tensor the readout was made for (1 = fp8 kernels)
//   sets            kernel-set hashes the reader's barrier has been tested with (see KernelSetHash in ModelTapCore.h):
//                   a number goes here only after a run that logged "kernel set not tested yet: <hash>"
//   weights/bias/gain  the fitted readout, in logical channel order (ModelTapData.h, ModelTapDataB.h)
//   fittedLook      the Neural Rendering look the weights were fitted for (a readout drifts when the look moves)
// Nothing else lists kernel sets, block counts or readout numbers: the tracker, the GPU glue and the tests ask here.
#include "ModelTapData.h"
#include "ModelTapDataB.h"

namespace ModelTap
{
struct Profile
{
    const char* name;
    int net;
    unsigned stageBlocks;
    unsigned char elem;
    const unsigned long long* sets;
    unsigned setCount;
    const float* weights; // 256 values, logical channel order
    float bias;
    float gain;
    const char* fittedLook;
};

// Both are the main network of the 310.9.16 model (tested in game): the full evaluation (155 launches, the writer is
// launch 139) and the one with the bottleneck reused (113 launches, the writer is launch 97).
inline constexpr unsigned long long kSetsStockA[] = {
    0x73489de9ca4ba309ull,
    0x4beb29b5778793cbull,
};

// The small network (Model B, a preset the model's second pass can use; 79 launches, the writer is launch 71), learned
// from the NBA run of 2026-12-06. A kernel set not listed stays off, and the log says "kernel set not tested yet".
inline constexpr unsigned long long kSetsStockB[] = {
    0x023e4904a1f30236ull,
};

inline constexpr Profile kProfiles[] = {
    { "stock Model A", 0, ModelTapData::kStageBlocks, 1, kSetsStockA,
      (unsigned) (sizeof kSetsStockA / sizeof kSetsStockA[0]), ModelTapData::kWeights, ModelTapData::kBias,
      ModelTapData::kGain, "tone/structure 1/1 (refit)" },
    { "stock Model B", 1, ModelTapDataB::kStageBlocks, 1, kSetsStockB,
      (unsigned) (sizeof kSetsStockB / sizeof kSetsStockB[0]), ModelTapDataB::kWeights, ModelTapDataB::kBias,
      ModelTapDataB::kGain, "tone/structure 1/1" },
};
inline constexpr unsigned kProfileCount = (unsigned) (sizeof kProfiles / sizeof kProfiles[0]);

// The profile of a network (the first one listed for it), or null
inline const Profile* ProfileForNet(int net)
{
    for (const Profile& p : kProfiles)
        if (p.net == net)
            return &p;
    return nullptr;
}

inline const char* ProfileName(int net)
{
    const Profile* p = ProfileForNet(net);
    return p ? p->name : "no profile";
}

// The profile that lists this kernel set for this network, or null (not listed: learned, never read)
inline const Profile* ProfileForSet(unsigned long long hash, int net)
{
    if (!hash)
        return nullptr;
    for (const Profile& p : kProfiles)
        if (p.net == net)
            for (unsigned i = 0; i < p.setCount; ++i)
                if (p.sets[i] == hash)
                    return &p;
    return nullptr;
}
} // namespace ModelTap
