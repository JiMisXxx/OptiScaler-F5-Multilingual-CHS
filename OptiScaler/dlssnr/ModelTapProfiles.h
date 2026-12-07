#pragma once

// The model profiles: the one place that says what the skin readout may run on. A profile is one network of the
// Neural Rendering model with the readout fitted for it:
//   name            what the log and the menu call it
//   net             0 = the main network (Model A), 1 = the small one (Model B)
//   stageBlocks     how many "chained" 256-channel launches sit between the 256-channel upsample and the writer
//   elem            bytes per value of the stage tensor the readout was made for (1 = fp8 kernels)
//   writerLaunches  the launch number of the writer inside one evaluation on the networks of this kind (counting from
//   the
//                   first launch after the counter clear): the tracker asks for it when a kernel set is NOT on the
//                   list, to judge whether a guessed network fits what the model really launches
//   sets            kernel-set hashes the reader's barrier has been tested with (see KernelSetHash in ModelTapCore.h):
//                   a number goes here only after a run that logged "kernel set not tested yet: <hash>"
//   weights/bias/gain  the fitted readout for the stock fp8 tensors, in logical channel order (ModelTapData.h,
//                   ModelTapDataB.h); weights16/bias16/gain16 the one for plain fp16 tensors (some modified models
//                   store the stage tensor as plain FP16 kernels do). Model A uses one set for both, Model B has its
//                   own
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
    const float* weights16; // the same for plain fp16 tensors
    float bias16;
    float gain16;
    unsigned writerLaunches[2]; // launch numbers of the writer on this network (0 = unused)
};

// The readout for one network and storage (elem 1 = fp8, 2 = fp16)
struct Readout
{
    const float* weights;
    float bias;
    float gain;
};

// Both are the main network of the 310.9.16 model (tested in game): the full evaluation (155 launches, the writer is
// launch 139) and the one with the bottleneck reused (113 launches, the writer is launch 97).
inline constexpr unsigned long long kSetsStockA[] = {
    0x73489de9ca4ba309ull,
    0x4beb29b5778793cbull,
};

// The small network (Model B, a preset the model's second pass can use; 79 launches, the writer is launch 71), learned
// from a game run. A kernel set not listed is read as an unverified model by default ([DlssNr] ModelSkinMaskAnyModel);
// with that option off it stays off and the log says "kernel set not tested yet".
inline constexpr unsigned long long kSetsStockB[] = {
    0x023e4904a1f30236ull,
};

inline constexpr Profile kProfiles[] = {
    { "stock Model A",
      0,
      ModelTapData::kStageBlocks,
      1,
      kSetsStockA,
      (unsigned) (sizeof kSetsStockA / sizeof kSetsStockA[0]),
      ModelTapData::kWeights,
      ModelTapData::kBias,
      ModelTapData::kGain,
      ModelTapData::kWeights,
      ModelTapData::kBias,
      ModelTapData::kGain,
      { 97, 139 } },
    // Model B: the stock fp8 tensors keep their own fit (its ramp midpoint was tuned in play), the plain fp16 ones use
    // the joint fit
    { "stock Model B",
      1,
      ModelTapDataB::kStageBlocks,
      1,
      kSetsStockB,
      (unsigned) (sizeof kSetsStockB / sizeof kSetsStockB[0]),
      ModelTapDataB::kWeightsStock,
      ModelTapDataB::kBiasStock,
      ModelTapDataB::kGainStock,
      ModelTapDataB::kWeights,
      ModelTapDataB::kBias,
      ModelTapDataB::kGain,
      { 71, 0 } },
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

// The readout of a network for a storage (null weights when the network has no profile)
inline Readout ReadoutFor(int net, int elem)
{
    const Profile* p = ProfileForNet(net);
    if (!p)
        return { nullptr, 0.0f, 1.0f };
    return elem == 2 ? Readout { p->weights16, p->bias16, p->gain16 } : Readout { p->weights, p->bias, p->gain };
}

// Does this writer launch number fit the network (a launch count as seen on the networks of this kind)?
inline bool WriterLaunchFits(int net, unsigned launch)
{
    const Profile* p = ProfileForNet(net);
    if (!p || !launch)
        return false;
    return p->writerLaunches[0] == launch || p->writerLaunches[1] == launch;
}

inline const char* ProfileName(int net)
{
    const Profile* p = ProfileForNet(net);
    return p ? p->name : "no profile";
}

// The profile that lists this kernel set for this network, or null (not listed: an unverified read, or none with the
// option off)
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
