#pragma once

// Finished Picture on a Direct3D 11 game that calls its own upscaler (DLSS on D3D11, or DLSS w/Dx12): the rules, kept
// apart from the D3D11/D3D12 code so a host test can check them (tests/nr_finished_dx11_rules_smoke.cpp).
//
// At the game's D3D11 upscaler call (inputs/NVNGX_DLSS_Dx11.cpp) its depth and motion, already shared with the paired
// D3D12 device (with_dx12/dx11_with_dx12.h), are copied into a ring of D3D12 copies on that device's one queue
// (shaders/dlssnr/DlssNr_FinishedDx11.inl). At the game's present (native/NativeDriverDx11.cpp) the newest copy goes to
// NR with the picture, on the same queue: the GPU keeps the order, nothing waits on the CPU.

#include <cstddef>
#include <cstdint>

namespace DlssNr::FinishedDx11Rules
{

// D3D11 lets the CPU run up to 3 presents ahead of the GPU: 3 captures whose NR may still run, the one the last present
// took, the one being written, and one spare. With 3, a GPU-bound game skipped every other capture (NR off and on,
// history reset each time).
constexpr size_t kRing = 6;

// A capture more than this many presents old is not of this picture (the game stopped calling its upscaler: a menu, a
// loading screen) and is not used.
constexpr uint64_t kMaxAge = 2;

// Presents after the last capture during which Finished Picture still counts as wanted (the status line is its own).
constexpr uint64_t kRecentPresents = 30;

struct Slot
{
    uint64_t serial = 0;    // order of the captures, 0: never filled
    uint64_t epoch = 0;     // present count when it was captured
    uint64_t busyUntil = 0; // on the capture fence: its copy, and the NR list that read it, are done at this value
    bool filled = false;
    bool taken = false; // a present used it already
};

struct Ring
{
    Slot slots[kRing];
    uint64_t serial = 0;
    uint64_t lastEpoch = 0;
    bool any = false;

    // Where the next capture goes: never a slot the GPU may still use (busyUntil above `completed`), and of the rest
    // the oldest. -1: all are in use, the capture is skipped (no CPU wait).
    int PickWrite(uint64_t completed) const
    {
        int best = -1;

        for (size_t i = 0; i < kRing; ++i)
        {
            if (slots[i].busyUntil > completed)
                continue;

            if (best < 0 || slots[i].serial < slots[best].serial)
                best = (int) i;
        }

        return best;
    }

    // The copy into slot `i` was sent; it is done at `fenceValue`.
    void Filled(int i, uint64_t epoch, uint64_t fenceValue)
    {
        auto& slot = slots[i];
        slot.serial = ++serial;
        slot.epoch = epoch;
        slot.busyUntil = fenceValue;
        slot.filled = true;
        slot.taken = false;
        lastEpoch = epoch;
        any = true;
    }

    // The capture for the present numbered `present`: the newest one, when no present took it yet and it is at most
    // kMaxAge presents old. An older capture is never used in its place. -1: none (the frame goes without NR).
    int PickTake(uint64_t present) const
    {
        int newest = -1;

        for (size_t i = 0; i < kRing; ++i)
            if (slots[i].filled && (newest < 0 || slots[i].serial > slots[newest].serial))
                newest = (int) i;

        if (newest < 0 || slots[newest].taken)
            return -1;

        const uint64_t epoch = slots[newest].epoch;

        if (present > epoch && present - epoch > kMaxAge)
            return -1;

        return newest;
    }

    // A present took slot `i`; the NR list that reads it is done at `fenceValue`.
    void Taken(int i, uint64_t fenceValue)
    {
        auto& slot = slots[i];
        slot.taken = true;

        if (fenceValue > slot.busyUntil)
            slot.busyUntil = fenceValue;
    }

    // The game called its upscaler with Finished Picture on recently.
    bool Recent(uint64_t present) const
    {
        return any && (present <= lastEpoch || present - lastEpoch <= kRecentPresents);
    }

    // Everything forgotten (a new device); the caller has made sure the GPU no longer reads the copies.
    void Clear() { *this = Ring {}; }
};

// Why the capture at the game's D3D11 upscaler call does not run, or null when it does.
// `frameGeneration`: OptiScaler's frame generation has replaced the game's swap chain (Dx11wDx12SC, a later story);
// `beforeSr`: "Run the model before Super Resolution" or "Generate before SR, apply after SR (DLSS)" is on;
// `dxvk`: the game runs on dxvk (its upscaler's inputs are not reachable from the D3D12 device).
// `otherBridge`: a swap-chain bridge other than OptiScaler's D3D11 frame generation one (Dx11wDx12SC runs it at its
// present, before frame generation)
inline const char* CaptureRefusal(bool otherBridge, bool beforeSr, bool dxvk)
{
    if (dxvk)
        return "Finished Picture is not available on dxvk.";

    if (otherBridge)
        return "Finished Picture does not run on this bridge.";

    if (beforeSr)
        return "Running the model before Super Resolution is not available on DirectX 11 games. Turn it off to use "
               "Finished Picture.";

    return nullptr;
}

enum class Availability
{
    Available,
    NeedsNativeGame, // a bridge from another API (a Vulkan game on a D3D12 backend)
    NotOnDxvk
};

// Whether the menu offers Finished Picture. `haveFeature`: an upscaler feature exists (none yet: offered, as before);
// `d3d11Game`: the game's upscaler call came through D3D11 (native D3D11 backend or w/Dx12); `withDx12`/`dx12OrVulkan`:
// the feature's bridge flag and API.
inline Availability FinishedPictureAvailability(bool haveFeature, bool d3d11Game, bool dxvk, bool withDx12,
                                                bool dx12OrVulkan)
{
    if (!haveFeature)
        return Availability::Available;

    if (d3d11Game)
        return dxvk ? Availability::NotOnDxvk : Availability::Available;

    return !withDx12 && dx12OrVulkan ? Availability::Available : Availability::NeedsNativeGame;
}

} // namespace DlssNr::FinishedDx11Rules
