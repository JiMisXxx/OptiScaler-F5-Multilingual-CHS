#pragma once

// Per-region Local tone / Local structure through the model's own per-pixel control input (S7.1 prototype). Pure rules
// and constants, no D3D12 types, so tests/nr_region_look_smoke.cpp runs them and the WARP test compares the GPU pass
// (precompile/dlssnr_controlmask.hlsl) against the same maths.
//
// What the model does with it: NGX takes an optional texture, DLSSNR.ControlMask. The model's first block reads its
// G channel as a per-pixel multiplier of Local tone and its B channel as a per-pixel multiplier of Local structure; R
// and A are not used by the kernel we call (R is the opacity of a post block variant we do not launch). With a control
// mask the model runs in its "mode B": the skin structure control no longer applies (the model switches it off), and
// the picture differs a little from mode A even at uniform values.
//
// How the values are carried: the multiplier cannot exceed 1 (UNORM8), so the feature is created with Local tone and
// Local structure at kCap (the model's own upper limit), and the texture carries value / kCap per pixel. The user's
// Local tone / Local structure sliders are the values for the region the multipliers leave at 1; RegionTone* /
// RegionStructure* (0..3) scale them per region (the product is capped at kCap), and RegionLookMaxGap limits how far
// apart the skin and rest values of tone, and of structure, may sit (LimitGap). Skin pixels take the Skin values, the
// rest the Rest values, blended by the skin mask. Changing a slider moves the texture, not the feature, so nothing is
// rebuilt.
//
// One frame of lag: the skin mask comes from the model's OWN evaluation, which runs after the first block that reads
// the control texture. The texture for call N is therefore made from the mask of call N-1 (the held mask, with the
// age rules of DlssNr_SkinMask.h). With no usable held mask the texture is flat at the Rest values.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace DlssNrRegionLook
{
// The value the model is created with for Local tone and Local structure, and the largest value the texture can carry
// (the texture holds value / kCap). PassProfiles.h clamps the ordinary sliders to 2.0; this path sets 3.0 after that
// clamp (TunedPass), so the region look reaches 3.0 on the model's side only if the runtime does not clamp it itself:
// the creation line in the log says what was handed over, the tracer says what reached the kernel.
constexpr float kCap = 3.0f;
// The largest RegionTone* / RegionStructure* multiplier. The product slider x multiplier is capped at kCap.
constexpr float kMultiplierMax = 3.0f;

// [DlssNr] RegionLookMode: 0 off, 1 on. Out of range reads as off (clamped at every reader).
constexpr uint32_t kModeOff = 0;
constexpr uint32_t kModeOn = 1;
inline uint32_t ClampMode(uint32_t value) { return value == kModeOn ? kModeOn : kModeOff; }

// RegionToneSkin etc.: a 0..kMultiplierMax multiplier. Not a number reads as 1 (no change).
inline float ClampMultiplier(float value)
{
    return std::isfinite(value) ? std::clamp(value, 0.0f, kMultiplierMax) : 1.0f;
}

// A slider value as the multiplier the texture carries
inline float Ratio(float value) { return std::isfinite(value) ? std::clamp(value / kCap, 0.0f, 1.0f) : 0.0f; }

// [DlssNr] RegionLookMaxGap: the largest difference allowed between the skin value and the rest value of tone, and of
// structure (model units, 0..kCap; kCap = no limit in effect). Not a number reads as the default. A wrong mask
// then shows as at most this much difference.
constexpr float kMaxGapDefault = 1.0f;
inline float ClampMaxGap(float value) { return std::isfinite(value) ? std::clamp(value, 0.0f, kCap) : kMaxGapDefault; }

// The gap rule, for one of tone / structure. Both values are in 0..kCap. If |skin - rest| is above the limit, BOTH move
// towards each other, symmetrically around their midpoint, until the gap equals the limit (the midpoint stays: skin is
// not simply clamped to rest). Moving towards each other cannot leave 0..kCap, so no shift to fit is ever needed.
inline void LimitGap(float& skin, float& rest, float maxGap)
{
    const float limit = ClampMaxGap(maxGap);
    if (std::fabs(skin - rest) <= limit)
        return;
    const float mid = 0.5f * (skin + rest);
    const float half = 0.5f * limit;
    const bool skinHigher = skin > rest;
    skin = skinHigher ? mid + half : mid - half;
    rest = skinHigher ? mid - half : mid + half;
}

struct Ratios
{
    float toneRest = 0.5f, toneSkin = 0.5f;
    float structureRest = 0.5f, structureSkin = 0.5f;
    // The values the ratios stand for (model units), after the gap limit; limited = the limit changed any of them
    float toneRestValue = 1.5f, toneSkinValue = 1.5f, structureRestValue = 1.5f, structureSkinValue = 1.5f;
    bool limited = false;
};

// localTone / localStructure: the user's sliders; the four multipliers as set (clamped here); maxGap =
// RegionLookMaxGap. Per channel: value = slider x multiplier, clamped to 0..kCap; then the gap rule (LimitGap); then
// value / kCap.
inline Ratios MakeRatios(float localTone, float localStructure, float toneSkin, float structureSkin, float toneRest,
                         float structureRest, float maxGap)
{
    const auto value = [](float slider, float multiplier)
    { return std::isfinite(slider) ? std::clamp(slider * ClampMultiplier(multiplier), 0.0f, kCap) : 0.0f; };
    Ratios r;
    r.toneSkinValue = value(localTone, toneSkin);
    r.toneRestValue = value(localTone, toneRest);
    r.structureSkinValue = value(localStructure, structureSkin);
    r.structureRestValue = value(localStructure, structureRest);
    const Ratios before = r;
    LimitGap(r.toneSkinValue, r.toneRestValue, maxGap);
    LimitGap(r.structureSkinValue, r.structureRestValue, maxGap);
    r.limited = r.toneSkinValue != before.toneSkinValue || r.toneRestValue != before.toneRestValue ||
                r.structureSkinValue != before.structureSkinValue || r.structureRestValue != before.structureRestValue;
    r.toneSkin = Ratio(r.toneSkinValue);
    r.toneRest = Ratio(r.toneRestValue);
    r.structureSkin = Ratio(r.structureSkinValue);
    r.structureRest = Ratio(r.structureRestValue);
    return r;
}

// One texel as the pass writes it (R and A at 1: R is the opacity of a post block variant the call does not launch,
// A is not read; 1 is the neutral value for both). mask is the skin mask 0..1 (0 when there is none).
struct Texel
{
    float r = 1.0f, g = 0.0f, b = 0.0f, a = 1.0f;
};

inline Texel TexelFor(const Ratios& ratios, float mask)
{
    const float m = std::isfinite(mask) ? std::clamp(mask, 0.0f, 1.0f) : 0.0f;
    Texel t;
    t.g = ratios.toneRest + (ratios.toneSkin - ratios.toneRest) * m;
    t.b = ratios.structureRest + (ratios.structureSkin - ratios.structureRest) * m;
    return t;
}

// What a UNORM8 channel holds (round to nearest, like the GPU's conversion)
inline uint32_t Quantize(float value) { return (uint32_t) std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f); }

// The value the model ends up with from a stored channel: kCap * channel / 255 (fp8 then rounds it again, 1.4 -> 1.375)
inline float Effective(uint32_t channel) { return kCap * (float) channel / 255.0f; }

// The pass's constants (dlssnr_controlmask.hlsl cbuffer, same order, flat 4-byte scalars)
struct alignas(256) Constants
{
    uint32_t Width, Height; // the control texture (the model's picture)
    uint32_t MaskW, MaskH;  // the held skin mask
    uint32_t HasMask;       // 0 = flat at the Rest values
    uint32_t Pad[3];
    float ToneRest, ToneSkin, StructureRest, StructureSkin;
};
static_assert(sizeof(Constants) == 256);

// Why the region look is not running (the log and the menu say it in words)
enum class Why : uint32_t
{
    None = 0,       // running
    Off,            // RegionLookMode is 0
    UnsupportedApi, // not Direct3D 12 (Vulkan, the Vulkan bridge, dxvk): backlog row
    TapOff,         // ModelSkinMask is off (needs the ini key and a restart): there would be no mask
    NoExport,       // the forwarder (nvngx.dll_dlssnr.dll) is too old to take a control mask
    ProxyBackend,   // the driver's own NGX path (UseProxy) is not wired
    Port,           // the vendor-neutral port has no control mask
    MorePasses,     // more than one model pass: the other passes' tone / structure are their own
    CompressEdges,  // Compress screen edges: the model's picture is a packed one, the held mask is not
    GameMask,       // the game supplied its own ControlMask: never replaced
    PassFailed,     // the texture or its pass could not be made
    NvfpEngine,     // an engine set (NVFP4, INT8 or FP8) runs the first pass: it takes no control mask
};

struct Facts
{
    uint32_t mode = kModeOff;
    bool d3d12 = true;
    bool tapEnabled = false;
    bool forwarderExport = false;
    bool proxyBackend = false;
    bool port = false;
    unsigned requestedPasses = 1;
    bool packed = false;
    bool gameMask = false; // the call carries a ControlMask the game made
    bool passFailed = false;
    bool engineRunsPass0 = false; // the latched set is an engine set, ready, and pass 1 is on Preset A
};

inline Why Decide(const Facts& f)
{
    if (ClampMode(f.mode) == kModeOff)
        return Why::Off;
    if (f.gameMask)
        return Why::GameMask; // the game's mask wins, whatever else is true
    if (!f.d3d12)
        return Why::UnsupportedApi;
    if (!f.tapEnabled)
        return Why::TapOff;
    if (f.proxyBackend)
        return Why::ProxyBackend;
    if (f.port)
        return Why::Port;
    if (!f.forwarderExport)
        return Why::NoExport;
    if (f.engineRunsPass0)
        return Why::NvfpEngine; // decided before the model is built: the engine ignores the control texture
    if (f.requestedPasses != 1)
        return Why::MorePasses;
    if (f.packed)
        return Why::CompressEdges;
    if (f.passFailed)
        return Why::PassFailed;
    return Why::None;
}

// What the latest call decided, for the menu (written by the renderer, read by the menu thread)
inline std::atomic<uint32_t> gStatusWhy { (uint32_t) Why::Off };
// The values in use after the gap limit, for the menu: tone skin / rest, structure skin / rest; gStatusLimited =
// changed
inline std::atomic<float> gStatusValues[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
inline std::atomic<bool> gStatusLimited { false };

inline const char* WhyText(Why why)
{
    switch (why)
    {
    case Why::None:
        return "on (the model runs in its mode B, the Skin structure control does not apply)";
    case Why::Off:
        return "off";
    case Why::UnsupportedApi:
        return "off (Direct3D 12 only)";
    case Why::TapOff:
        return "off (needs ModelSkinMask=true in OptiScaler.ini and a restart)";
    case Why::NoExport:
        return "off (nvngx.dll_dlssnr.dll is too old: copy the one from the same release)";
    case Why::ProxyBackend:
        return "off (not wired for the driver's own NGX path)";
    case Why::Port:
        return "off (the vendor-neutral port takes no control mask)";
    case Why::MorePasses:
        return "off (it needs a single model pass)";
    case Why::CompressEdges:
        return "off (not with Compress screen edges)";
    case Why::GameMask:
        return "off (the game supplies its own control mask, which is never replaced)";
    case Why::PassFailed:
        return "off (the control texture could not be made)";
    case Why::NvfpEngine:
        return "off (the engine set (NVFP4, INT8 or FP8) runs the first pass and takes no control mask)";
    }
    return "off";
}
} // namespace DlssNrRegionLook
