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
// Several model passes: every pass is its own feature and gets its own control texture handed over before its evaluate,
// so the forwarder needs nothing new. [DlssNr] RegionLookPass says which passes follow the regions (PassFollows): 0
// every pass, 1..30 that pass, a number above the requested pass count the last one. A following pass is built at the
// cap like pass 1 was, and uses its own Local tone / Local structure (PassTuning) times the same four multipliers and
// the gap limit. Passes whose four values come out equal share one texture (MakePlan); more than kMaxTextures different
// ones turn the look off. A pass that does not follow gets no control texture and runs with its ordinary values.
//
// One frame of lag: the skin mask comes from the model's OWN evaluation, which runs after the first block that reads
// the control texture. The texture for call N is therefore made from the mask of call N-1 (the held mask, with the
// age rules of DlssNr_SkinMask.h). With no usable held mask the texture is flat at the Rest values.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>

#include "DlssNr_SkinMask.h"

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

// [DlssNr] RegionLookPass: which model pass follows the regions. 0 = every pass; 1..kMaxPasses = that pass (1 is the
// first); a number above the REQUESTED pass count means the last one (the menu stores kPassLast = 30 for "Last pass",
// so it follows a changed pass count). Resolved against the requested count, never the running one: passes ramp up one
// build at a time, and resolving against the running count would rebuild the models again and again. Out of range reads
// as kPassLast.
constexpr unsigned kMaxPasses = 30;
constexpr uint32_t kPassEvery = 0;
constexpr uint32_t kPassLast = kMaxPasses;
constexpr uint32_t kPassDefault = 1;
inline uint32_t ClampPass(uint32_t value) { return std::min<uint32_t>(value, kMaxPasses); }

// The pass the setting means for this many requested passes: 0 = every pass, else 1..requested
inline unsigned ResolvedPass(uint32_t setting, unsigned requestedPasses)
{
    const uint32_t s = ClampPass(setting);
    const unsigned n = std::clamp(requestedPasses, 1u, (unsigned) kMaxPasses);
    return s == kPassEvery ? 0u : std::min<unsigned>(s, n);
}

// Does pass `pass` (0 is the first) follow the regions? The one rule the renderer, the texture preparation, the
// hand-over and the menu all use.
inline bool PassFollows(unsigned pass, uint32_t setting, unsigned requestedPasses)
{
    const unsigned n = std::clamp(requestedPasses, 1u, (unsigned) kMaxPasses);
    if (pass >= n)
        return false;
    const unsigned resolved = ResolvedPass(setting, n);
    return resolved == 0 || resolved == pass + 1;
}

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
    // Compress screen edges: the model's picture is the packed one, the held mask is on the native screen. Options[1] =
    // 1 turns the mapping on (each texel is unpacked to a native uv before the mask is read); Options[0] is the smooth
    // curve flag and the rest is the layout's own constants, copied by DlssNrSkinMask::SetWarp (the names are the
    // spatial shader's). All zero = the plain case, where the texel's own uv reads the mask as before.
    uint32_t Options[4];
    float NativeWorkSize[4], BandCenter[4], SideNeg[4], SidePos[4], SideWorkNeg[4], SideWorkPos[4], SideEdgeSlope[4],
        WorkScale[4];
};
static_assert(sizeof(Constants) == 256); // 192 bytes of values, padded by alignas

// The look of each pass that follows the regions. Passes whose texture would come out the same (their four 8-bit
// channels are equal) share one; kMaxTextures is how many different ones the renderer keeps (a 4K texture is 33 MB).
constexpr unsigned kMaxTextures = 4;

// A pass's own Local tone / Local structure sliders (PassTuning: a later pass has tone 0 unless it was given one)
struct LocalValues
{
    float tone = 0.0f, structure = 0.0f;
};

// The four multipliers and the gap limit, as set (clamped inside MakeRatios)
struct Multipliers
{
    float toneSkin = 1.0f, structureSkin = 1.0f, toneRest = 1.0f, structureRest = 1.0f;
    float maxGap = kMaxGapDefault;
};

// An engine set (NVFP4, INT8, FP8) keeps the look off when it runs pass 1 (the skin scores are read from the DLL's
// pass 1) or any pass that follows the regions: the engine ignores the control texture, so a pass built at the cap
// would run at the cap over the whole picture. engineRuns(pass) says whether the engine runs that pass (from 0).
template <typename EngineRunsFn>
inline bool EngineBlocks(uint32_t passSetting, unsigned requestedPasses, EngineRunsFn engineRuns)
{
    const unsigned n = std::clamp(requestedPasses, 1u, (unsigned) kMaxPasses);
    for (unsigned pass = 0; pass < n; ++pass)
        if ((pass == 0 || PassFollows(pass, passSetting, n)) && engineRuns(pass))
            return true;
    return false;
}

struct Plan
{
    unsigned textureCount = 0;
    Ratios textures[kMaxTextures];
    int passTexture[kMaxPasses]; // per pass: the texture it uses, -1 = it does not follow the regions
    bool tooMany = false;        // more than kMaxTextures different looks: the plan is refused
    Plan()
    {
        for (int& t : passTexture)
            t = -1;
    }
    unsigned Followers() const
    {
        unsigned n = 0;
        for (int t : passTexture)
            n += t >= 0 ? 1u : 0u;
        return n;
    }
};

inline bool SameTexture(const Ratios& a, const Ratios& b)
{
    return Quantize(a.toneRest) == Quantize(b.toneRest) && Quantize(a.toneSkin) == Quantize(b.toneSkin) &&
           Quantize(a.structureRest) == Quantize(b.structureRest) &&
           Quantize(a.structureSkin) == Quantize(b.structureSkin);
}

// Which passes follow the regions and which texture each one uses. `local` holds the Local values of passes 0 ..
// requestedPasses - 1 (at least that many entries). A pass's texture comes from MakeRatios with its own values, so with
// one following pass this is exactly the single texture of before.
inline Plan MakePlan(uint32_t passSetting, unsigned requestedPasses, const LocalValues* local, const Multipliers& m)
{
    Plan plan;
    const unsigned n = std::clamp(requestedPasses, 1u, (unsigned) kMaxPasses);
    for (unsigned pass = 0; pass < n && local != nullptr; ++pass)
    {
        if (!PassFollows(pass, passSetting, n))
            continue;
        const Ratios r = MakeRatios(local[pass].tone, local[pass].structure, m.toneSkin, m.structureSkin, m.toneRest,
                                    m.structureRest, m.maxGap);
        unsigned found = plan.textureCount;
        for (unsigned i = 0; i < plan.textureCount; ++i)
            if (SameTexture(plan.textures[i], r))
            {
                found = i;
                break;
            }
        if (found == plan.textureCount)
        {
            if (plan.textureCount == kMaxTextures)
            {
                plan.tooMany = true;
                return plan;
            }
            plan.textures[plan.textureCount++] = r;
        }
        plan.passTexture[pass] = (int) found;
    }
    return plan;
}

// The passes a texture serves, for the log: "pass 1", "passes 2-3, 5"
inline std::string PassesText(const Plan& plan, unsigned texture)
{
    std::string out;
    unsigned count = 0;
    for (unsigned p = 0; p < kMaxPasses;)
    {
        if (plan.passTexture[p] != (int) texture)
        {
            ++p;
            continue;
        }
        unsigned q = p;
        while (q + 1 < kMaxPasses && plan.passTexture[q + 1] == (int) texture)
            ++q;
        out += (out.empty() ? "" : ", ") + std::to_string(p + 1) + (q > p ? "-" + std::to_string(q + 1) : "");
        count += q - p + 1;
        p = q + 1;
    }
    return std::string(count == 1 ? "pass " : "passes ") + out;
}

// The textures one call has to write: those a following pass BELOW `effectivePasses` uses. A pass that is not built yet
// (they come up one build at a time) or that the Tune run leaves out (it runs pass 1 only) gets nothing, so a call
// where no following pass runs writes nothing and hands nothing over. used[] has kMaxTextures entries; returns how
// many.
inline unsigned UsedTextures(const Plan& plan, unsigned effectivePasses, bool* used)
{
    unsigned n = 0;
    for (unsigned i = 0; i < kMaxTextures; ++i)
        used[i] = false;
    for (unsigned pass = 0; pass < kMaxPasses && pass < effectivePasses; ++pass)
    {
        const int t = plan.passTexture[pass];
        if (t >= 0 && (unsigned) t < kMaxTextures && !used[t])
        {
            used[t] = true;
            ++n;
        }
    }
    return n;
}

// The chosen pass (ResolvedPass) when it is not running yet, for the menu: nothing is rebuilt because of it
enum class PassState : uint32_t
{
    Ready = 0,   // built (or every pass is chosen, or it is the first)
    NotBuiltYet, // the passes come up one build at a time, or fewer are running than requested
    BuildFailed, // its feature, or a scratch texture the passes need, could not be built
};

// What the pass state is made of: whether each pass is built (a pass's feature; pass 1 always is) or failed, and the
// three scratch textures several passes ping-pong through. `chosen` is ResolvedPass (0 = every pass, else the 1-based
// pass), `requested` the requested pass count. Passes 1 up to the chosen one must all be there (a later pass is built
// after the earlier ones); with Every pass that is every requested pass, and a failed later pass is reported too.
struct PassBuild
{
    bool built = true;
    bool failed = false;
};
struct PassFacts
{
    unsigned chosen = 1;
    unsigned requested = 1;
    const PassBuild* passes = nullptr; // index 0 .. requested - 1; null = all built
    bool scratchFailed = false;        // passScratch could not be made
    bool clampFailed = false;          // passClampScratch
    bool clamp2Failed = false;         // passClampScratch2 (only passes beyond the second need it)
};
inline PassState PassStateOf(const PassFacts& f)
{
    const unsigned requested = std::clamp(f.requested, 1u, (unsigned) kMaxPasses);
    const unsigned top = f.chosen == 0 ? requested : std::clamp(f.chosen, 1u, requested);
    bool failed = (top >= 2 && f.scratchFailed) || (top >= 2 && requested > 1 && f.clampFailed) ||
                  (top >= 3 && requested > 2 && f.clamp2Failed);
    bool missing = false;
    for (unsigned p = 1; p <= top && f.passes != nullptr; ++p)
    {
        failed = failed || f.passes[p - 1].failed;
        missing = missing || (p >= 2 && !f.passes[p - 1].built && !f.passes[p - 1].failed);
    }
    return failed ? PassState::BuildFailed : missing ? PassState::NotBuiltYet : PassState::Ready;
}

// Why the region look is not running (the log and the menu say it in words)
enum class Why : uint32_t
{
    None = 0,       // running
    Off,            // RegionLookMode is 0
    UnsupportedApi, // not Direct3D 12 (Vulkan, the Vulkan bridge, dxvk): backlog row
    TapOff,         // ModelSkinMask is off (the "Read skin from the model" box, a restart): there would be no mask
    NoExport,       // the forwarder (nvngx.dll_dlssnr.dll) is too old to take a control mask
    ProxyBackend,   // the driver's own NGX path (UseProxy) is not wired
    Port,           // the vendor-neutral port has no control mask
    TooManyLooks,   // the passes that follow the regions need more than kMaxTextures different textures
    GameMask,       // the game supplied its own ControlMask: never replaced
    PassFailed,     // the texture or its pass could not be made
    NvfpEngine,     // an engine set (NVFP4, INT8 or FP8) runs pass 1 or a pass that follows (EngineBlocks)
};

struct Facts
{
    uint32_t mode = kModeOff;
    bool d3d12 = true;
    bool tapEnabled = false;
    bool forwarderExport = false;
    bool proxyBackend = false;
    bool port = false;
    bool tooManyLooks = false; // MakePlan refused: more than kMaxTextures different looks
    bool gameMask = false; // the call carries a ControlMask the game made
    bool passFailed = false;
    bool engineRunsPass = false; // EngineBlocks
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
    if (f.engineRunsPass)
        return Why::NvfpEngine; // decided before the model is built: the engine ignores the control texture
    if (f.tooManyLooks)
        return Why::TooManyLooks;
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
// The pass the look is on: ResolvedPass (0 = every pass, else the 1-based pass), the requested pass count, and whether
// that pass is built (PassState), for the menu
inline std::atomic<uint32_t> gStatusChosenPass { 1 };
inline std::atomic<uint32_t> gStatusPasses { 1 };
inline std::atomic<uint32_t> gStatusPassState { (uint32_t) PassState::Ready };

// reader: what the player has to do about the model's skin mask reader (DlssNrSkinMask::ReaderState)
inline const char* WhyText(Why why, DlssNrSkinMask::ReaderState reader = DlssNrSkinMask::ReaderState::BoxOff)
{
    switch (why)
    {
    case Why::None:
        return "on (the model runs in its mode B; the Skin structure control does not apply on the pass(es) that "
               "follow)";
    case Why::Off:
        return "off";
    case Why::UnsupportedApi:
        return "off (Direct3D 12 only)";
    case Why::TapOff:
        if (reader == DlssNrSkinMask::ReaderState::GaveUp)
            return "off (the model reader stopped after a fault (see the log); restart the game to try again)";
        return reader == DlssNrSkinMask::ReaderState::NeedsRestart
                   ? "off (restart the game: \"Read skin from the model\" is on now but was off at start)"
                   : "off (turn on \"Read skin from the model\" in the Skin mask card, press Save Settings and "
                     "restart)";
    case Why::NoExport:
        return "off (nvngx.dll_dlssnr.dll is too old: copy the one from the same release)";
    case Why::ProxyBackend:
        return "off (not wired for the driver's own NGX path)";
    case Why::Port:
        return "off (the vendor-neutral port takes no control mask)";
    case Why::TooManyLooks:
        return "off (more than 4 passes with different tone / structure: pick one pass in Apply on)";
    case Why::GameMask:
        return "off (the game supplies its own control mask, which is never replaced)";
    case Why::PassFailed:
        return "off (the control texture could not be made)";
    case Why::NvfpEngine:
        return "off (the engine set (NVFP4, INT8 or FP8) runs pass 1 or the chosen pass: no skin readout, no control "
               "mask)";
    }
    return "off";
}
} // namespace DlssNrRegionLook
