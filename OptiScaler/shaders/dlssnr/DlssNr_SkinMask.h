#pragma once

// The skin mask the model's own skin score can drive (the model tap, dlssnr/ModelTap.h). Pure rules and constants, no
// D3D12 types, so tests/nr_skin_mask_smoke.cpp runs them and the WARP shader test compares the GPU pass against the
// same maths.
//
// Where the mask is used: the final resolve's skin controls (SkinDetail / SkinColour / EnvironmentDetail /
// EnvironmentColour, the mask preview) and the input styles' "faces only". Until now every one of them used a colour
// test (SkinColourWeight in dlssnr.hlsl). [DlssNr] SkinMaskSource picks the model's mask instead, and the colour test
// stays the fallback: with the tap off the picture is bit for bit what it was.
//
// The model's score is one number per token of 16 x 16 pixels of the model's input, skin about 0..1, coarse and
// blocky. The pass (dlssnr_skinmask.hlsl) turns it into a full-resolution mask in three steps:
//  1. a soft ramp from the score to 0..1: smoothstep over kRampCentre +- kRampWidth / 2. Checked on ten real frames
//     of one game (faces, arms, hands high; dark jerseys, court and crowd low): 0.35 / 0.2 marks the skin and almost
//     nothing else; 0.30 adds crowd speckle, 0.40 starts to lose lit hands, a wide soft ramp (0.25 / 0.3) lets the
//     crowd and the court edges in.
//  2. an edge-aware upsample guided by the full-resolution picture: the four tokens around a pixel are weighted by
//     bilinear distance times how much the pixel's colour looks like that token's average colour (a joint bilateral
//     upsample), so a face edge follows the picture and not the 16 pixel blocks.
//  3. a temporal blend with the previous mask moved along the motion the Neural Rendering call already has. The old
//     value is clamped to within kHistoryClamp of the new one first, so a face that moves is never smeared by more
//     than that, and an area that has no motion vector or lies off screen takes the new value alone.
// One mask history belongs to one view of Neural Rendering (the state that also owns its other textures), and a
// resize, a format change or a view switch starts it again. With several model passes in one call the mask comes from
// the first pass (the cleanest picture); the resolve runs once per call.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace DlssNrSkinMask
{
enum Source : uint32_t
{
    kAuto = 0,   // the model's mask when there is a fresh one, else the colour test
    kColour = 1, // always the colour test (today's behaviour)
    kModel = 2,  // the model's mask when there is one; the colour test, with a note in the menu, when there is not
};

// Out of range reads as auto (clamped at every reader)
inline uint32_t ClampSource(uint32_t value) { return value <= kModel ? value : (uint32_t) kAuto; }

constexpr float kRampCentre = 0.35f;
constexpr float kRampWidth = 0.20f;
constexpr float kRangeSigma = 0.12f;   // colour distance (perceptual 0..1) at which a token's weight falls to 0.6
constexpr float kWeightFloor = 1e-3f;  // so a pixel unlike all four tokens still gets a bilinear answer
constexpr float kHistoryWeight = 0.5f; // share of the moved old mask in the result
constexpr float kHistoryClamp = 0.25f; // the old mask may differ from the new one by this much at most
constexpr uint32_t kMaxHeldEvaluations =
    3; // age (calls since made, +1) up to which a mask is held over calls that did not run the model

// The age of the held mask is counted in Neural Rendering calls and moves once per call, first thing, whatever route
// the call takes (a cached frame, a skipped resolve, a call that fails later). A long gap since the last call (Neural
// Rendering was off) forgets the mask: the first call after it never reads an old one.
constexpr uint64_t kForgetAfterMs = 500;
inline uint32_t AdvanceAge(uint32_t age, uint64_t lastMs, uint64_t nowMs)
{
    if (age == 0)
        return 0;
    if (lastMs != 0 && nowMs - lastMs > kForgetAfterMs)
        return 0;
    return age < 1000 ? age + 1 : age;
}
// "Faces only" runs before the model in a call, after the age moved: the mask of the call before has age 2
constexpr uint32_t kMaxHeldAgeForStyle = kMaxHeldEvaluations + 1;
inline bool StyleMaskUsable(uint32_t age) { return age >= 2 && age <= kMaxHeldAgeForStyle; }
// The per-region look reads the mask before the model like "Faces only" does, but with the edit cache at its default
// interval (4) the model runs one call in four, so the newest mask is age 5 at each model run: the look takes one call
// more than "Faces only". Older than this the look keeps its flat Rest values.
constexpr uint32_t kMaxHeldAgeForLook = kMaxHeldEvaluations + 2;
inline bool LookMaskUsable(uint32_t age) { return age >= 2 && age <= kMaxHeldAgeForLook; }

// What the per-region look really used for the skin mask in its latest call, for the menu and the log
enum class LookMask : uint32_t
{
    NotRun = 0, // the look has not written a texture yet (or is off)
    Used,       // the held mask of an earlier call
    NoneYet,    // no held mask (the model has not made one yet, or the size changed)
    TooOld,     // the held mask is older than kMaxHeldAgeForLook
    ColourTest, // Mask source = Colour test: the look never reads the model's mask
};
inline LookMask LookMaskUse(uint32_t source, uint32_t age, bool textureAtRest)
{
    if (ClampSource(source) == kColour)
        return LookMask::ColourTest;
    if (age == 0)
        return LookMask::NoneYet;
    if (!LookMaskUsable(age))
        return age > kMaxHeldAgeForLook ? LookMask::TooOld : LookMask::NoneYet;
    return textureAtRest ? LookMask::Used : LookMask::NoneYet;
}
inline std::atomic<uint32_t> gStatusLookMask { (uint32_t) LookMask::NotRun };
inline const char* LookMaskText(LookMask use)
{
    switch (use)
    {
    case LookMask::Used:
        return "used";
    case LookMask::NoneYet:
        return "none yet (flat at the Rest values)";
    case LookMask::TooOld:
        return "too old (flat at the Rest values)";
    case LookMask::ColourTest:
        return "not read, Mask source is Colour test (flat at the Rest values)";
    case LookMask::NotRun:
        break;
    }
    return "not used yet";
}

// The reader behind the model's mask ([DlssNr] ModelSkinMask, the "Read skin from the model" box). Three facts decide
// what the player has to do: the box now, the value it had at start (the reader is created only then) and whether the
// reader runs (it also stops after a fault, whatever the box says).
enum class ReaderState : uint32_t
{
    Running = 0,   // the reader runs
    BoxOff,        // box off, was off at start: turn it on, save, restart
    NeedsRestart,  // box on, but it was off at start
    GaveUp,        // started on and stopped after a fault: restart the game to try again (also with the box unticked)
};
inline ReaderState ReaderStateOf(bool boxOn, bool startedOn, bool running)
{
    if (running)
        return ReaderState::Running;
    if (startedOn)
        return ReaderState::GaveUp;
    return boxOn ? ReaderState::NeedsRestart : ReaderState::BoxOff;
}
inline const char* ReaderGaveUpText()
{
    return "the model reader stopped after a fault (see the log); restart the game to try again";
}
inline std::atomic<uint32_t> gStatusReader { (uint32_t) ReaderState::BoxOff };

inline float SmoothStep(float a, float b, float x)
{
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float Ramp(float score)
{
    if (!std::isfinite(score))
        return 0.0f;
    return SmoothStep(kRampCentre - 0.5f * kRampWidth, kRampCentre + 0.5f * kRampWidth, score);
}

// Weight of one of the four tokens for a pixel: bilinear share times the colour likeness
inline float TokenWeight(float bilinear, float colourDistance)
{
    const float likeness = std::exp(-0.5f * colourDistance * colourDistance / (kRangeSigma * kRangeSigma));
    return bilinear * std::max(likeness, kWeightFloor);
}

inline float BlendHistory(float current, float moved)
{
    const float old = std::clamp(moved, current - kHistoryClamp, current + kHistoryClamp);
    return std::clamp(current + (old - current) * kHistoryWeight, 0.0f, 1.0f);
}

// Score stability ([DlssNr] SkinMaskStability). The model's score of a token wobbles from frame to frame on a steady
// picture (it is recurrent and runs in fp8), and the ramp above turns the wobble into mask flicker where a score hovers
// near the ramp. The wobble is removed at the SCORE, before the ramp, with one running average per token:
//   new = raw + (old - raw) * w,  w = memory * (1 - jump) * (1 - move)
//  - memory comes from the setting (0 = off: the raw score, exactly the old behaviour; 1 = the longest, kMaxMemory),
//  - jump gates it by how far the raw score is from the old average: a real change (an edge arriving, a face turning)
//  is
//    far bigger than the wobble, so the token takes the raw score at once and an edge does not smear,
//  - move gates it by the motion vector at the token's centre: a token that moves takes the raw score (no ghost trail).
// A running average of the score is cheaper and cleaner than a deadband on the mask: it needs one value per token and
// no extra state, and it is what the ramp needs (a stable input). The per-pixel mask blend above stays as it was.
constexpr float kMaxMemory = 0.95f; // share of the old average at stability 1 on a steady token
constexpr float kJumpLo = 0.15f;    // score difference where the average starts to give way
constexpr float kJumpHi = 0.40f;    // ... and where it is gone
constexpr float kMoveLo = 0.5f;     // motion at the token's centre, in pixels of the model's picture
constexpr float kMoveHi = 2.0f;

// Out of range reads as the default; not a number too (clamped at every reader)
constexpr float kDefaultStability = 0.9f;
inline float ClampStability(float value)
{
    return std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : kDefaultStability;
}

// The steady-token memory for a setting: 0 for 0, kMaxMemory for 1, quickly rising (0.8 at 0.6, 0.94 at 0.9)
inline float StabilityMemory(float stability)
{
    const float s = ClampStability(stability);
    const float rest = 1.0f - s;
    return kMaxMemory * (1.0f - rest * rest);
}

// One token's filtered score. old = the average of the call before (valid only when hasOld), movePx = the motion at the
// token's centre in pixels (0 when there is no motion texture)
inline float FilterScore(float raw, float old, bool hasOld, float memory, float movePx)
{
    if (!hasOld || !(memory > 0.0f) || !std::isfinite(raw) || !std::isfinite(old))
        return raw;
    const float jump = SmoothStep(kJumpLo, kJumpHi, std::fabs(raw - old));
    const float move = std::isfinite(movePx) ? SmoothStep(kMoveLo, kMoveHi, movePx) : 1.0f;
    const float w = memory * (1.0f - jump) * (1.0f - move);
    return raw + (old - raw) * w;
}

// Why the model's mask is not used for a frame (the menu and the log say it in words)
enum class Why : uint32_t
{
    None = 0,       // the model's mask is in use
    ChosenColour,   // SkinMaskSource = colour
    TapOff,         // ModelSkinMask is off (the "Read skin from the model" box, a restart)
    NoReading,      // the reader is on but has no reading for this model (warming up, another model, not tested)
    UnsupportedApi, // not Direct3D 12 (Vulkan, the Vulkan bridge, dxvk)
    RouteSkipped,   // this route never calls the mask pass (a cached frame of the edit cache)
    ControlsOff,    // the skin controls and the preview are off: no mask is made
    Stale,          // the model did not run this call and the last mask is too old
    WrongGrid,      // the token grid does not fit the model's picture
    PassFailed,     // the mask pass could not be built or recorded
    Implausible,    // the model's scores look like noise for this model (DlssNr_SkinPlausible.h): the colour test
};

struct Decision
{
    bool model = false;   // use the model's mask for this frame
    bool produce = false; // run the mask pass (a fresh map is there)
    Why why = Why::None;
};

struct Facts
{
    uint32_t source = kAuto;
    bool d3d12 = true;              // the model tap serves this API
    bool tapEnabled = false;        // ModelSkinMask is on (the reader exists)
    bool tapRunning = false;        // ModelTap::GetOutput has a reading (for our device)
    bool freshMap = false;          // the model ran in this call and the pass's counter moved
    bool gridFits = false;          // the grid covers the model's picture
    bool pass = true;               // the mask pass is available
    bool implausible = false;       // the scores were judged implausible (DlssNr_SkinPlausible.h)
    uint32_t heldAge = 0xFFFFFFFFu; // calls since the last produced mask (0xFFFFFFFF: none)
    bool heldSize = false;          // the held mask has the size this resolve needs
};

inline Decision Decide(const Facts& f)
{
    Decision d;
    if (ClampSource(f.source) == kColour)
        d.why = Why::ChosenColour;
    else if (!f.d3d12)
        d.why = Why::UnsupportedApi;
    else if (!f.tapRunning)
        d.why = f.tapEnabled ? Why::NoReading : Why::TapOff;
    else if (f.implausible)
        d.why = Why::Implausible;
    else if (!f.pass)
        d.why = Why::PassFailed;
    else if (f.freshMap && !f.gridFits)
        d.why = Why::WrongGrid;
    else if (f.freshMap)
        d.model = d.produce = true;
    else if (f.heldSize && f.heldAge <= kMaxHeldEvaluations)
        d.model = true; // the model did not run in this call: the last mask stands
    else
        d.why = Why::Stale;
    return d;
}

inline const char* WhyText(Why why, ReaderState reader = ReaderState::BoxOff)
{
    switch (why)
    {
    case Why::None:
        return "model";
    case Why::ChosenColour:
        return "colour (chosen)";
    case Why::TapOff:
        if (reader == ReaderState::GaveUp)
            return "colour (the model reader stopped after a fault (see the log); restart the game to try again)";
        return reader == ReaderState::NeedsRestart
                   ? "colour (restart the game: \"Read skin from the model\" is on now but was off at start)"
                   : "colour (the model mask is off: turn on \"Read skin from the model\" in the Skin mask card, "
                     "press Save Settings and restart)";
    case Why::NoReading:
        return "colour (the model reader is on but has no reading for this model yet; the log says why)";
    case Why::UnsupportedApi:
        return "colour (the model mask is Direct3D 12 only)";
    case Why::RouteSkipped:
        return "colour (this route does not use the model mask)";
    case Why::ControlsOff:
        return "none (the skin controls and the preview are off)";
    case Why::Stale:
        return "colour (no fresh model map this frame)";
    case Why::WrongGrid:
        return "colour (the model's token grid does not fit the picture)";
    case Why::PassFailed:
        return "colour (the mask pass failed)";
    case Why::Implausible:
        return "colour (the model's mask looks wrong for this model)";
    }
    return "colour";
}

// Grid check: the tokens must cover the model's picture and not exceed it by more than a padding of two blocks of 8
inline bool GridFits(unsigned cols, unsigned rows, unsigned modelW, unsigned modelH)
{
    if (cols == 0 || rows == 0 || modelW == 0 || modelH == 0 || cols > 4096 || rows > 4096)
        return false;
    const unsigned needCols = (modelW + 15) / 16, needRows = (modelH + 15) / 16;
    return cols >= needCols && cols <= needCols + 16 && rows >= needRows && rows <= needRows + 16;
}

// What the latest resolve did, for the menu and the log (written by the renderer, read by the menu thread)
inline std::atomic<uint32_t> gStatusWhy { (uint32_t) Why::ChosenColour };
inline std::atomic<bool> gStatusSeen { false }; // a resolve has decided at least once

// The mask pass's constants (dlssnr_skinmask.hlsl cbuffer, same order, flat 4-byte scalars)
struct alignas(256) Constants
{
    uint32_t Width, Height; // the mask (the resolve's output size)
    uint32_t Cols, Rows;    // token grid
    float ModelW, ModelH;   // the model's picture in pixels
    float RampCentre, RampWidth;
    float WhiteInv; // linear HDR: 1 / white point; 0 = the picture is already display encoded
    float RangeSigma;
    uint32_t HasHistory;
    float HistoryWeight, HistoryClamp;
    uint32_t HasMotion;
    uint32_t MotionW, MotionH, MotionBaseX, MotionBaseY; // the motion texture's valid region
    float MvToUvX, MvToUvY; // vector units -> uv displacement (previous = current + mv * this)
    // Compress screen edges: the model ran on the packed picture, the mask is made on the native one. Options[1] = 1
    // turns the mapping on (Options[0] is the smooth curve flag the warp code reads); the rest is the layout's own
    // constants (SetWarp copies them, the names are the spatial shader's).
    uint32_t Options[4];
    float NativeWorkSize[4], BandCenter[4], SideNeg[4], SidePos[4], SideWorkNeg[4], SideWorkPos[4], SideEdgeSlope[4],
        WorkScale[4];
};
static_assert(sizeof(Constants) == 256);

// The score filter's constants (dlssnr_skinscore.hlsl cbuffer, same order, flat 4-byte scalars)
struct alignas(256) ScoreConstants
{
    uint32_t Cols, Rows;
    uint32_t HasOld;    // the old average is valid (the call before made a mask, same grid, no reset)
    uint32_t HasMotion; // a motion texture to read at the token centres
    uint32_t MotionW, MotionH, MotionBaseX, MotionBaseY;
    float ModelW, ModelH;
    float MvToUvX, MvToUvY; // vector units -> uv displacement
    float Memory;           // StabilityMemory(setting)
    float JumpLo, JumpHi, MoveLo, MoveHi;
};
static_assert(sizeof(ScoreConstants) == 256);

// The packed layout's mapping (a pw::ShaderConstants, DlssNr::Spatial::MakeConstants(layout, ...).warp). Any constants
// block with the same Options / layout members takes it: this one and the per-region look's (DlssNr_RegionLook.h).
template <class Block, class WarpConstants> inline void SetWarp(Block& c, const WarpConstants& w)
{
    c.Options[0] = w.mode; // 3 = smooth curve, 2 = the other
    c.Options[1] = 1u;
    c.Options[2] = c.Options[3] = 0u;
    const auto put = [](float (&out)[4], float a, float b, float x, float y)
    {
        out[0] = a;
        out[1] = b;
        out[2] = x;
        out[3] = y;
    };
    put(c.NativeWorkSize, w.nativeWidth, w.nativeHeight, w.workWidth, w.workHeight);
    put(c.BandCenter, w.bandCenterX, w.bandCenterY, w.workCenterX, w.workCenterY);
    put(c.SideNeg, w.halfSpanNegX, w.halfSpanNegY, w.sideCenterNegX, w.sideCenterNegY);
    put(c.SidePos, w.halfSpanPosX, w.halfSpanPosY, w.sideCenterPosX, w.sideCenterPosY);
    put(c.SideWorkNeg, w.sideWorkNegX, w.sideWorkNegY, w.sideCompressionNegX, w.sideCompressionNegY);
    put(c.SideWorkPos, w.sideWorkPosX, w.sideWorkPosY, w.sideCompressionPosX, w.sideCompressionPosY);
    put(c.SideEdgeSlope, w.sideEdgeSlopeNegX, w.sideEdgeSlopeNegY, w.sideEdgeSlopePosX, w.sideEdgeSlopePosY);
    put(c.WorkScale, w.workScaleX, w.workScaleY, 0.0f, 0.0f);
}
} // namespace DlssNrSkinMask
