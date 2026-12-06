#pragma once

// Skin softening on Direct3D 12: after the Neural Rendering resolve (and the skin / non-skin strength edit), the skin
// the model's mask marks is scattered a little, like light under skin. One compute pass
// (precompile/dlssnr_skinscatter.hlsl) reads the finished picture and the mask and writes the softened picture; the
// same rules and numbers are here for the renderer, the menu and the tests.
//
// Method (our own, written from the idea of subsurface scattering; nothing taken from another renderer):
//  - a low band of the picture (a 5x5 box from nine bilinear fetches, each weighed by the edge stop below against the
//  pixel
//    itself, so it does not reach across a hard edge) is the centre of the blur;
//  - ten spiral taps (golden angle, radii spread evenly in area) over a disc of the chosen radius, each fetched
//  bilinearly
//    from the picture and from the mask, so only skin the mask marks contributes (a hand next to a jersey does not
//    pull the jersey in);
//  - the taps' weight is a gaussian per colour channel, wider for red than for green and blue (red scatters furthest
//    under skin), times the mask at the tap, times an edge stop that compares the tap's lightness and
//    red-minus-lightness with the centre's: eyes, lips, nostril, brow, hairline and jersey borders stay sharp;
//  - "detail kept" puts a share of the picture minus its low band (pores, grain, fine texture) back on the blurred
//  band;
//  - the result is blended in by mask x strength. Mask 0 (or strength 0) leaves the pixel exactly as it was.
// The edge stop and the blur work on the picture as it would be displayed: linear HDR is square-root encoded with the
// white point first, so the stop sees steps the way an eye does and a bright highlight does not outvote its neighbours.
//
// It runs only with the model's skin mask (never the colour test: that one marks warm scenery too and would soften it).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace DlssNrSkinScatter
{
constexpr float kDefaultStrength = 0.5f;
constexpr float kDefaultRadius = 11.0f; // pixels at kReferenceLines output lines
constexpr float kDefaultDetail = 0.6f;
constexpr float kDefaultRed = 1.0f;

constexpr float kMinRadius = 2.0f;
constexpr float kMaxRadius = 24.0f;
constexpr float kMaxRed = 1.5f;
constexpr float kReferenceLines = 1152.0f;
constexpr int kTaps = 10;

// The gaussians' widths (pixels) for a disc of kSigmaRadius pixels; other radii scale them
constexpr float kSigmaRed = 7.0f, kSigmaGreen = 3.5f, kSigmaBlue = 2.0f; // at a radius of kSigmaRadius
constexpr float kSigmaRadius = 14.0f;

constexpr float kEdgeLightness = 0.12f; // relative lightness step at which the edge stop has fallen to e^-1
constexpr float kEdgeLightnessFloor = 0.01f;
constexpr float kEdgeRed = 0.03f;   // red-minus-lightness step at which it has
constexpr float kMaskFloor = 0.01f; // a pixel with a mask below this is left alone and costs one fetch
constexpr float kGoldenAngle = 2.39996323f;

inline float ClampStrength(float v) { return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : kDefaultStrength; }
inline float ClampRadius(float v) { return std::isfinite(v) ? std::clamp(v, kMinRadius, kMaxRadius) : kDefaultRadius; }
inline float ClampDetail(float v) { return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : kDefaultDetail; }
inline float ClampRed(float v) { return std::isfinite(v) ? std::clamp(v, 0.0f, kMaxRed) : kDefaultRed; }

// The disc's radius in pixels for an output of this height
inline float RadiusPixels(float radiusAtReference, unsigned int outputHeight)
{
    return ClampRadius(radiusAtReference) * (float) std::max(outputHeight, 1u) / kReferenceLines;
}

// Sigma of one channel's gaussian for a disc radius: the red-minus-blue excess is scaled by the "red spread" setting
inline float Sigma(int channel, float redSpread, float radiusPx)
{
    const float base = channel == 0 ? kSigmaRed : channel == 1 ? kSigmaGreen : kSigmaBlue;
    return (kSigmaBlue + (base - kSigmaBlue) * ClampRed(redSpread)) * radiusPx / kSigmaRadius;
}

enum class Why : uint32_t
{
    Off = 0,        // the setting is off (nothing to say)
    On,             // running on the model's mask
    UnsupportedApi, // not Direct3D 12
    NoModelMask,    // the mask for this frame is the colour test (or none): the pass stays off, the mask line says why
    NotRun,         // this frame the pass did not run (a cached frame without a held mask, Finished Picture, ...)
    PassFailed,     // the pipeline or its scratch picture could not be made
    Preparing,      // the shader is still being built on a worker thread (seconds on some drivers); never a wait
};

inline const char* WhyText(Why why)
{
    switch (why)
    {
    case Why::Off:
        return "off";
    case Why::On:
        return "running on the model's skin mask";
    case Why::UnsupportedApi:
        return "Direct3D 12 only: not available on this API";
    case Why::NoModelMask:
        return "off for now: it needs the model's skin mask, and this frame has none";
    case Why::NotRun:
        return "waiting: no frame has run it yet";
    case Why::PassFailed:
        return "off: the pass could not be built or given a scratch picture";
    case Why::Preparing:
        return "preparing the shader";
    }
    return "off";
}

struct Facts
{
    bool wanted = false; // [DlssNr] SkinScatter
    bool d3d12 = true;
    bool modelMask = false;      // the mask for this frame is the model's
    bool pass = true;            // pipeline and scratch exist
    bool preparing = false;      // the worker is still building the shader
    bool pipelineFailed = false; // the shader build failed
};

inline Why Decide(const Facts& f)
{
    if (!f.wanted)
        return Why::Off;
    if (!f.d3d12)
        return Why::UnsupportedApi;
    if (f.preparing)
        return Why::Preparing;
    if (f.pipelineFailed)
        return Why::PassFailed;
    if (!f.modelMask)
        return Why::NoModelMask;
    if (!f.pass)
        return Why::PassFailed;
    return Why::On;
}

inline std::atomic<uint32_t> gStatusWhy { (uint32_t) Why::Off };
inline std::atomic<bool> gStatusSeen { false }; // a frame has decided at least once

// One pixel's maths on the CPU, the reference the shader test compares with. `lowBand` is the box band at the centre,
// `taps` the ten fetched samples (encoded picture, mask at the tap); all values already encoded for display.
struct Rgb
{
    float r, g, b;
};

inline float Lightness(const Rgb& c) { return 0.299f * c.r + 0.587f * c.g + 0.114f * c.b; }

inline Rgb Combine(const Rgb& pixel, const Rgb& lowBand, const Rgb* taps, const float* tapMask, const float* tapRadius,
                   float maskHere, float strength, float detail, float redSpread, float radiusPx)
{
    const float lowL = Lightness(lowBand);
    const float lowCr = lowBand.r - lowL;
    float accum[3] = { lowBand.r, lowBand.g, lowBand.b };
    float weight[3] = { 1.0f, 1.0f, 1.0f };
    for (int i = 0; i < kTaps; ++i)
    {
        const float tl = Lightness(taps[i]);
        const float dl = (tl - lowL) / (kEdgeLightness * lowL + kEdgeLightnessFloor);
        const float dc = ((taps[i].r - tl) - lowCr) / kEdgeRed;
        const float edge = std::exp(-(dl * dl + dc * dc));
        const float v[3] = { taps[i].r, taps[i].g, taps[i].b };
        for (int c = 0; c < 3; ++c)
        {
            const float s = Sigma(c, redSpread, radiusPx);
            const float w = std::exp(-tapRadius[i] * tapRadius[i] / (2.0f * s * s)) * tapMask[i] * edge;
            accum[c] += v[c] * w;
            weight[c] += w;
        }
    }
    const float px[3] = { pixel.r, pixel.g, pixel.b };
    const float lo[3] = { lowBand.r, lowBand.g, lowBand.b };
    float out[3];
    const float k = std::clamp(maskHere * ClampStrength(strength), 0.0f, 1.0f);
    for (int c = 0; c < 3; ++c)
    {
        const float scattered = accum[c] / weight[c] + ClampDetail(detail) * (px[c] - lo[c]);
        out[c] = px[c] + (scattered - px[c]) * k;
    }
    return { out[0], out[1], out[2] };
}

// Constants of the pass (one 256 byte block)
struct alignas(256) Constants
{
    uint32_t Width, Height;      // the picture's active size
    float TexelW, TexelH;        // 1 / the texture's size (the picture may sit in a bigger texture)
    float Radius;                // disc radius in pixels (RadiusPixels)
    float Strength, Detail, Red; // clamped
    float WhiteInv;              // linear HDR: 1 / white point; 0 = the picture is already display encoded
    float MaskFloor;
    uint32_t MaskW, MaskH; // the mask's size (the resolve's output size)
    float Pad[4];
};
static_assert(sizeof(Constants) == 256);
} // namespace DlssNrSkinScatter
