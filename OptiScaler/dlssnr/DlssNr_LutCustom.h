#pragma once

// Picture adjustments for the post-NR LUT stack (contributor PR #370, Daltro Augusto; reworked on take-over): eight
// controls (exposure, brightness, gamma, blacks, whites, contrast, temperature, saturation) baked into a lattice that
// joins the stack as its last layer (DlssNr_LutChain.h), so the GPU passes, the D3D12 / D3D11 / Vulkan steps and the NR
// stage need nothing of their own. Every control at 0 is no layer at all: nothing is baked, uploaded or dispatched.
// Pure and free of D3D/Vulkan types, so tests/f5lut_adjust_smoke.cpp runs it on the host.
//
// Where each control works (the lattice is indexed by the display value the LUT pass hands the stack, dlssnr_lut.hlsl
// DecodeToDisplay01, and FrameDecode says what that value stands for):
//  - The display value is first decoded to light relative to the frame's white: sRGB (or gamma 2.2) for SDR, sRGB for
//    PQ (the pass hands light up to paper white, clipped above it), sRGB then Neutwo's inverse on the peak channel for
//    Linear HDR (scene light, open-ended).
//  - Exposure and temperature are gains on that light (temperature per channel, as a white balance is, normalised so a
//    grey keeps its luminance). Saturation scales chroma in Oklab, so the hue angle stays; a colour pushed outside the
//    primaries is only taken as far as it stays inside them, so no channel is clipped (which would turn the hue).
//  - The tone controls (contrast, gamma, blacks, whites, brightness down) are curves on one tone value per pixel: its
//    luminance, sRGB-encoded (gamma 2.2 on such frames), 0 black and 1 white (display white on SDR, paper white on PQ
//    and Linear HDR), so a colour and a grey of the same luminance move together. The result is one ratio on all three
//    channels (hue and saturation hold), capped where brightening would take a channel past white (a channel already
//    above paper white on Linear HDR is not brightened), so nothing is clipped: on a ramp of one colour every channel
//    rises, flat where the cap holds it at white. Every curve keeps 0 and 1 (brightness alone moves the black level),
//    and a pixel whose luminance is above white is left alone; on Linear HDR the curves also ease into identity just
//    below paper white (ToneRoll), so they meet the untouched highlights with slope 1. Exposure is the only control
//    that scales light above white. Brightness up raises the black level of each channel's own tone value instead, as
//    a TV's brightness does: black becomes grey and faint colour noise near black stays faint.
//  - Back to the display value: Linear HDR through Neutwo on the peak channel (no clip at any light); SDR / PQ scaled
//    down by the peak channel when it is above white (one scalar: the hue holds where a per-channel clip would turn
//    it).

#include "DlssNr_Lut.h"
#include "DlssNr_LutSpaces.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace DlssNr
{
struct CustomLutParams
{
    float exposure = 0.0f;    // EV, -3..+3
    float brightness = 0.0f;  // -1..+1: black level up / down, white stays
    float gamma = 0.0f;       // -1..+1: + brighter midtones
    float blacks = 0.0f;      // -1..+1: + lifts the dark tones, black stays
    float whites = 0.0f;      // -1..+1: + brightens the bright tones, white stays
    float contrast = 0.0f;    // -1..+1: around mid grey
    float temperature = 0.0f; // -1..+1: + warmer, - cooler
    float saturation = 0.0f;  // -1..+1: -1 grey
};

// The ranges the controls are read with (Config clamps the ini to them too).
constexpr float kAdjustExposureMax = 3.0f;
constexpr float kAdjustControlMax = 1.0f;

// Below this a control counts as 0 (a slider dragged back to the middle lands within float noise of it).
constexpr float kAdjustNeutralEps = 1e-4f;

inline bool IsNeutralCustomLut(const CustomLutParams& p)
{
    const auto z = [](float v) { return !(std::fabs(v) > kAdjustNeutralEps); }; // NaN counts as 0
    return z(p.exposure) && z(p.brightness) && z(p.gamma) && z(p.blacks) && z(p.whites) && z(p.contrast) &&
           z(p.temperature) && z(p.saturation);
}

// The controls as they are applied: clamped to their ranges, NaN as 0.
inline CustomLutParams ClampCustomLut(const CustomLutParams& p)
{
    const auto c = [](float v, float m) { return std::isfinite(v) ? std::clamp(v, -m, m) : 0.0f; };
    return { c(p.exposure, kAdjustExposureMax),   c(p.brightness, kAdjustControlMax), c(p.gamma, kAdjustControlMax),
             c(p.blacks, kAdjustControlMax),      c(p.whites, kAdjustControlMax),     c(p.contrast, kAdjustControlMax),
             c(p.temperature, kAdjustControlMax), c(p.saturation, kAdjustControlMax) };
}

namespace Adjust
{
constexpr float kLumaR = 0.2126f, kLumaG = 0.7152f, kLumaB = 0.0722f; // BT.709
constexpr float kMidGrey = 0.18f;
// Neutwo's inverse is clamped where NeutwoDecode clamps it (dlssnr_replace_curve.hlsli), the light kLatticeMaxLight.
constexpr float kNeutwoMax = 0.999999f;

inline float Luma(const float v[3]) { return kLumaR * v[0] + kLumaG * v[1] + kLumaB * v[2]; }

inline float SrgbEncode(float l)
{
    l = std::max(l, 0.0f);
    return l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f;
}

// Not clamped at 1: a tone value above white (an SDR pixel pushed over it by exposure) stays above it.
inline float SrgbDecode(float v)
{
    v = std::max(v, 0.0f);
    return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

inline float Neutwo(float x) { return x / std::sqrt(x * x + 1.0f); }

inline float NeutwoInverse(float y)
{
    y = std::clamp(y, 0.0f, kNeutwoMax);
    return y / std::sqrt(std::max(1.0f - y * y, 1e-8f));
}

// A display value -> light relative to white (see the header comment).
inline void DisplayToLight(FrameDecode d, const float in[3], float out[3])
{
    for (int c = 0; c < 3; ++c)
    {
        const float v = std::clamp(in[c], 0.0f, 1.0f);
        out[c] = d == FrameDecode::Gamma22 ? std::pow(v, 2.2f) : SrgbDecode(v);
    }
    if (d != FrameDecode::LinearHdr)
        return;

    const float m = std::max({ out[0], out[1], out[2] });
    if (m > 1e-7f)
    {
        const float scale = NeutwoInverse(m) / m;
        for (int c = 0; c < 3; ++c)
            out[c] *= scale;
    }
}

// The inverse; light above white on SDR / PQ is scaled down by the peak channel.
inline void LightToDisplay(FrameDecode d, const float in[3], float out[3])
{
    float v[3] = { std::max(in[0], 0.0f), std::max(in[1], 0.0f), std::max(in[2], 0.0f) };
    const float m = std::max({ v[0], v[1], v[2] });
    float scale = 1.0f;
    if (d == FrameDecode::LinearHdr)
        scale = m > 1e-7f ? Neutwo(m) / m : 1.0f;
    else if (m > 1.0f)
        scale = 1.0f / m;

    for (int c = 0; c < 3; ++c)
    {
        const float l = std::min(v[c] * scale, 1.0f);
        out[c] = d == FrameDecode::Gamma22 ? std::pow(l, 1.0f / 2.2f) : SrgbEncode(l);
    }
}

// Luminance (light relative to white) -> the tone value the curves work on, and back: 1 is white on every decode, so
// on Linear HDR the curves end at paper white and light above it passes through (ToneCurve leaves t >= 1 alone).
inline float ToneFromLuma(FrameDecode d, float y)
{
    if (d == FrameDecode::Gamma22)
        return std::pow(std::max(y, 0.0f), 1.0f / 2.2f);
    return SrgbEncode(y);
}

inline float LumaFromTone(FrameDecode d, float t)
{
    if (d == FrameDecode::Gamma22)
        return std::pow(std::max(t, 0.0f), 2.2f);
    return SrgbDecode(t);
}

// The LUT pass's Linear HDR near-white guard (dlssnr_lut.hlsl, after the encode), on display values: `in` is what the
// pass handed the stack, `graded` what the stack made of it. Where either is near display white (peak 0.80-0.95,
// blended in) the light goes back at the input's own Neutwo scalar instead of through Neutwo's inverse of the result.
// Returned as the display value that Neutwo's inverse turns into that light, so a lattice can hold it: a stack with the
// adjustments after files bakes it for the files and has the pass skip it (Lut3D::outputsLight).
inline void BakeNearWhiteGuard(const float in[3], const float graded[3], float out[3])
{
    const float inPeak = std::max({ in[0], in[1], in[2] });
    const float nearWhite = std::max({ inPeak, graded[0], graded[1], graded[2] });
    const float k = std::clamp((nearWhite - 0.80f) / 0.15f, 0.0f, 1.0f);
    const float w = k * k * (3.0f - 2.0f * k);

    float y[3], ym = 0.0f;
    for (int c = 0; c < 3; ++c)
        ym = std::max(ym, y[c] = SrgbDecode(std::clamp(graded[c], 0.0f, 1.0f)));
    const float n = SrgbDecode(std::clamp(inPeak, 0.0f, 1.0f)); // Neutwo(m) of the input's peak light m
    const float back = n > 1e-6f ? NeutwoInverse(n) / n : 1.0f; // m / Neutwo(m)
    const float inverse = ym > 1e-6f ? NeutwoInverse(ym) / ym : 1.0f;

    float light[3];
    for (int c = 0; c < 3; ++c)
        light[c] = y[c] * (inverse + (back - inverse) * w);
    LightToDisplay(FrameDecode::LinearHdr, light, out);
}

// Oklab (Bjorn Ottosson), from linear BT.709 light.
inline void LinearToOklab(const float c[3], float lab[3])
{
    const float l = std::cbrt(0.4122214708f * c[0] + 0.5363325363f * c[1] + 0.0514459929f * c[2]);
    const float m = std::cbrt(0.2119034982f * c[0] + 0.6806995451f * c[1] + 0.1073969566f * c[2]);
    const float s = std::cbrt(0.0883024619f * c[0] + 0.2817188376f * c[1] + 0.6299787005f * c[2]);
    lab[0] = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
    lab[1] = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
    lab[2] = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
}

inline void OklabToLinear(const float lab[3], float c[3])
{
    const float l = lab[0] + 0.3963377774f * lab[1] + 0.2158037573f * lab[2];
    const float m = lab[0] - 0.1055613458f * lab[1] - 0.0638541728f * lab[2];
    const float s = lab[0] - 0.0894841775f * lab[1] - 1.2914855480f * lab[2];
    const float l3 = l * l * l, m3 = m * m * m, s3 = s * s * s;
    c[0] = 4.0767416621f * l3 - 3.3077115913f * m3 + 0.2309699292f * s3;
    c[1] = -1.2684380046f * l3 + 2.6097574011f * m3 - 0.3413193965f * s3;
    c[2] = -0.0041960863f * l3 - 0.7034186147f * m3 + 1.7076147010f * s3;
}

// Chroma times `factor` in Oklab (hue angle and Oklab lightness kept). More colour is eased into the edge of the
// primaries (a soft limit, within a small margin lifted by white), so the picture never needs a per-channel clip.
inline void ScaleChroma(float c[3], float factor)
{
    float lab[3];
    LinearToOklab(c, lab);
    const auto at = [&](float f, float out[3])
    {
        const float scaled[3] = { lab[0], lab[1] * f, lab[2] * f };
        OklabToLinear(scaled, out);
    };
    // "Inside the primaries" with a margin of 2% of the brightest channel (lifted back to 0 below): a colour on the
    // edge (a channel at 0) then still has room, as one a hair inside it does, instead of the room jumping from none to
    // a lot across the edge.
    const float noise = 0.02f * std::max({ c[0], c[1], c[2], 1e-6f });
    const auto inside = [&](float f)
    {
        float t[3];
        at(f, t);
        return std::min({ t[0], t[1], t[2] }) >= -noise;
    };

    float f = factor;
    if (factor > 1.0f)
    {
        // More colour: eased into the edge of the primaries instead of stopping hard at it. The largest factor still
        // inside, searched up to twice the one asked for, and a soft minimum of the two.
        float good = 1.0f, bad = 2.0f * factor;
        if (inside(bad))
            good = bad;
        else
            for (int i = 0; i < 12; ++i)
            {
                const float mid = 0.5f * (good + bad);
                (inside(mid) ? good : bad) = mid;
            }
        const float want = factor - 1.0f, room = good - 1.0f;
        f = room <= 0.0f ? 1.0f : 1.0f + want * room / std::pow(std::pow(want, 4.0f) + std::pow(room, 4.0f), 0.25f);
    }
    else if (!inside(f))
    {
        // less colour leaving the primaries (rare): the nearest factor inside, toward 1
        float good = 1.0f, bad = f;
        for (int i = 0; i < 12; ++i)
        {
            const float mid = 0.5f * (good + bad);
            (inside(mid) ? good : bad) = mid;
        }
        f = good;
    }

    // Within the margin a channel may land a little below 0: lifted by adding that much white to all three (keeps the
    // hue better than clipping the one channel).
    float out[3];
    at(f, out);
    const float lift = std::max(-std::min({ out[0], out[1], out[2] }), 0.0f);
    for (int i = 0; i < 3; ++i)
        c[i] = std::max(out[i] + lift, 0.0f);
}

// The tone curves on t in 0..1, in the order they apply. Each keeps t = 0 and t = 1 (brightness moves 0) and is
// monotonic over the whole range of its control; above 1 (an SDR pixel over white) the value passes through.
inline float ToneCurve(const CustomLutParams& p, float t, float pivot)
{
    if (t >= 1.0f)
        return t;
    t = std::max(t, 0.0f);

    // Contrast up: a power S around mid grey's tone value, slope 2^contrast there, 0 and 1 kept. Contrast down: a cubic
    // through 0, the pivot and 1, t + c/2 t (1 - t) (t - pivot) / (pivot (1 - pivot)): slope 1 + c/2 at the pivot and
    // finite everywhere (a power below 1 is infinitely steep at black and white, which a lattice cannot hold); it rises
    // over 0..1 for |c| <= 1 (its least slope is about 1 - |c|/2).
    if (p.contrast > 0.0f)
    {
        const float k = std::exp2(p.contrast);
        t = t < pivot ? pivot * std::pow(t / pivot, k)
                      : 1.0f - (1.0f - pivot) * std::pow((1.0f - t) / (1.0f - pivot), k);
    }
    else if (p.contrast < 0.0f)
        t = t + 0.5f * p.contrast * t * (1.0f - t) * (t - pivot) / (pivot * (1.0f - pivot));

    // Gamma: + lifts the midtones.
    if (p.gamma != 0.0f)
        t = std::pow(t, std::exp2(-p.gamma));

    // Blacks: a bump on the dark tones (largest at t = 1/3: 0.12 at full), black kept. With c = control x kBump the
    // slope is 1 + c (1 - 4t + 3t^2); that factor runs from -1/3 to 1 over 0..1, so the curve rises for |c| < 1
    // (|c| <= 0.81 here).
    constexpr float kBump = 0.12f * 27.0f / 4.0f; // 0.81: the bump's peak, 4/27 x kBump, is 0.12
    if (p.blacks != 0.0f)
        t = t + p.blacks * kBump * t * (1.0f - t) * (1.0f - t);

    // Whites: the same bump on the bright tones (largest at t = 2/3), white kept. Slope 1 + c (2t - 3t^2); that factor
    // runs from -1 to 1/3, so again it rises for |c| < 1.
    if (p.whites != 0.0f)
        t = t + p.whites * kBump * t * t * (1.0f - t);

    // Brightness down: the black level lowered by up to 0.2, white kept (a shadow below it is black). Brightness up is
    // BrightnessLift, per channel.
    if (p.brightness < 0.0f)
        t = std::max(t + 0.2f * p.brightness * (1.0f - t), 0.0f);

    return std::clamp(t, 0.0f, 1.0f);
}

// How much of a tone curve's change a tone value keeps. 1 on SDR / PQ, where white is the end of the picture. On Linear
// HDR it eases to 0 between kHdrToneRoll and white (smoothstep), so every curve meets the light above white (left
// alone) with the same value AND slope 1: no crease or flat band where an HDR sky passes through paper white. Every
// curve stays monotonic with it (checked over each control's range: the least slope stays >= 0).
constexpr float kHdrToneRoll = 0.6f; // tone value (sRGB of light), about 0.32x white

inline float ToneRoll(FrameDecode decode, float t)
{
    if (decode != FrameDecode::LinearHdr)
        return 1.0f;
    const float s = std::clamp((t - kHdrToneRoll) / (1.0f - kHdrToneRoll), 0.0f, 1.0f);
    return 1.0f - s * s * (3.0f - 2.0f * s);
}

// Brightness up: the black level raised by up to 0.2 on each channel's tone value, white kept, as a TV's brightness
// does: black becomes grey and faint colour near black stays faint (one ratio on all channels would blow it up).
inline float BrightnessLift(float brightness, float t) { return t >= 1.0f ? t : t + 0.2f * brightness * (1.0f - t); }

// Temperature as white-balance gains on light: warm raises red and lowers blue, normalised so a grey keeps its
// luminance.
inline void TemperatureGains(float temperature, float gains[3])
{
    gains[0] = 1.0f + 0.2f * temperature;
    gains[1] = 1.0f;
    gains[2] = 1.0f - 0.2f * temperature;
    const float y = Luma(gains);
    for (int c = 0; c < 3; ++c)
        gains[c] /= y;
}
} // namespace Adjust

// The adjustments on light relative to white (in place), for a frame decoded per `decode`.
inline void CustomLutAdjustLight(const CustomLutParams& params, FrameDecode decode, float io[3])
{
    using namespace Adjust;
    const CustomLutParams p = ClampCustomLut(params);
    if (IsNeutralCustomLut(p))
        return;
    float light[3] = { io[0], io[1], io[2] };

    if (p.exposure != 0.0f)
    {
        const float gain = std::exp2(p.exposure);
        for (float& c : light)
            c *= gain;
    }

    if (p.temperature != 0.0f)
    {
        float gains[3];
        TemperatureGains(p.temperature, gains);
        for (int c = 0; c < 3; ++c)
            light[c] *= gains[c];
    }

    if (p.saturation != 0.0f)
        ScaleChroma(light, 1.0f + p.saturation);

    if (p.contrast != 0.0f || p.gamma != 0.0f || p.blacks != 0.0f || p.whites != 0.0f || p.brightness < 0.0f)
    {
        // The tone value is the pixel's luminance, so a colour and a grey of the same luminance move together; the
        // result is one ratio on all channels (hue and saturation hold), capped where brightening would take a channel
        // past white (on Linear HDR: a channel already above paper white is not brightened at all).
        const float y = Luma(light);
        const float t = ToneFromLuma(decode, y);
        if (t < 1.0f && y > 1e-7f) // luminance at white and above: left alone
        {
            const float t2 = t + (ToneCurve(p, t, ToneFromLuma(decode, kMidGrey)) - t) * ToneRoll(decode, t);
            float ratio = LumaFromTone(decode, t2) / y;
            if (ratio > 1.0f)
            {
                const float m = std::max({ light[0], light[1], light[2] });
                ratio = std::min(ratio, m > 1.0f ? 1.0f : 1.0f / m);
            }
            for (float& c : light)
                c *= ratio;
        }
    }

    if (p.brightness > 0.0f)
        for (float& c : light)
        {
            const float t = ToneFromLuma(decode, c);
            c = LumaFromTone(decode, t + (BrightnessLift(p.brightness, t) - t) * ToneRoll(decode, t));
        }

    for (int c = 0; c < 3; ++c)
        io[c] = std::isfinite(light[c]) ? light[c] : 0.0f;
}

// One display value through the adjustments, to light relative to white.
inline void CustomLutApplyLight(const CustomLutParams& params, FrameDecode decode, const float in[3], float out[3])
{
    Adjust::DisplayToLight(decode, in, out);
    CustomLutAdjustLight(params, decode, out);
}

// The same to a display value. With every control at 0 the output is the input, bit for bit (no decode/encode round
// trip).
inline void CustomLutApply(const CustomLutParams& params, FrameDecode decode, const float in[3], float out[3])
{
    if (IsNeutralCustomLut(ClampCustomLut(params)))
    {
        std::copy(in, in + 3, out);
        return;
    }
    float light[3];
    CustomLutApplyLight(params, decode, in, light);
    Adjust::LightToDisplay(decode, light, out);
    for (int c = 0; c < 3; ++c)
        if (!std::isfinite(out[c]))
            out[c] = 0.0f;
}

// Lattice side for the adjustments: smooth curves, so 33 points hold them; on a Linear HDR frame they are laid out
// over log light (kLatticeLinearHdr) and hold light (Lut3D::outputsLight), so highlights get lattice points of their
// own.
constexpr int kAdjustLutSize = 33;
// A Linear HDR lattice of light spans ~15 stops: 65 points (a quarter stop a step), as a baked stack with files has.
constexpr int kAdjustLutSizeLinearHdr = 65;

inline Lut3D BuildCustomLut(const CustomLutParams& params, FrameDecode decode)
{
    Lut3D lut;
    const int n = decode == FrameDecode::LinearHdr ? kAdjustLutSizeLinearHdr : kAdjustLutSize;
    lut.size = n;
    lut.latticeCoord = decode == FrameDecode::LinearHdr ? kLatticeLinearHdr : kLatticeEven;
    // Linear HDR: a lattice of light (indexed by and holding each channel's light in a log coordinate), written by the
    // pass as it is: a gain on light is a shift it holds exactly, and no display value near 1 has to be turned back
    // into light. SDR / PQ: display values, as a file holds.
    lut.outputsLight = decode == FrameDecode::LinearHdr;
    lut.rgb.resize((size_t) n * n * n * 3);

    // Linear HDR: each axis is light (LightFromLattice); SDR / PQ: display 0..1.
    std::vector<float> axis((size_t) n);
    for (int i = 0; i < n; ++i)
    {
        const float u = (float) i / (float) (n - 1);
        axis[(size_t) i] = lut.outputsLight ? LightFromLattice(u) : u;
    }

    for (int b = 0; b < n; ++b)
        for (int g = 0; g < n; ++g)
            for (int r = 0; r < n; ++r)
            {
                float v[3] = { axis[(size_t) r], axis[(size_t) g], axis[(size_t) b] };
                float* dst = &lut.rgb[(((size_t) b * n + g) * n + r) * 3];
                if (lut.outputsLight)
                {
                    CustomLutAdjustLight(params, decode, v);
                    for (int c = 0; c < 3; ++c)
                        dst[c] = LatticeFromLight(v[c]);
                }
                else
                    CustomLutApply(params, decode, v, dst);
            }
    return lut;
}

// What a bake was made from (the clamped controls and the frame decode), for the chain's key.
inline std::string CustomLutKey(const CustomLutParams& params, FrameDecode decode)
{
    const CustomLutParams p = ClampCustomLut(params);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "adjust e=%.4f b=%.4f g=%.4f bl=%.4f wh=%.4f c=%.4f t=%.4f s=%.4f d=%d", p.exposure,
                  p.brightness, p.gamma, p.blacks, p.whites, p.contrast, p.temperature, p.saturation, (int) decode);
    return buf;
}

// The adjustments as Config holds them (templated so this header stays free of Config.h).
template <typename ConfigT> inline CustomLutParams PostLutAdjustments(const ConfigT& cfg)
{
    CustomLutParams p;
    p.exposure = cfg.DlssNrPostLutExposure.value_or_default();
    p.brightness = cfg.DlssNrPostLutBrightness.value_or_default();
    p.gamma = cfg.DlssNrPostLutGamma.value_or_default();
    p.blacks = cfg.DlssNrPostLutBlacks.value_or_default();
    p.whites = cfg.DlssNrPostLutWhites.value_or_default();
    p.contrast = cfg.DlssNrPostLutContrast.value_or_default();
    p.temperature = cfg.DlssNrPostLutTemperature.value_or_default();
    p.saturation = cfg.DlssNrPostLutSaturation.value_or_default();
    return p;
}

} // namespace DlssNr
