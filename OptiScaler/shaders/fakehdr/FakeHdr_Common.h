#pragma once

#include <algorithm>
#include <cstdint>

// The look's parameters. The original shader exposes the same three values; its defaults are kept
// so the effect matches MagpieExtras unless the player changes them.
struct FakeHdrSettings
{
    float Power = 1.3f;
    float Radius1 = 0.79f;
    float Radius2 = 0.87f;
    bool LinearInput = false; // the game renders in linear light even when the display is SDR
    // Display white in the picture's linear units; highlights above it are carried through unchanged. Every route
    // leaves it at 1.0. The game's pre-exposure alone is not it: F5Lut_Common.h's white point is pre-exposure divided
    // by the game's exposure texture, which this pass does not read.
    float LinearWhite = 1.0f;
};

// Hand-edited ini values and menu input both go through this, so no path can feed a bad value to the shader.
inline FakeHdrSettings ClampFakeHdrSettings(float power, float radius1, float radius2)
{
    return { std::clamp(power, 0.0f, 8.0f), std::clamp(radius1, 0.0f, 8.0f), std::clamp(radius2, 0.0f, 8.0f) };
}

// Where the look lands inside the resources: the source holds the same rectangle at its own origin
// (a copy or an intermediate the size of the view), the destination is written at X, Y. Zero width or
// height means the whole resource at (0, 0), which is every route but the two "w/ DX12" bridges:
// their game output can hold more than this view (dynamic resolution in a larger target, side by side
// views), and the rest must keep the game's pixels (tests/fakehdr_rules_smoke.cpp).
struct FakeHdrRegion
{
    uint32_t X = 0;
    uint32_t Y = 0;
    uint32_t Width = 0;
    uint32_t Height = 0;
};

// The picture's colour space, in native/FrameContract.h's ColorSpace order. This header's own plain
// enum keeps the shader backends and the host tests free of that header's D3D12 includes; the native
// driver maps the two.
enum class FakeHdrColourSpace
{
    Srgb = 0,
    ScRgb = 1,
    Pq = 2
};

// scRGB is the linear one (1.0 = 80 nits): the look takes its display-space branch there. Srgb is
// display-referred already and takes the look as it is.
inline bool FakeHdrIsLinearInput(FakeHdrColourSpace space) { return space == FakeHdrColourSpace::ScRgb; }

// PQ is not linear and has no white point to decode it against on the native path, so the look skips
// it there (the menu says so).
inline bool FakeHdrAppliesTo(FakeHdrColourSpace space) { return space != FakeHdrColourSpace::Pq; }

struct alignas(256) FakeHdrConstants
{
    uint32_t OutputWidth = 0;
    uint32_t OutputHeight = 0;
    float Power = 1.3f;
    float Radius1 = 0.79f;
    float Radius2 = 0.87f;
    uint32_t LinearInput = 0;
    float LinearWhite = 1.0f;
    uint32_t OutputOffsetX = 0;
    uint32_t OutputOffsetY = 0;
};
