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
    bool LinearInput = false; // the game renders in linear HDR even when the display is SDR
};

// Hand-edited ini values and menu input both go through this, so no path can feed a bad value to the shader.
inline FakeHdrSettings ClampFakeHdrSettings(float power, float radius1, float radius2)
{
    return { std::clamp(power, 0.0f, 8.0f), std::clamp(radius1, 0.0f, 8.0f),
             std::clamp(radius2, 0.0f, 8.0f) };
}

struct alignas(256) FakeHdrConstants
{
    uint32_t OutputWidth = 0;
    uint32_t OutputHeight = 0;
    float Power = 1.3f;
    float Radius1 = 0.79f;
    float Radius2 = 0.87f;
    uint32_t LinearInput = 0;
    float _pad0 = 0.0f;
    float _pad1 = 0.0f;
};
