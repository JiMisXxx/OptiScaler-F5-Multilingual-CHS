// The control texture of the per-region look (DlssNr_RegionLook.h says why and how): one RGBA8 texel per pixel of the
// model's picture, G = Local tone multiplier, B = Local structure multiplier, R = A = 1. The multipliers are
// lerp(rest, skin, held skin mask); with no held mask they are the rest values everywhere.
// The held mask is always on the native screen. With Compress screen edges the texture is the packed picture, so each
// texel is unpacked to its native uv before the mask is read (the same mapping as NativeUvOf in dlssnr_skinmask.hlsl).
// Same root signature as the skin mask pass (t3 the held mask, u1 the output, b0 constants, s0 unused).
cbuffer Params : register(b0)
{
    uint gWidth;
    uint gHeight;
    uint gMaskW;
    uint gMaskH;
    uint gHasMask;
    uint gPad0;
    uint gPad1;
    uint gPad2;
    float gToneRest;
    float gToneSkin;
    float gStructureRest;
    float gStructureSkin;
    // Compress screen edges: gOptions.y = 1 when the texture is the packed picture, else all of this is zero. The names
    // are the spatial shader's own, so dlssnr_spatial_warp.hlsli is the same code (gOptions.x = 3 is the smooth curve).
    uint4  gOptions;
    float4 gNativeWorkSize;
    float4 gBandCenter;
    float4 gSideNeg;
    float4 gSidePos;
    float4 gSideWorkNeg;
    float4 gSideWorkPos;
    float4 gSideEdgeSlope;
    float4 gWorkScale;
};

Texture2D<float>    gMask : register(t3);
RWTexture2D<float4> gOut  : register(u1);

#include "dlssnr_spatial_warp.hlsli"

// Where the held (native) mask is read for a texel: its own uv in the plain case; with compression the texel is a pixel of
// the packed picture, unpacked to a pixel of the native frame
float2 NativeUvOf(float2 modelPixel)
{
    if (gOptions.y == 0u)
        return modelPixel / float2(gWidth, gHeight);
    return saturate(PwUnpack(modelPixel) / gNativeWorkSize.xy);
}

// Bilinear read of the held mask by hand (a 32-bit float texture need not filter)
float MaskAt(float2 uv)
{
    const float2 p = uv * float2(gMaskW, gMaskH) - 0.5;
    const int2 p0 = (int2) floor(p);
    const float2 f = p - float2(p0);
    const int2 hi = int2(gMaskW - 1, gMaskH - 1);
    const float a = gMask.Load(int3(clamp(p0, int2(0, 0), hi), 0));
    const float b = gMask.Load(int3(clamp(p0 + int2(1, 0), int2(0, 0), hi), 0));
    const float c = gMask.Load(int3(clamp(p0 + int2(0, 1), int2(0, 0), hi), 0));
    const float d = gMask.Load(int3(clamp(p0 + int2(1, 1), int2(0, 0), hi), 0));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

[numthreads(8, 8, 1)]
void ControlMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gWidth || id.y >= gHeight)
        return;

    float m = 0.0;
    if (gHasMask != 0 && gMaskW != 0 && gMaskH != 0)
    {
        m = MaskAt(NativeUvOf(float2(id.xy) + 0.5));
        m = isfinite(m) ? saturate(m) : 0.0;
    }
    gOut[id.xy] = float4(1.0, lerp(gToneRest, gToneSkin, m), lerp(gStructureRest, gStructureSkin, m), 1.0);
}
