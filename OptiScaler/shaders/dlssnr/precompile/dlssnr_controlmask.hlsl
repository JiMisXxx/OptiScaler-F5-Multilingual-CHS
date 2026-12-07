// The control texture of the per-region look (DlssNr_RegionLook.h says why and how): one RGBA8 texel per pixel of the
// model's picture, G = Local tone multiplier, B = Local structure multiplier, R = A = 1. The multipliers are
// lerp(rest, skin, held skin mask); with no held mask they are the rest values everywhere.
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
};

Texture2D<float>    gMask : register(t3);
RWTexture2D<float4> gOut  : register(u1);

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
        m = MaskAt((float2(id.xy) + 0.5) / float2(gWidth, gHeight));
        m = isfinite(m) ? saturate(m) : 0.0;
    }
    gOut[id.xy] = float4(1.0, lerp(gToneRest, gToneSkin, m), lerp(gStructureRest, gStructureSkin, m), 1.0);
}
