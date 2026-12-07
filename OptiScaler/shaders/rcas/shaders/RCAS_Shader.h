#pragma once
#include <string>

static std::string rcasCode = R"(
// Based on this Reshade shader
// https://github.com/RdenBlaauwen/RCAS-for-ReShade
//
// Speed optimizations ported from OptiSharpen & FSR4 shader performance overrides:
//  - Horizontal-pair cooperative 18x18 LDS tile load (162 pairs in one non-divergent pass, both loads in flight)
//  - De-interleaved R/G/B LDS planes (3.88 KB total, zero bank conflicts, <= 16 KB for 16 waves/SIMD occupancy)
//  - Single rcp(localScale) instead of 5 vector divisions + bit-exact flat-patch early skip

#ifdef VK_MODE
cbuffer Params : register(b0, space0)
#else
cbuffer Params : register(b0)
#endif
{
    float Sharpness;
    float Contrast;

    // Motion Vector Stuff
    int DynamicSharpenEnabled;
    int DisplaySizeMV;
    int Debug;
    int MotionWidth;
    int MotionHeight;

    float MotionSharpness;
    float MvScaleX;
    float MvScaleY;
    float Threshold;
    float ScaleLimit;
    int DisplayWidth;
    int DisplayHeight;
};

#ifdef VK_MODE
[[vk::binding(1, 0)]]
#endif
Texture2D<float3> Source : register(t0);

#ifdef VK_MODE
[[vk::binding(2, 0)]]
#endif
Texture2D<float2> Motion : register(t1);

#ifdef VK_MODE
[[vk::binding(3, 0)]]
#endif
RWTexture2D<float3> Dest : register(u0);

// 16x16 thread group + 1-pixel border, de-interleaved R/G/B (3.88 KB LDS, <= 16 KB occupancy budget)
groupshared float s_rcasR[18][18];
groupshared float s_rcasG[18][18];
groupshared float s_rcasB[18][18];

float3 LoadTileColor(int2 s)
{
    return float3(s_rcasR[s.y][s.x], s_rcasG[s.y][s.x], s_rcasB[s.y][s.x]);
}

[numthreads(16, 16, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID, uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID, uint GI : SV_GroupIndex)
{
    int2 maxPixel = int2(DisplayWidth - 1, DisplayHeight - 1);
    int2 groupOrigin = int2(Gid.xy) * 16 - 1;

    // OptiSharpen horizontal-pair cooperative tile load: 18x18 = 324 texels -> 162 pairs in one non-divergent pass
    if (GI < 162)
    {
        uint idx = GI * 2;
        uint ly = idx / 18;
        uint lx = idx - ly * 18;
        int2 p0 = clamp(groupOrigin + int2((int) lx, (int) ly), int2(0, 0), maxPixel);
        int2 p1 = clamp(groupOrigin + int2((int) lx + 1, (int) ly), int2(0, 0), maxPixel);
        float3 c0 = Source.Load(int3(p0, 0)).rgb;
        float3 c1 = Source.Load(int3(p1, 0)).rgb;
        s_rcasR[ly][lx] = c0.r;
        s_rcasG[ly][lx] = c0.g;
        s_rcasB[ly][lx] = c0.b;
        s_rcasR[ly][lx + 1] = c1.r;
        s_rcasG[ly][lx + 1] = c1.g;
        s_rcasB[ly][lx + 1] = c1.b;
    }

    GroupMemoryBarrierWithGroupSync();

    // Guard against oversized dispatch
    if ((int) DTid.x >= DisplayWidth || (int) DTid.y >= DisplayHeight)
        return;

    int2 pixel = int2(DTid.xy);
    int2 s = int2(GTid.xy) + 1;

    float setSharpness = Sharpness;

    if (DynamicSharpenEnabled > 0)
    {
        float2 mv = float2(0.0, 0.0);
        float motion = 0.0;
        float add = 0.0;

        int2 mvCoord;
        if (DisplaySizeMV > 0)
        {
            mvCoord = pixel;
        }
        else
        {
            mvCoord = int2(float2(pixel) * (float2(MotionWidth, MotionHeight) / float2(DisplayWidth, DisplayHeight)));
        }

        // Clamp motion texture reads to valid range
        mvCoord.x = clamp(mvCoord.x, 0, maxPixel.x);
        mvCoord.y = clamp(mvCoord.y, 0, maxPixel.y);

        mv = Motion.Load(int3(mvCoord, 0)).rg;

        motion = max(abs(mv.x * MvScaleX), abs(mv.y * MvScaleY));

        if (motion > Threshold && ScaleLimit > Threshold)
        {
            add = ((motion - Threshold) / (ScaleLimit - Threshold)) * MotionSharpness;
        }

        if ((add > MotionSharpness && MotionSharpness > 0.0) ||
            (add < MotionSharpness && MotionSharpness < 0.0))
        {
            add = MotionSharpness;
        }

        setSharpness += add;
        setSharpness = clamp(setSharpness, 0.0, 1.0);
    }

    float3 e = LoadTileColor(s);

    // Skip sharpening if set value == 0
    if (setSharpness == 0.0)
    {
        if (Debug > 0 && DynamicSharpenEnabled > 0 && Sharpness > 0.0)
            e.g *= 1.0 + (12.0 * Sharpness);

        Dest[pixel] = e;
        return;
    }

    // Shared cross-neighbor taps from LDS tile (zero redundant texture fetches)
    float3 b = LoadTileColor(s + int2(0, -1));
    float3 d = LoadTileColor(s + int2(-1, 0));
    float3 f = LoadTileColor(s + int2(1, 0));
    float3 h = LoadTileColor(s + int2(0, 1));

    // Skip uniform, nonnegative neighborhoods
    float3 rawMin = min(e, min(min(b, d), min(f, h)));
    float3 rawMax = max(e, max(max(b, d), max(f, h)));
    float3 rawDiff = rawMax - rawMin;
    bool isFlatPatch = (Debug == 0 && all(rawMin >= 0.0) && all(rawDiff == 0.0));
    if (isFlatPatch)
    {
        Dest[pixel] = e;
        return;
    }

    // Only normalize HDR neighborhoods down; do not scale dark/LDR pixels up.
    float localScale = max(max(rawMax.r, max(rawMax.g, rawMax.b)), 1.0);
    float invScale = rcp(localScale);

    float3 en = max(e * invScale, 0.0);
    float3 bn = max(b * invScale, 0.0);
    float3 dn = max(d * invScale, 0.0);
    float3 fn = max(f * invScale, 0.0);
    float3 hn = max(h * invScale, 0.0);

    // Min and max of normalized ring
    float3 minRGB = min(min(bn, dn), min(fn, hn));
    float3 maxRGB = max(max(bn, dn), max(fn, hn));

    float2 peakC = float2(1.0, -4.0);

    // More numerically stable RCAS limiters
    float3 hitMin = minRGB / max(4.0 * maxRGB, 1e-5);
    float3 hitMax = (peakC.xxx - maxRGB) / max(4.0 * minRGB + peakC.yyy, -1e-5);

    float3 lobeRGB = max(-hitMin, hitMax);
    float lobe = max(-0.1875, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * setSharpness;

    // Apply contrast adaptation only if Contrast != 0
    if (Contrast != 0.0)
    {
        float3 amp = saturate(min(minRGB, 2.0 - maxRGB) / max(maxRGB, 1e-5));
        amp = rsqrt(max(amp, 1e-5));

        float peak = -3.0 * Contrast + 8.0;
        float contrastFactor = rcp(max(amp.g * peak, 1.0));

        lobe *= lerp(1.0, contrastFactor, saturate(Contrast));
    }

    float rcpL = rcp(4.0 * lobe + 1.0);
    float3 output = (((bn + dn + fn + hn) * lobe + en) * rcpL) * localScale;

    if (Debug > 0 && DynamicSharpenEnabled > 0)
    {
        if (Sharpness < setSharpness)
            output.r *= 1.0 + (12.0 * (setSharpness - Sharpness));
        else
            output.g *= 1.0 + (12.0 * (Sharpness - setSharpness));
    }

    Dest[pixel] = output;
}

)";
