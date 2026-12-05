// The model's skin score as a full-resolution mask (DlssNr_SkinMask.h says why and how). Two kernels, one root
// signature: TokenMain averages the picture over every token (the guide), UpMain builds the mask.
//   t0 scores (Buffer<float>, one per token)   t1 the picture   t2 motion   t3 the previous mask   t4 the token guide
//   u0 the mask   u1 the token guide (written by TokenMain)   b0 constants   s0 linear clamp
cbuffer Params : register(b0)
{
    uint gWidth;
    uint gHeight;
    uint gCols;
    uint gRows;
    float gModelW;
    float gModelH;
    float gRampCentre;
    float gRampWidth;
    float gWhiteInv;
    float gRangeSigma;
    uint gHasHistory;
    float gHistoryWeight;
    float gHistoryClamp;
    uint gHasMotion;
    uint gMotionW;
    uint gMotionH;
    uint gMotionBaseX;
    uint gMotionBaseY;
    float gMvToUvX;
    float gMvToUvY;
    // Compress screen edges: the token grid lies on the packed picture and the mask on the native one. gOptions.x = 0
    // is the plain case (the grid covers the picture), else the PeripheralWarp mapping below (the names are the spatial
    // shader's own, so dlssnr_spatial_warp.hlsli is the same code).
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

Buffer<float>       gScores  : register(t0);
Texture2D<float4>   gPicture : register(t1);
Texture2D<float4>   gMotion  : register(t2);
Texture2D<float>    gHistory : register(t3);
Texture2D<float4>   gGuide   : register(t4);
RWTexture2D<float>  gMask    : register(u0);
RWTexture2D<float4> gGuideOut : register(u1);
SamplerState        gLinear  : register(s0);

#include "dlssnr_spatial_warp.hlsli"

// Native uv <-> the model's picture in pixels. gOptions.y = 1 when the model ran on the packed picture; the Pw mapping
// takes pixels of the native frame (gNativeWorkSize.xy) and gives pixels of the packed one (gNativeWorkSize.zw).
float2 ModelPixelOf(float2 nativeUv)
{
    if (gOptions.y == 0u)
        return nativeUv * float2(gModelW, gModelH);
    return PwPack(nativeUv * gNativeWorkSize.xy);
}

float2 NativeUvOf(float2 modelPixel)
{
    if (gOptions.y == 0u)
        return modelPixel / float2(gModelW, gModelH);
    return PwUnpack(modelPixel) / gNativeWorkSize.xy;
}

// The guide colours only have to tell skin from what is next to it, not be a colour model: the power is applied to
// display-encoded input too (gWhiteInv = 0) on purpose. It lifts the dark end, where players' skin and dark floors sit,
// and the kRangeSigma / ramp constants were tuned and checked on real maps with it. Not a second sRGB encode in intent;
// do not "fix" it without redoing that tuning.
float3 Perceptual(float3 c)
{
    c = max(c, 0.0);
    if (gWhiteInv > 0.0)
        c = c * gWhiteInv;
    return pow(saturate(c), 1.0 / 2.2);
}

float Ramp(float score)
{
    if (!isfinite(score))
        return 0.0;
    return smoothstep(gRampCentre - 0.5 * gRampWidth, gRampCentre + 0.5 * gRampWidth, score);
}

groupshared float3 gsSum[64];

[numthreads(8, 8, 1)]
void TokenMain(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint lane = tid.y * 8 + tid.x;
    // The token's 16 x 16 pixels of the model's picture, sampled on an 8 x 8 lattice, in the frame's own uv
    const float2 lo = float2(gid.xy) * 16.0;
    const float2 hi = min(lo + 16.0, float2(gModelW, gModelH));
    const bool inside = lo.x < gModelW && lo.y < gModelH;
    const float2 uv = NativeUvOf(lo + (hi - lo) * ((float2(tid.xy) + 0.5) / 8.0));
    gsSum[lane] = inside ? Perceptual(gPicture.SampleLevel(gLinear, saturate(uv), 0).rgb) : float3(0, 0, 0);
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint step = 32; step > 0; step >>= 1)
    {
        if (lane < step)
            gsSum[lane] += gsSum[lane + step];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0 && gid.x < gCols && gid.y < gRows)
        gGuideOut[gid.xy] = float4(gsSum[0] / 64.0, inside ? 1.0 : 0.0);
}

[numthreads(8, 8, 1)]
void UpMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gWidth || id.y >= gHeight)
        return;

    const float2 uv = (float2(id.xy) + 0.5) / float2(gWidth, gHeight);
    const float3 here = Perceptual(gPicture.SampleLevel(gLinear, uv, 0).rgb);
    const float2 t = ModelPixelOf(uv) / 16.0 - 0.5;
    const int2 t0 = (int2) floor(t);
    const float2 f = t - float2(t0);

    float sum = 0.0;
    float weights = 0.0;
    [unroll] for (int k = 0; k < 4; ++k)
    {
        const int2 tap = clamp(t0 + int2(k & 1, k >> 1), int2(0, 0), int2(gCols - 1, gRows - 1));
        const float4 guide = gGuide.Load(int3(tap, 0));
        const float bilinear = ((k & 1) != 0 ? f.x : 1.0 - f.x) * ((k >> 1) != 0 ? f.y : 1.0 - f.y);
        const float d = distance(here, guide.rgb);
        const float w = guide.a > 0.0 ? bilinear * max(exp(-0.5 * d * d / (gRangeSigma * gRangeSigma)), 1e-3) : 0.0;
        sum += w * gScores[tap.y * gCols + tap.x];
        weights += w;
    }
    float m = weights > 1e-8 ? Ramp(sum / weights) : 0.0;

    if (gHasHistory != 0 && gHasMotion != 0)
    {
        const int2 mpos = int2(gMotionBaseX, gMotionBaseY) +
                          clamp(int2(floor(uv * float2(gMotionW, gMotionH))), int2(0, 0), int2(gMotionW - 1, gMotionH - 1));
        const float2 mv = gMotion.Load(int3(mpos, 0)).xy;
        const float2 prev = uv + mv * float2(gMvToUvX, gMvToUvY);
        if (all(isfinite(mv)) && all(prev >= 0.0) && all(prev <= 1.0))
        {
            // bilinear read of the old mask by hand (a 32-bit float texture need not filter)
            const float2 p = prev * float2(gWidth, gHeight) - 0.5;
            const int2 p0 = (int2) floor(p);
            const float2 pf = p - float2(p0);
            const int2 hi = int2(gWidth - 1, gHeight - 1);
            const float a = gHistory.Load(int3(clamp(p0, int2(0, 0), hi), 0));
            const float b = gHistory.Load(int3(clamp(p0 + int2(1, 0), int2(0, 0), hi), 0));
            const float c = gHistory.Load(int3(clamp(p0 + int2(0, 1), int2(0, 0), hi), 0));
            const float e = gHistory.Load(int3(clamp(p0 + int2(1, 1), int2(0, 0), hi), 0));
            const float old = lerp(lerp(a, b, pf.x), lerp(c, e, pf.x), pf.y);
            const float kept = clamp(old, m - gHistoryClamp, m + gHistoryClamp);
            m = saturate(m + (kept - m) * gHistoryWeight);
        }
    }
    gMask[id.xy] = m;
}
