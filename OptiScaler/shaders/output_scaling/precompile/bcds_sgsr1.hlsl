#ifdef VK_MODE
cbuffer Params : register(b0, space0)
#else
cbuffer Params : register(b0)
#endif
{
    int _SrcWidth;
    int _SrcHeight;
    int _DstWidth;
    int _DstHeight;
    float2 _Scale;
    float2 _InvScale;
    float2 _SrcOffset;
};

#ifdef VK_MODE
[[vk::binding(1, 0)]]
#endif
Texture2D<float4> InputTexture : register(t0);

#ifdef VK_MODE
[[vk::binding(2, 0)]]
#endif
RWTexture2D<float4> OutputTexture : register(u0);

#ifdef VK_MODE
[[vk::binding(3, 0)]]
#endif
SamplerState LinearClampSampler : register(s0);

static int ClampInt(int v, int lo, int hi)
{
    return min(max(v, lo), hi);
}

// Qualcomm SGSR1's fastLanczos2/weightY kernel, reused as the radial weight of
// an EWA downscale. The original single-pass shader reconstructs one pixel
// inside a source texel; on its own it has no downscale footprint and would
// alias. Here the same kernel is evaluated in destination-pixel units, so the
// footprint grows with src/dst and every output pixel averages the covered
// source texels.
// fastLanczos2(x) = (x - 1) * (x - 4)^3, clipped at x >= 4.
static float FastLanczos2(float x)
{
    if (x >= 4.0f)
        return 0.0f;

    float wA = x - 4.0f;
    float wB = x * wA - wA;
    wA *= wA;
    return wB * wA;
}

// Support of the clipped kernel in destination pixels: 0.5 * r^2 < 4.
static const float SGSR1_SUPPORT = 2.8284271247461903f;

static float4 GatherGreen(float2 uv)
{
    return InputTexture.GatherGreen(LinearClampSampler, uv);
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint ox = id.x;
    uint oy = id.y;
    if (ox >= (uint) _DstWidth || oy >= (uint) _DstHeight)
        return;

    float2 srcSize = float2((float) _SrcWidth, (float) _SrcHeight);
    float2 scale = srcSize / float2((float) _DstWidth, (float) _DstHeight);
    float2 invSrc = 1.0f / srcSize;

    float2 dst = float2((float) ox + 0.5f, (float) oy + 0.5f);
    float2 src = dst * scale - 0.5f;

    // SGSR1's local contrast estimate: the same 12 green Gather taps around
    // the enclosing source texel, centred on their horizontal four-tap mean.
    // `std` is upstream's 10.14185/sum(|c|) squared, guarded against flat
    // regions so quantization noise cannot be amplified.
    float2 ip = floor(src);
    float2 pl = src - ip;
    float2 coord = ip * invSrc;

    float4 left = GatherGreen(coord);
    coord.x += invSrc.x;
    float4 right = GatherGreen(coord + float2(invSrc.x, 0.0f));
    float4 upDown;
    upDown.xy = GatherGreen(coord + float2(0.0f, -invSrc.y)).wz;
    upDown.zw = GatherGreen(coord + float2(0.0f, invSrc.y)).yx;

    float mean = (left.y + left.z + right.x + right.w) * 0.25f;
    left -= mean;
    right -= mean;
    upDown -= mean;

    float sumAbs = (abs(left.x) + abs(left.y) + abs(left.z) + abs(left.w)) +
                   (abs(right.x) + abs(right.y) + abs(right.z) + abs(right.w)) +
                   (abs(upDown.x) + abs(upDown.y) + abs(upDown.z) + abs(upDown.w));
    float std = 0.0f;
    if (sumAbs > 1e-4f)
    {
        float invStd = 10.14185f / sumAbs;
        std = invStd * invStd;
    }

    float2 radius = SGSR1_SUPPORT * scale;
    int2 lo = (int2) ceil(src - radius);
    int2 hi = (int2) floor(src + radius);

    // Keep the window centred if the footprint exceeds the watchdog limit.
#define EWA_MAX_RADIUS 10
#define EWA_MAX_TAPS (EWA_MAX_RADIUS * 2 + 1)
    if (hi.x - lo.x + 1 > EWA_MAX_TAPS)
    {
        lo.x = (int) floor(src.x) - EWA_MAX_RADIUS;
        hi.x = lo.x + EWA_MAX_TAPS - 1;
    }
    if (hi.y - lo.y + 1 > EWA_MAX_TAPS)
    {
        lo.y = (int) floor(src.y) - EWA_MAX_RADIUS;
        hi.y = lo.y + EWA_MAX_TAPS - 1;
    }

    int2 b = int2(ClampInt(lo.x, 0, _SrcWidth - 1), ClampInt(lo.y, 0, _SrcHeight - 1));
    int2 e = int2(ClampInt(hi.x, 0, _SrcWidth - 1), ClampInt(hi.y, 0, _SrcHeight - 1));

    float3 acc = 0.0f;
    float weightSum = 0.0f;
    float3 mn = 1e30f;
    float3 mx = -1e30f;

    [loop]
    for (int y = b.y; y <= e.y; ++y)
    {
        float dy = ((float) y - src.y) / scale.y;

        [loop]
        for (int x = b.x; x <= e.x; ++x)
        {
            float dx = ((float) x - src.x) / scale.x;
            float k = 0.5f * (dx * dx + dy * dy);

            float4 sample = InputTexture.Load(int3(x, y, 0));
            k += saturate(abs(sample.g - mean) * std);

            float w = FastLanczos2(k);
            if (w == 0.0f)
                continue;

            acc += sample.rgb * w;
            weightSum += w;
            mn = min(mn, sample.rgb);
            mx = max(mx, sample.rgb);
        }
    }

    float3 outRgb;
    if (abs(weightSum) > 1e-6f)
    {
        outRgb = clamp(acc / weightSum, mn, mx);
    }
    else
    {
        outRgb = InputTexture.SampleLevel(LinearClampSampler, (src + 0.5f) * invSrc, 0.0f).rgb;
    }

    OutputTexture[uint2(ox, oy)] = float4(outRgb, 1.0f);
}
