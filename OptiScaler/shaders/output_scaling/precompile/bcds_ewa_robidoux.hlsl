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

// ImageMagick Robidoux: Keys cubic tuned for EWA.
// B = (228 - 108*sqrt(2))/199, C = (1 - B)/2. Support is 2; its first
// crossing is at 1.1685777620836932.
static const float ROBIDOUX_B = 0.37821575509399867f;
static const float ROBIDOUX_C = 0.31089212245300067f;
static const float ROBIDOUX_SUPPORT = 2.0f;

static const float P0 = (6.0f - 2.0f * ROBIDOUX_B) / 6.0f;
static const float P2 = (-18.0f + 12.0f * ROBIDOUX_B + 6.0f * ROBIDOUX_C) / 6.0f;
static const float P3 = (12.0f - 9.0f * ROBIDOUX_B - 6.0f * ROBIDOUX_C) / 6.0f;
static const float Q0 = (8.0f * ROBIDOUX_B + 24.0f * ROBIDOUX_C) / 6.0f;
static const float Q1 = (-12.0f * ROBIDOUX_B - 48.0f * ROBIDOUX_C) / 6.0f;
static const float Q2 = (6.0f * ROBIDOUX_B + 30.0f * ROBIDOUX_C) / 6.0f;
static const float Q3 = (-ROBIDOUX_B - 6.0f * ROBIDOUX_C) / 6.0f;

static float Robidoux(float x)
{
    x = abs(x);
    if (x >= ROBIDOUX_SUPPORT)
        return 0.0f;
    if (x < 1.0f)
        return P0 + x * (x * (P2 + x * P3));
    return Q0 + x * (Q1 + x * (Q2 + x * Q3));
}

// Covers the full footprint for the supported downscale range (src/dst <= 3).
#define EWA_MAX_RADIUS 10
#define EWA_MAX_TAPS (EWA_MAX_RADIUS * 2 + 1)

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint ox = id.x;
    uint oy = id.y;
    if (ox >= (uint) _DstWidth || oy >= (uint) _DstHeight)
        return;

    float2 scale = float2((float) _SrcWidth / (float) _DstWidth,
                          (float) _SrcHeight / (float) _DstHeight);
    float2 invSrc = 1.0f / float2((float) _SrcWidth, (float) _SrcHeight);
    float2 dst = float2((float) ox + 0.5f, (float) oy + 0.5f);
    float2 src = dst * scale - 0.5f;

    // Source-space footprint; the kernel is evaluated with the distance
    // mapped back to destination pixels (EWA).
    float2 radius = ROBIDOUX_SUPPORT * scale;

    int2 lo = (int2) ceil(src - radius);
    int2 hi = (int2) floor(src + radius);

    // If the footprint is larger than the watchdog window, keep it centred
    // on the sample instead of truncating only its lower side.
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
            float w = Robidoux(sqrt(dx * dx + dy * dy));
            if (w == 0.0f)
                continue;

            float3 s = InputTexture.Load(int3(x, y, 0)).rgb;
            acc += s * w;
            weightSum += w;
            mn = min(mn, s);
            mx = max(mx, s);
        }
    }

    float3 outRgb;
    if (weightSum > 1e-6f)
    {
        outRgb = clamp(acc / weightSum, mn, mx);
    }
    else
    {
        outRgb = InputTexture.SampleLevel(LinearClampSampler, (src + 0.5f) * invSrc, 0.0f).rgb;
    }

    OutputTexture[uint2(ox, oy)] = float4(outRgb, 1.0f);
}
