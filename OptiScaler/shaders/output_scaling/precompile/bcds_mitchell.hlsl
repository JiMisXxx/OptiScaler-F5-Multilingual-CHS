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

// Keys cubic coefficients for Mitchell-Netravali: B = C = 1/3.
static const float P0 = (6.0f - 2.0f / 3.0f) / 6.0f;
static const float P2 = (-18.0f + 12.0f / 3.0f + 6.0f / 3.0f) / 6.0f;
static const float P3 = (12.0f - 9.0f / 3.0f - 6.0f / 3.0f) / 6.0f;
static const float Q0 = (8.0f / 3.0f + 24.0f / 3.0f) / 6.0f;
static const float Q1 = (-12.0f / 3.0f - 48.0f / 3.0f) / 6.0f;
static const float Q2 = (6.0f / 3.0f + 30.0f / 3.0f) / 6.0f;
static const float Q3 = (-1.0f / 3.0f - 6.0f / 3.0f) / 6.0f;

static float CubicKeys(float x)
{
    x = abs(x);
    if (x < 1.0f)
        return P0 + x * (x * (P2 + x * P3));
    if (x < 2.0f)
        return Q0 + x * (Q1 + x * (Q2 + x * Q3));
    return 0.0f;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint ox = id.x;
    uint oy = id.y;
    if (ox >= (uint) _DstWidth || oy >= (uint) _DstHeight)
        return;

    float2 dst = float2((float) ox + 0.5f, (float) oy + 0.5f);
    float2 scale = float2((float) _SrcWidth / (float) _DstWidth,
                          (float) _SrcHeight / (float) _DstHeight);

    float2 srcPos = dst * scale - 0.5f;
    float2 ip = floor(srcPos);
    float2 f = srcPos - ip;
    int2 base = (int2) ip - int2(1, 1);

    // Explicit 4x4 taps: bilinear folding breaks down for Mitchell because
    // one weight of each pair is negative and the folded position leaves
    // the [0, 1] interval.
    float wx[4];
    float wy[4];
    float sumWx = 0.0f;
    float sumWy = 0.0f;

    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        wx[i] = CubicKeys(f.x + 1.0f - (float) i);
        wy[i] = CubicKeys(f.y + 1.0f - (float) i);
        sumWx += wx[i];
        sumWy += wy[i];
    }

    float invSumWx = (abs(sumWx) > 1e-6f) ? (1.0f / sumWx) : 0.0f;
    float invSumWy = (abs(sumWy) > 1e-6f) ? (1.0f / sumWy) : 0.0f;

    float3 acc = 0.0f;
    float3 mn = 1e30f;
    float3 mx = -1e30f;

    [unroll]
    for (int y = 0; y < 4; ++y)
    {
        float wyi = wy[y] * invSumWy;
        int sy = ClampInt(base.y + y, 0, _SrcHeight - 1);

        [unroll]
        for (int x = 0; x < 4; ++x)
        {
            float w = wx[x] * invSumWx * wyi;
            int sx = ClampInt(base.x + x, 0, _SrcWidth - 1);
            float3 s = InputTexture.Load(int3(sx, sy, 0)).rgb;

            acc += s * w;
            mn = min(mn, s);
            mx = max(mx, s);
        }
    }

    float3 outRgb = clamp(acc, mn, mx);
    OutputTexture[uint2(ox, oy)] = float4(outRgb, 1.0f);
}
