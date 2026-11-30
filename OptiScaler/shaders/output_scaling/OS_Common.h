#pragma once

#include "SysUtils.h"

struct alignas(256) Constants
{
    int32_t srcWidth;
    int32_t srcHeight;
    int32_t destWidth;
    int32_t destHeight;
};

// Lanczos with luminance correction
inline static std::string downsampleCodeKaiser2 = R"(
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

static float Sinc(float x)
{
    x *= 3.1415926535f;
    if (abs(x) < 1e-5f)
        return 1.0f;
    return sin(x) / x;
}

// Modified Bessel function I0 approximation (good enough for Kaiser window).
// Based on common Cephes-style polynomial approximations.
static float I0(float x)
{
    float ax = abs(x);
    if (ax < 3.75f)
    {
        float t = x / 3.75f;
        float t2 = t * t;
        return 1.0f
            + t2 * (3.5156229f
            + t2 * (3.0899424f
            + t2 * (1.2067492f
            + t2 * (0.2659732f
            + t2 * (0.0360768f
            + t2 * 0.0045813f)))));
    }
    else
    {
        float t = 3.75f / ax;
        return (exp(ax) / sqrt(ax)) *
            (0.39894228f
            + t * (0.01328592f
            + t * (0.00225319f
            + t * (-0.00157565f
            + t * (0.00916281f
            + t * (-0.02057706f
            + t * (0.02635537f
            + t * (-0.01647633f
            + t * 0.00392377f))))))));
    }
}

static float KaiserWindow(float x, float a, float beta, float invI0Beta)
{
    float ax = abs(x);
    if (ax >= a)
        return 0.0f;

    // t in [0..1]
    float r = ax / a;
    float t = sqrt(saturate(1.0f - r * r));

    // w(x) = I0(beta * t) / I0(beta)
    return I0(beta * t) * invI0Beta;
}

static float Kaiser(float x, float a, float beta, float invI0Beta)
{
    // h(x) = sinc(x) * w(x)
    return Sinc(x) * KaiserWindow(x, a, beta, invI0Beta);
}

// Radius 2 => taps at {-1,0,1,2} (4 taps) like your Lanczos2 version.
static const float A_KAISER = 2.0f;

// Post-TAA friendly default. Expose as a constant/CB if you want.
static const float BETA = 5.0f;

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint ox = id.x;
    uint oy = id.y;
    if (ox >= (uint)_DstWidth || oy >= (uint)_DstHeight)
        return;

    float2 dst = float2((float)ox + 0.5f, (float)oy + 0.5f);
    float2 scale = float2((float)_SrcWidth / (float)_DstWidth,
                          (float)_SrcHeight / (float)_DstHeight);

    float2 srcPos = dst * scale - 0.5f;

    float2 ip = floor(srcPos);
    float2 f = srcPos - ip;

    int2 base = (int2)ip - int2(1, 1);

    // Precompute 1/I0(beta) once per pixel.
    float invI0Beta = 1.0f / I0(BETA);

    float wx[4];
    float wy[4];
    float sumWx = 0.0f;
    float sumWy = 0.0f;

    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        float dx = (float)i - 1.0f - f.x;
        wx[i] = Kaiser(dx, A_KAISER, BETA, invI0Beta);
        sumWx += wx[i];

        float dy = (float)i - 1.0f - f.y;
        wy[i] = Kaiser(dy, A_KAISER, BETA, invI0Beta);
        sumWy += wy[i];
    }

    float invSumWx = (sumWx != 0.0f) ? (1.0f / sumWx) : 0.0f;
    float invSumWy = (sumWy != 0.0f) ? (1.0f / sumWy) : 0.0f;

    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        wx[i] *= invSumWx;
        wy[i] *= invSumWy;
    }

    float2 invSrc = 1.0f / float2((float)_SrcWidth, (float)_SrcHeight);

    float3 acc = 0.0f;

    // Keep your clamp; Kaiser rings less than Lanczos, but clamp is still useful post-TAA.
    float3 mn = 1e30f;
    float3 mx = -1e30f;

    [unroll]
    for (int j = 0; j < 4; ++j)
    {
        int y = ClampInt(base.y + j, 0, _SrcHeight - 1);
        float wyj = wy[j];

        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            int x = ClampInt(base.x + i, 0, _SrcWidth - 1);
            float w = wx[i] * wyj;

            float2 uv = (float2((float)x + 0.5f, (float)y + 0.5f)) * invSrc;
            float3 s = InputTexture.SampleLevel(LinearClampSampler, uv, 0.0f).rgb;

            mn = min(mn, s);
            mx = max(mx, s);

            acc += s * w;
        }
    }

    float3 outRgb = clamp(acc, mn, mx);
    OutputTexture[uint2(ox, oy)] = float4(outRgb, 1.0f);
}
)";

inline static std::string downsampleCodeKaiser3 = R"(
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

static float Sinc(float x)
{
    x *= 3.1415926535f;
    if (abs(x) < 1e-5f)
        return 1.0f;
    return sin(x) / x;
}

// Modified Bessel function I0 approximation.
static float I0(float x)
{
    float ax = abs(x);
    if (ax < 3.75f)
    {
        float t = x / 3.75f;
        float t2 = t * t;
        return 1.0f
            + t2 * (3.5156229f
            + t2 * (3.0899424f
            + t2 * (1.2067492f
            + t2 * (0.2659732f
            + t2 * (0.0360768f
            + t2 * 0.0045813f)))));
    }
    else
    {
        float t = 3.75f / ax;
        return (exp(ax) / sqrt(ax)) *
            (0.39894228f
            + t * (0.01328592f
            + t * (0.00225319f
            + t * (-0.00157565f
            + t * (0.00916281f
            + t * (-0.02057706f
            + t * (0.02635537f
            + t * (-0.01647633f
            + t * 0.00392377f))))))));
    }
}

static float KaiserWindow(float x, float a, float beta, float invI0Beta)
{
    float ax = abs(x);
    if (ax >= a)
        return 0.0f;

    float r = ax / a;
    float t = sqrt(saturate(1.0f - r * r));
    return I0(beta * t) * invI0Beta;
}

static float Kaiser(float x, float a, float beta, float invI0Beta)
{
    return Sinc(x) * KaiserWindow(x, a, beta, invI0Beta);
}

// Radius 3 => taps at {-2,-1,0,1,2,3} (6 taps) around ip
static const float A_KAISER = 3.0f;

// Good starting point for radius-3 Kaiser in post-TAA pipelines.
static const float BETA = 6.0f;

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint ox = id.x;
    uint oy = id.y;
    if (ox >= (uint)_DstWidth || oy >= (uint)_DstHeight)
        return;

    float2 dst = float2((float)ox + 0.5f, (float)oy + 0.5f);
    float2 scale = float2((float)_SrcWidth / (float)_DstWidth,
                          (float)_SrcHeight / (float)_DstHeight);

    float2 srcPos = dst * scale - 0.5f;

    float2 ip = floor(srcPos);
    float2 f = srcPos - ip;

    // For radius 3, use taps centered around ip with offset -2..+3
    int2 base = (int2)ip - int2(2, 2);

    float invI0Beta = 1.0f / I0(BETA);

    float wx[6];
    float wy[6];
    float sumWx = 0.0f;
    float sumWy = 0.0f;

    [unroll]
    for (int i = 0; i < 6; ++i)
    {
        float dx = (float)i - 2.0f - f.x;
        wx[i] = Kaiser(dx, A_KAISER, BETA, invI0Beta);
        sumWx += wx[i];

        float dy = (float)i - 2.0f - f.y;
        wy[i] = Kaiser(dy, A_KAISER, BETA, invI0Beta);
        sumWy += wy[i];
    }

    float invSumWx = (sumWx != 0.0f) ? (1.0f / sumWx) : 0.0f;
    float invSumWy = (sumWy != 0.0f) ? (1.0f / sumWy) : 0.0f;

    [unroll]
    for (int i = 0; i < 6; ++i)
    {
        wx[i] *= invSumWx;
        wy[i] *= invSumWy;
    }

    float2 invSrc = 1.0f / float2((float)_SrcWidth, (float)_SrcHeight);

    float3 acc = 0.0f;

    // Keep clamp; helps with any negative-lobe kernels.
    float3 mn = 1e30f;
    float3 mx = -1e30f;

    [unroll]
    for (int j = 0; j < 6; ++j)
    {
        int y = ClampInt(base.y + j, 0, _SrcHeight - 1);
        float wyj = wy[j];

        [unroll]
        for (int i = 0; i < 6; ++i)
        {
            int x = ClampInt(base.x + i, 0, _SrcWidth - 1);
            float w = wx[i] * wyj;

            float2 uv = (float2((float)x + 0.5f, (float)y + 0.5f)) * invSrc;
            float3 s = InputTexture.SampleLevel(LinearClampSampler, uv, 0.0f).rgb;

            mn = min(mn, s);
            mx = max(mx, s);

            acc += s * w;
        }
    }

    float3 outRgb = clamp(acc, mn, mx);
    OutputTexture[uint2(ox, oy)] = float4(outRgb, 1.0f);
}
)";

inline static std::string downsampleCodeLanczos2 = R"(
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

static float Sinc(float x)
{
    x *= 3.1415926535f;
    if (abs(x) < 1e-5f)
        return 1.0f;
    return sin(x) / x;
}

static float Lanczos(float x, float a)
{
    float ax = abs(x);
    if (ax >= a)
        return 0.0f;
    return Sinc(x) * Sinc(x / a);
}

// Set a=2 for Lanczos2, a=3 for Lanczos3 (but then you need 6x6 or bigger).
static const float A_LANCZOS = 2.0f;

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

    // For radius 2, use taps at {-1,0,1,2} around ip
    int2 base = (int2) ip - int2(1, 1);

    float wx[4];
    float wy[4];
    float sumWx = 0.0f;
    float sumWy = 0.0f;

    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        float dx = (float) i - 1.0f - f.x;
        wx[i] = Lanczos(dx, A_LANCZOS);
        sumWx += wx[i];

        float dy = (float) i - 1.0f - f.y;
        wy[i] = Lanczos(dy, A_LANCZOS);
        sumWy += wy[i];
    }

    float invSumWx = (sumWx != 0.0f) ? (1.0f / sumWx) : 0.0f;
    float invSumWy = (sumWy != 0.0f) ? (1.0f / sumWy) : 0.0f;

    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        wx[i] *= invSumWx;
        wy[i] *= invSumWy;
    }

    float2 invSrc = 1.0f / float2((float) _SrcWidth, (float) _SrcHeight);

    float3 acc = 0.0f;

    // Clamp like you did for bicubic is recommended (Lanczos rings more)
    float3 mn = 1e30;
    float3 mx = -1e30;

    [unroll]
    for (int j = 0; j < 4; ++j)
    {
        int y = ClampInt(base.y + j, 0, _SrcHeight - 1);
        float wyj = wy[j];

        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            int x = ClampInt(base.x + i, 0, _SrcWidth - 1);
            float w = wx[i] * wyj;

            // Sample at exact texel centers via UV
            float2 uv = (float2((float) x + 0.5f, (float) y + 0.5f)) * invSrc;
            float3 s = InputTexture.SampleLevel(LinearClampSampler, uv, 0.0f).rgb;

            mn = min(mn, s);
            mx = max(mx, s);

            acc += s * w;
        }
    }

    float3 outRgb = clamp(acc, mn, mx);
    OutputTexture[uint2(ox, oy)] = float4(outRgb, 1.0f);
}
)";

inline static std::string downsampleCodeLanczos3 = R"(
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

static float Sinc(float x)
{
    x *= 3.1415926535f;
    if (abs(x) < 1e-5f)
    {
        return 1.0f;
    }
    return sin(x) / x;
}

static float Lanczos(float x, float a)
{
    float ax = abs(x);
    if (ax >= a)
    {
        return 0.0f;
    }
    return Sinc(x) * Sinc(x / a);
}

// Lanczos3: a = 3, radius 3 => 6 taps per axis
static const float A_LANCZOS = 3.0f;
static const int   TAP_COUNT = 6;
static const int   RADIUS    = 3;

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint ox = id.x;
    uint oy = id.y;
    if (ox >= (uint)_DstWidth || oy >= (uint)_DstHeight)
    {
        return;
    }

    float2 dst = float2((float)ox + 0.5f, (float)oy + 0.5f);
    float2 scale = float2((float)_SrcWidth / (float)_DstWidth,
                          (float)_SrcHeight / (float)_DstHeight);

    float2 srcPos = dst * scale - 0.5f;

    float2 ip = floor(srcPos);
    float2 f  = srcPos - ip;

    // For radius 3, use taps at {-2,-1,0,1,2,3} around ip
    int2 base = (int2)ip - int2(RADIUS - 1, RADIUS - 1); // ip - 2

    float wx[TAP_COUNT];
    float wy[TAP_COUNT];
    float sumWx = 0.0f;
    float sumWy = 0.0f;

    [unroll]
    for (int i = 0; i < TAP_COUNT; ++i)
    {
        float dx = (float)i - (float)(RADIUS - 1) - f.x; // i - 2 - f.x
        wx[i] = Lanczos(dx, A_LANCZOS);
        sumWx += wx[i];

        float dy = (float)i - (float)(RADIUS - 1) - f.y; // i - 2 - f.y
        wy[i] = Lanczos(dy, A_LANCZOS);
        sumWy += wy[i];
    }

    float invSumWx = (sumWx != 0.0f) ? (1.0f / sumWx) : 0.0f;
    float invSumWy = (sumWy != 0.0f) ? (1.0f / sumWy) : 0.0f;

    [unroll]
    for (int i = 0; i < TAP_COUNT; ++i)
    {
        wx[i] *= invSumWx;
        wy[i] *= invSumWy;
    }

    float2 invSrc = 1.0f / float2((float)_SrcWidth, (float)_SrcHeight);

    float3 acc = 0.0f;

    // Min/max clamp (Lanczos rings more than bicubic)
    float3 mn = 1e30;
    float3 mx = -1e30;

    [unroll]
    for (int j = 0; j < TAP_COUNT; ++j)
    {
        int y = ClampInt(base.y + j, 0, _SrcHeight - 1);
        float wyj = wy[j];

        [unroll]
        for (int i = 0; i < TAP_COUNT; ++i)
        {
            int x = ClampInt(base.x + i, 0, _SrcWidth - 1);
            float w = wx[i] * wyj;

            // Sample at exact texel centers via UV
            float2 uv = (float2((float)x + 0.5f, (float)y + 0.5f)) * invSrc;
            float3 s = InputTexture.SampleLevel(LinearClampSampler, uv, 0.0f).rgb;

            mn = min(mn, s);
            mx = max(mx, s);

            acc += s * w;
        }
    }

    float3 outRgb = clamp(acc, mn, mx);
    OutputTexture[uint2(ox, oy)] = float4(outRgb, 1.0f);
}
)";

// Catmull-rom with luminance correction
inline static std::string downsampleCodeCatmull = R"(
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

// Catmull–Rom = Keys bicubic with A = -0.5
static const float A = -0.45f;

static float CubicKeys(float x)
{
    x = abs(x);
    float x2 = x * x;
    float x3 = x2 * x;

    if (x < 1.0f)
    {
        return (A + 2.0f) * x3 - (A + 3.0f) * x2 + 1.0f;
    }
    else if (x < 2.0f)
    {
        return A * x3 - 5.0f * A * x2 + 8.0f * A * x - 4.0f * A;
    }
    return 0.0f;
}

// Convert 4 cubic taps into 2 bilinear taps on an axis.
static void BicubicAxis(float t, out float w01, out float w23, out float o01, out float o23)
{
    float w0 = CubicKeys(1.0f + t);
    float w1 = CubicKeys(t);
    float w2 = CubicKeys(1.0f - t);
    float w3 = CubicKeys(2.0f - t);

    w01 = w0 + w1;
    w23 = w2 + w3;

    float invW01 = (w01 != 0.0f) ? (1.0f / w01) : 0.0f;
    float invW23 = (w23 != 0.0f) ? (1.0f / w23) : 0.0f;

    o01 = (-1.0f) + (w1 * invW01);
    o23 = ( 1.0f) + (w3 * invW23);
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint ox = id.x;
    uint oy = id.y;
    if (ox >= (uint)_DstWidth || oy >= (uint)_DstHeight)
        return;

    float2 dst = float2((float)ox + 0.5f, (float)oy + 0.5f);
    float2 scale = float2((float)_SrcWidth / (float)_DstWidth,
                          (float)_SrcHeight / (float)_DstHeight);

    float2 srcPos = dst * scale - 0.5f;

    float2 ip = floor(srcPos);
    float2 f  = srcPos - ip;

    float2 base = ip - 1.0f;

    float wx01, wx23, ox01, ox23;
    float wy01, wy23, oy01, oy23;
    BicubicAxis(f.x, wx01, wx23, ox01, ox23);
    BicubicAxis(f.y, wy01, wy23, oy01, oy23);

    float2 invSrc = 1.0f / float2((float)_SrcWidth, (float)_SrcHeight);

    float2 uv00 = (base + float2(ox01, oy01) + 0.5f) * invSrc;
    float2 uv10 = (base + float2(ox23, oy01) + 0.5f) * invSrc;
    float2 uv01 = (base + float2(ox01, oy23) + 0.5f) * invSrc;
    float2 uv11 = (base + float2(ox23, oy23) + 0.5f) * invSrc;

    float3 s00 = InputTexture.SampleLevel(LinearClampSampler, uv00, 0.0f).rgb;
    float3 s10 = InputTexture.SampleLevel(LinearClampSampler, uv10, 0.0f).rgb;
    float3 s01 = InputTexture.SampleLevel(LinearClampSampler, uv01, 0.0f).rgb;
    float3 s11 = InputTexture.SampleLevel(LinearClampSampler, uv11, 0.0f).rgb;

    float3 outRgb =
        (s00 * wx01 + s10 * wx23) * wy01 +
        (s01 * wx01 + s11 * wx23) * wy23;

    // Cheap clamp (recommended for HDR stability)
    float3 mn = min(min(s00, s10), min(s01, s11));
    float3 mx = max(max(s00, s10), max(s01, s11));
    outRgb = clamp(outRgb, mn, mx);

    OutputTexture[uint2(ox, oy)] = float4(outRgb, 1.0f);
}
)";

// Bicubic
inline static std::string downsampleCodeBC = R"(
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

// Keys bicubic parameter:
//  -0.5 = Catmull-Rom (sharper)
//  -0.75 = smoother (more Mitchell-ish feel, less ringing)
// You can tune this constant. No extra cbuffer needed.
static const float A = -0.6f;

// Keys cubic weight for distance x in [0,2)
static float CubicKeys(float x)
{
    x = abs(x);
    float x2 = x * x;
    float x3 = x2 * x;

    if (x < 1.0f)
    {
        return (A + 2.0f) * x3 - (A + 3.0f) * x2 + 1.0f;
    }
    else if (x < 2.0f)
    {
        return A * x3 - 5.0f * A * x2 + 8.0f * A * x - 4.0f * A;
    }
    return 0.0f;
}

// Compute two bilinear sample positions and their combined weights from 4 cubic taps.
// This is the standard “4 taps via 2 bilinear taps per axis” trick.
static void BicubicAxis(float t, out float w01, out float w23, out float o01, out float o23)
{
    // t is fractional part in [0,1)
    float w0 = CubicKeys(1.0f + t);
    float w1 = CubicKeys(t);
    float w2 = CubicKeys(1.0f - t);
    float w3 = CubicKeys(2.0f - t);

    w01 = w0 + w1;
    w23 = w2 + w3;

    // Avoid division by zero; in practice w01/w23 should be >0 for these kernels.
    float invW01 = (w01 != 0.0f) ? (1.0f / w01) : 0.0f;
    float invW23 = (w23 != 0.0f) ? (1.0f / w23) : 0.0f;

    // Offsets relative to the “base” texel index (floor(pos) - 1)
    // These produce the correct mix of the two texels in each bilinear pair.
    o01 = (-1.0f) + (w1 * invW01); // between base+0 and base+1
    o23 = ( 1.0f) + (w3 * invW23); // between base+2 and base+3
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint ox = id.x;
    uint oy = id.y;
    if (ox >= (uint)_DstWidth || oy >= (uint)_DstHeight)
        return;

    // Map destination pixel center to source pixel space (center-aligned)
    float2 dst = float2((float)ox + 0.5f, (float)oy + 0.5f);
    float2 scale = float2((float)_SrcWidth / (float)_DstWidth,
                          (float)_SrcHeight / (float)_DstHeight);

    // Source position in texel space, with texel centers at i+0.5
    float2 srcPos = dst * scale - 0.5f;

    float2 ip = floor(srcPos);
    float2 f  = srcPos - ip;

    // Bicubic uses 4 taps: base = ip - 1
    float2 base = ip - 1.0f;

    float wx01, wx23, ox01, ox23;
    float wy01, wy23, oy01, oy23;
    BicubicAxis(f.x, wx01, wx23, ox01, ox23);
    BicubicAxis(f.y, wy01, wy23, oy01, oy23);

    // Convert texel-space sample positions to UV (normalized)
    float2 invSrc = 1.0f / float2((float)_SrcWidth, (float)_SrcHeight);

    float2 uv00 = (base + float2(ox01, oy01) + 0.5f) * invSrc;
    float2 uv10 = (base + float2(ox23, oy01) + 0.5f) * invSrc;
    float2 uv01 = (base + float2(ox01, oy23) + 0.5f) * invSrc;
    float2 uv11 = (base + float2(ox23, oy23) + 0.5f) * invSrc;

    // 4 bilinear samples (each bilinear internally mixes a 2x2 quad)
    float3 s00 = InputTexture.SampleLevel(LinearClampSampler, uv00, 0.0f).rgb;
    float3 s10 = InputTexture.SampleLevel(LinearClampSampler, uv10, 0.0f).rgb;
    float3 s01 = InputTexture.SampleLevel(LinearClampSampler, uv01, 0.0f).rgb;
    float3 s11 = InputTexture.SampleLevel(LinearClampSampler, uv11, 0.0f).rgb;

    // Combine separably
    float3 outRgb =
        (s00 * wx01 + s10 * wx23) * wy01 +
        (s01 * wx01 + s11 * wx23) * wy23;

    // Cheap clamp (helps prevent HDR undershoot-looking pinholes)
    float3 mn = min(min(s00, s10), min(s01, s11));
    float3 mx = max(max(s00, s10), max(s01, s11));
    outRgb = clamp(outRgb, mn, mx);

    OutputTexture[uint2(ox, oy)] = float4(outRgb, 1.0f);
}
)";

// Magic kernel
inline static std::string downsampleCodeMAGIC = R"(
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

static int ClampInt(int v, int lo, int hi)
{
    return min(max(v, lo), hi);
}

static float MagicKernel(float x)
{
    float ax = abs(x);
    if (ax >= 1.5f)
        return 0.0f;

    if (x <= -0.5f)
    {
        float t = x + 1.5f;
        return 0.5f * t * t;
    }
    else if (x < 0.5f)
    {
        return 0.75f - x * x;
    }
    else
    {
        float t = x - 1.5f;
        return 0.5f * t * t;
    }
}

static const float R = 1.5f;

#define TILE_SIZE 32
#define MAX_TAPS  12

// De-interleaved R/G/B — no wasted .w, no bank conflicts on consecutive lx reads
groupshared float lds_R[TILE_SIZE][TILE_SIZE];
groupshared float lds_G[TILE_SIZE][TILE_SIZE];
groupshared float lds_B[TILE_SIZE][TILE_SIZE];

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID,
            uint3 groupID : SV_GroupID,
            uint3 tid : SV_GroupThreadID)
{
    // k < 1 for downsample: k = DstDim / SrcDim = 1 / _Scale
    float2 k = float2(
        (float) _DstWidth / (float) _SrcWidth,
        (float) _DstHeight / (float) _SrcHeight);

    // ----------------------------
    // 1) Compute the source tile footprint for the *whole* 8x8 output block.
    // Output pixels covered by this group: [base .. base+7] in each axis.
    // We need the min lower bound from (base) and the max upper bound from (base+7).
    // Condition: |k*(x+0.5) - (o+0.5)| < R
    // Lower: x > ((o+0.5)-R)/k - 0.5
    // Upper: x < ((o+0.5)+R)/k - 0.5
    // ----------------------------
    int2 outBase = int2(groupID.xy * 8);

    float2 oMin = float2(outBase) + 0.5f;
    float2 oMax = float2(outBase + int2(7, 7)) + 0.5f;

    float2 gLowerF = (oMin - R) / k - 0.5f;
    float2 gUpperF = (oMax + R) / k - 0.5f;

    int2 g0 = (int2) ceil(gLowerF);
    int2 g1 = (int2) floor(gUpperF);

    // Desired tile extents in source space
    int tileW = g1.x - g0.x + 1;
    int tileH = g1.y - g0.y + 1;

    // Clamp tile size to LDS capacity (should be <= 32 for k>=1/3; if not, we truncate)
    tileW = ClampInt(tileW, 1, TILE_SIZE);
    tileH = ClampInt(tileH, 1, TILE_SIZE);

    // Choose tile start so that it stays in-bounds and still covers as much of [g0..g1] as possible.
    // If g0 is negative, start at 0. If g1 exceeds src-1, shift start left/up.
    int2 tileStart;
    tileStart.x = g0.x;
    tileStart.y = g0.y;

    // Ensure tileStart so that [tileStart .. tileStart+tileW-1] within [0..Src-1]
    tileStart.x = ClampInt(tileStart.x, 0, max(_SrcWidth - tileW, 0));
    tileStart.y = ClampInt(tileStart.y, 0, max(_SrcHeight - tileH, 0));

    // ----------------------------
    // 2) Cooperative LDS load — de-interleaved into separate R/G/B planes
    // ----------------------------
    uint lane = tid.y * 8u + tid.x;
    uint total = (uint) (tileW * tileH);

    for (uint idx = lane; idx < total; idx += 64u)
    {
        int lx = (int) (idx % (uint) tileW);
        int ly = (int) (idx / (uint) tileW);

        int2 srcPos;
        srcPos.x = ClampInt(tileStart.x + lx, 0, _SrcWidth - 1);
        srcPos.y = ClampInt(tileStart.y + ly, 0, _SrcHeight - 1);

        float3 rgb = InputTexture.Load(int3(srcPos, 0)).rgb;
        lds_R[ly][lx] = rgb.r;
        lds_G[ly][lx] = rgb.g;
        lds_B[ly][lx] = rgb.b;
    }

    GroupMemoryBarrierWithGroupSync();

    // ----------------------------
    // 3) Per-thread pixel work
    // ----------------------------
    if (id.x >= (uint) _DstWidth || id.y >= (uint) _DstHeight)
        return;

    float2 o = float2(id.xy) + 0.5f;

    // Compute per-pixel bounds
    float2 lowerF = (o - R) / k - 0.5f;
    float2 upperF = (o + R) / k - 0.5f;

    int2 x0y0 = (int2) ceil(lowerF);
    int2 x1y1 = (int2) floor(upperF);

    // Clamp to source bounds
    x0y0.x = ClampInt(x0y0.x, 0, _SrcWidth - 1);
    x1y1.x = ClampInt(x1y1.x, 0, _SrcWidth - 1);
    x0y0.y = ClampInt(x0y0.y, 0, _SrcHeight - 1);
    x1y1.y = ClampInt(x1y1.y, 0, _SrcHeight - 1);

    int nx = ClampInt(x1y1.x - x0y0.x + 1, 1, MAX_TAPS);
    int ny = ClampInt(x1y1.y - x0y0.y + 1, 1, MAX_TAPS);

    // Pre-bias: kernel argument for tap i is k*(x0+i+0.5) - o
    // = k*(x0+0.5) - o  +  k*i
    // Store base and step separately to replace MADs in the inner loop.
    float uBase = k.x * ((float) x0y0.x + 0.5f) - o.x;
    float vBase = k.y * ((float) x0y0.y + 0.5f) - o.y;

    float wx[MAX_TAPS];
    float wy[MAX_TAPS];
    float sumWx = 0.0f;
    float sumWy = 0.0f;

    [unroll]
    for (int i = 0; i < MAX_TAPS; ++i)
    {
        [flatten]
        if (i < nx)
        {
            float w = MagicKernel(uBase + k.x * (float) i);
            wx[i] = w;
            sumWx += w;
        }
        else
            wx[i] = 0.0f;

        [flatten]
        if (i < ny)
        {
            float w = MagicKernel(vBase + k.y * (float) i);
            wy[i] = w;
            sumWy += w;
        }
        else
            wy[i] = 0.0f;
    }

    float invSumWx = (sumWx > 0.0f) ? (1.0f / sumWx) : 0.0f;
    float invSumWy = (sumWy > 0.0f) ? (1.0f / sumWy) : 0.0f;

    int baseLX = ClampInt(x0y0.x - tileStart.x, 0, tileW - nx);
    int baseLY = ClampInt(x0y0.y - tileStart.y, 0, tileH - ny);

    float3 acc = 0.0f;

    [loop]
    for (int j = 0; j < ny; ++j)
    {
        float wyj = wy[j] * invSumWy;
        int ly = baseLY + j;

        [unroll]
        for (int i = 0; i < MAX_TAPS; ++i)
        {
            [flatten]
            if (i < nx)
            {
                int lx = baseLX + i;
                float3 rgb = float3(lds_R[ly][lx], lds_G[ly][lx], lds_B[ly][lx]);
                acc += rgb * ((wx[i] * invSumWx) * wyj);
            }
        }
    }

    OutputTexture[id.xy] = float4(acc, 1.0f);
}
)";

inline static std::string downsampleCodeMitchell = R"(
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
)";

inline static std::string downsampleCodeEwaRobidoux = R"(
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
)";

inline static std::string downsampleCodeQuadraticJinc = R"(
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

static const float PI = 3.14159265358979323846f;

// Rational approximation of J1(x)/x for |x| < 8 (ImageMagick/Cephes).
static float J1OverX(float x)
{
    float x2 = x * x;

    float p = 0.270112271089232341485679099e4f;
    p = p * x2 - 0.4695753530642995859767162166e7f;
    p = p * x2 + 0.3413234182301700539091292655e10f;
    p = p * x2 - 0.1322983480332126453125473247e13f;
    p = p * x2 + 0.2908795263834775409737601689e15f;
    p = p * x2 - 0.3588817569910106050743641413e17f;
    p = p * x2 + 0.2316433580634002297931815435e19f;
    p = p * x2 - 0.6672106568924916298020941484e20f;
    p = p * x2 + 0.581199354001606143928050809e21f;

    float q = 1.0f;
    q = q * x2 + 0.1606931573481487801970916749e4f;
    q = q * x2 + 0.1501793594998585505921097578e7f;
    q = q * x2 + 0.1013863514358673989967045588e10f;
    q = q * x2 + 0.5243710262167649715406728642e12f;
    q = q * x2 + 0.2081661221307607351240184229e15f;
    q = q * x2 + 0.6092061398917521746105196863e17f;
    q = q * x2 + 0.1185770712190320999837113348e20f;
    q = q * x2 + 0.11623987080032122878585294e22f;

    return p / q;
}

static float P1Rational(float x)
{
    float t2 = 64.0f / (x * x);
    float p = 0.12571716929145341558495e1f;
    p = p * t2 + 0.2111529182853962382105718e3f;
    p = p * t2 + 0.49854832060594338434500455e4f;
    p = p * t2 + 0.313539631109159574238669888e5f;
    p = p * t2 + 0.62758845247161281269005675e5f;
    p = p * t2 + 0.352246649133679798341724373e5f;
    return p;
}

static float Q1Denominator(float x)
{
    float t2 = 64.0f / (x * x);
    float q = 1.0f;
    q = q * t2 + 0.2030775189134759322293574e3f;
    q = q * t2 + 0.4930396490181088979386097e4f;
    q = q * t2 + 0.312404063819041039923015703e5f;
    q = q * t2 + 0.626943469593560511888833731e5f;
    q = q * t2 + 0.352246649133679798068390431e5f;
    return q;
}

static float Q1Numerator(float x)
{
    float t2 = 64.0f / (x * x);
    float p = 0.3532840052740123642735e-1f;
    p = p * t2 + 0.45681716295512267064405e1f;
    p = p * t2 + 0.831898957673850827325226e2f;
    p = p * t2 + 0.4259873011654442389886993e3f;
    p = p * t2 + 0.7210391804904475039280863e3f;
    p = p * t2 + 0.3511751914303552822533318e3f;
    return p;
}

static float Q1QDenominator(float x)
{
    float t2 = 64.0f / (x * x);
    float q = 1.0f;
    q = q * t2 + 0.1038187585462133728776636e3f;
    q = q * t2 + 0.18111867005523513506724158e4f;
    q = q * t2 + 0.91522317015169922705904727e4f;
    q = q * t2 + 0.154141773392650970499848051e5f;
    q = q * t2 + 0.74917374171809127714519505e4f;
    return q;
}

// J1(x) for x >= 8, using ImageMagick's asymptotic correction.
static float J1Large(float x)
{
    float invX = 1.0f / x;
    // P1 and Q1 are combined as in ImageMagick:
    //   (P1*(sin-cos) - 8/x*Q1*(-(sin+cos))) / sqrt(2)
    float p = P1Rational(x);
    float q = Q1Numerator(x) / Q1QDenominator(x);
    float invSqrt2 = 0.70710678118654752440f;
    float combined = (p * (sin(x) - cos(x)) + (8.0f * invX) * q * (sin(x) + cos(x))) * invSqrt2;
    return sqrt(2.0f / PI * invX) * combined;
}

static float BesselOrderOne(float x)
{
    if (x < 8.0f)
        return x * J1OverX(x);
    return J1Large(x);
}

static float Jinc(float r)
{
    if (r < 1e-5f)
        return PI * 0.5f;
    float x = PI * r;
    return BesselOrderOne(x) / x;
}

static float QuadraticWindow(float x)
{
    if (x < 0.5f)
        return 0.75f - x * x;
    if (x < 1.5f)
    {
        float t = x - 1.5f;
        return 0.5f * t * t;
    }
    return 0.0f;
}

// QuadraticJinc: 3-lobe Jinc with a quadratic B-spline window. ImageMagick's
// raw Jinc filter has support 3 and the quadratic window uses scale 1.5/3.
static const float JINC_SUPPORT = 3.0f;
static const float WINDOW_SCALE = 0.5f;

static float QuadraticJinc(float r)
{
    if (r >= JINC_SUPPORT)
        return 0.0f;
    return Jinc(r) * QuadraticWindow(r * WINDOW_SCALE);
}

// Covers the full footprint for the supported downscale range.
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

    float2 radius = JINC_SUPPORT * scale;

    int2 lo = (int2) ceil(src - radius);
    int2 hi = (int2) floor(src + radius);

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
            float w = QuadraticJinc(sqrt(dx * dx + dy * dy));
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
)";

inline static std::string downsampleCodeSgsr1 = R"(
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
)";

inline static std::string upsampleCode = R"(
//
// Copyright (c) Microsoft. All rights reserved.
// This code is licensed under the MIT License (MIT).
// THIS CODE IS PROVIDED *AS IS* WITHOUT WARRANTY OF
// ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING ANY
// IMPLIED WARRANTIES OF FITNESS FOR A PARTICULAR
// PURPOSE, MERCHANTABILITY, OR NON-INFRINGEMENT.
//
// Developed by Minigraph
//
// Author(s):  James Stanard
//

#ifdef VK_MODE
[[vk::binding(1, 0)]]
#endif
Texture2D<float3> Source : register(t0);

#ifdef VK_MODE
[[vk::binding(2, 0)]]
#endif
RWTexture2D<float3> Dest : register(u0);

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

#define TILE_DIM_X 16
#define TILE_DIM_Y 16

#define GROUP_COUNT (TILE_DIM_X * TILE_DIM_Y)

#define SAMPLES_X (TILE_DIM_X + 3)
#define SAMPLES_Y (TILE_DIM_Y + 3)

#define TOTAL_SAMPLES (SAMPLES_X * SAMPLES_Y)

// De-interleaved to avoid LDS bank conflicts
groupshared float g_R[TOTAL_SAMPLES];
groupshared float g_G[TOTAL_SAMPLES];
groupshared float g_B[TOTAL_SAMPLES];

float W1(float x, float A)
{
    return x * x * ((A + 2) * x - (A + 3)) + 1.0;
}

float W2(float x, float A)
{
    return A * (x * (x * (x - 5) + 8) - 4);
}

float4 ComputeWeights(float d1, float A)
{
    return float4(W2(1.0 + d1, A), W1(d1, A), W1(1.0 - d1, A), W2(2.0 - d1, A));
}

float4 GetBicubicFilterWeights(float offset, float A)
{
	//return ComputeWeights(offset, A);

	// Precompute weights for 16 discrete offsets
    static const float4 FilterWeights[16] =
    {
        ComputeWeights(0.5 / 16.0, -0.5),
		ComputeWeights(1.5 / 16.0, -0.5),
		ComputeWeights(2.5 / 16.0, -0.5),
		ComputeWeights(3.5 / 16.0, -0.5),
		ComputeWeights(4.5 / 16.0, -0.5),
		ComputeWeights(5.5 / 16.0, -0.5),
		ComputeWeights(6.5 / 16.0, -0.5),
		ComputeWeights(7.5 / 16.0, -0.5),
		ComputeWeights(8.5 / 16.0, -0.5),
		ComputeWeights(9.5 / 16.0, -0.5),
		ComputeWeights(10.5 / 16.0, -0.5),
		ComputeWeights(11.5 / 16.0, -0.5),
		ComputeWeights(12.5 / 16.0, -0.5),
		ComputeWeights(13.5 / 16.0, -0.5),
		ComputeWeights(14.5 / 16.0, -0.5),
		ComputeWeights(15.5 / 16.0, -0.5)
    };

    return FilterWeights[(uint) (offset * 16.0)];
}

// Store pixel to LDS (local data store)
void StoreLDS(uint LdsIdx, float3 rgb)
{
    g_R[LdsIdx] = rgb.r;
    g_G[LdsIdx] = rgb.g;
    g_B[LdsIdx] = rgb.b;
}

// Load four pixel samples from LDS.  Stride determines horizontal or vertical groups.
float3x4 LoadSamples(uint idx, uint Stride)
{
    uint i0 = idx, i1 = idx + Stride, i2 = idx + 2 * Stride, i3 = idx + 3 * Stride;
    return float3x4(
		g_R[i0], g_R[i1], g_R[i2], g_R[i3],
		g_G[i0], g_G[i1], g_G[i2], g_G[i3],
		g_B[i0], g_B[i1], g_B[i2], g_B[i3]);
}

[numthreads(TILE_DIM_X, TILE_DIM_Y, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID, uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID, uint GI : SV_GroupIndex)
{
    float scaleX = (float) _SrcWidth / (float) _DstWidth;
    float scaleY = (float) _SrcHeight / (float) _DstHeight;
    const float2 kRcpScale = float2(scaleX, scaleY);
    const float kA = 0.3f;
	
	// Number of samples needed from the source buffer to generate the output tile dimensions.
    const uint2 SampleSpace = ceil(float2(TILE_DIM_X, TILE_DIM_Y) * kRcpScale + 3.0);
	
	// Pre-Load source pixels
    int2 UpperLeft = floor((Gid.xy * uint2(TILE_DIM_X, TILE_DIM_Y) + 0.5) * kRcpScale - 1.5);

    for (uint i = GI; i < TOTAL_SAMPLES; i += GROUP_COUNT)
        StoreLDS(i, Source[UpperLeft + int2(i % SAMPLES_X, i / SAMPLES_Y)]);

    GroupMemoryBarrierWithGroupSync();

	// The coordinate of the top-left sample from the 4x4 kernel (offset by -0.5
	// so that whole numbers land on a pixel center.)  This is in source texture space.
    float2 TopLeftSample = (DTid.xy + 0.5) * kRcpScale - 1.5;

	// Position of samples relative to pixels used to evaluate the Sinc function.
    float2 Phase = frac(TopLeftSample);

	// LDS tile coordinate for the top-left sample (for this thread)
    uint2 TileST = int2(floor(TopLeftSample)) - UpperLeft;

	// Convolution weights, one per sample (in each dimension)
    float4 xWeights = GetBicubicFilterWeights(Phase.x, kA);
    float4 yWeights = GetBicubicFilterWeights(Phase.y, kA);

	// Horizontally convolve the first N rows
    uint ReadIdx = TileST.x + GTid.y * SAMPLES_X;

    uint WriteIdx = GTid.x + GTid.y * SAMPLES_X;
    StoreLDS(WriteIdx, mul(LoadSamples(ReadIdx, 1), xWeights));

	// If the source tile plus border is larger than the destination tile, we
	// have to convolve a few more rows.
    if (GI + GROUP_COUNT < SampleSpace.y * TILE_DIM_X)
    {
        ReadIdx += TILE_DIM_Y * SAMPLES_X;
        WriteIdx += TILE_DIM_Y * SAMPLES_X;
        StoreLDS(WriteIdx, mul(LoadSamples(ReadIdx, 1), xWeights));
    }

    GroupMemoryBarrierWithGroupSync();

	// Convolve vertically N columns
    ReadIdx = GTid.x + TileST.y * SAMPLES_X;
    float3 Result = mul(LoadSamples(ReadIdx, SAMPLES_X), yWeights);

	// Transform to display settings
	// Result = RemoveDisplayProfile(Result, LDR_COLOR_FORMAT);
	// Dest[DTid.xy] = ApplyDisplayProfile(Result, DISPLAY_PLANE_FORMAT);
    Dest[DTid.xy] = Result;
}
)";
