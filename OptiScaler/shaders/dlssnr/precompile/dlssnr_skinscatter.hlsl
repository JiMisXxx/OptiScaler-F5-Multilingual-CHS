// Skin softening (DlssNr_SkinScatter.h says why and how): one pass over the finished Neural Rendering picture, driven by
// the model's skin mask. Same root signature as the skin mask pass.
//   t0 the picture (any format)  t1 the skin mask (R32_FLOAT)  u0 the softened picture (same format as t0)
// Every pixel is written: a pixel with no mask (or strength 0) is copied as it is.
cbuffer Params : register(b0)
{
    uint  gWidth;
    uint  gHeight;
    float gTexelW;
    float gTexelH;
    float gRadius;
    float gStrength;
    float gDetail;
    float gRed;
    float gWhiteInv;
    float gMaskFloor;
    uint  gMaskW;
    uint  gMaskH;
};

Texture2D<float4>   gPicture : register(t0);
Texture2D<float>    gMask    : register(t1);
RWTexture2D<float4> gOut     : register(u0);
SamplerState        gLinear  : register(s0);

static const int   kTaps        = 10;
static const float kGoldenAngle = 2.39996323;

// The picture as it would be displayed: linear HDR is square-root encoded with the white point, anything else is used
// as it is. The blur and the edge stop both work in this space.
float3 Encode(float3 v)
{
    v = max(v, 0.0);
    return gWhiteInv > 0.0 ? sqrt(v * gWhiteInv) : v;
}

float3 Decode(float3 p)
{
    p = max(p, 0.0);
    return gWhiteInv > 0.0 ? (p * p) / gWhiteInv : p;
}

float Lightness(float3 c)
{
    return dot(c, float3(0.299, 0.587, 0.114));
}

float2 ToUv(float2 pixelCentre)
{
    // Pixel centres of the active rectangle only: a tap never reads outside the picture
    const float2 clamped = clamp(pixelCentre, 0.5, float2(gWidth, gHeight) - 0.5);
    return clamped * float2(gTexelW, gTexelH);
}

float3 Fetch(float2 pixelCentre)
{
    return Encode(gPicture.SampleLevel(gLinear, ToUv(pixelCentre), 0).rgb);
}

float MaskAt(float2 pixelCentre)
{
    const float2 clamped = clamp(pixelCentre, 0.5, float2(gWidth, gHeight) - 0.5);
    return gMask.SampleLevel(gLinear, clamped / float2(gMaskW, gMaskH), 0);
}

[numthreads(8, 8, 1)]
void ScatterMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gWidth || id.y >= gHeight)
        return;

    const float4 source = gPicture.Load(int3(id.xy, 0));
    const float2 centre = float2(id.xy) + 0.5;
    const float here = MaskAt(centre);
    const float k = saturate(here * gStrength);
    if (here < gMaskFloor || k <= 0.0)
    {
        gOut[id.xy] = source;
        return;
    }

    const float3 pixel = Encode(source.rgb);

    // The low band: a 5x5 box from nine bilinear fetches (each one covers two pixels at half weight), each fetch weighed
    // by the same edge stop as the taps against the pixel itself, so the band beside a hard edge stays on the pixel's own
    // side and the detail kept (pixel minus band) does not overshoot there
    const float pixelL = Lightness(pixel);
    const float pixelCr = pixel.r - pixelL;
    float3 low = 0.0;
    float lowWeight = 0.0;
    const float offsets[3] = { -1.5, 0.0, 1.5 };
    const float weights[3] = { 0.4, 0.2, 0.4 };
    [unroll] for (int y = 0; y < 3; ++y)
    {
        [unroll] for (int x = 0; x < 3; ++x)
        {
            const float3 s = Fetch(centre + float2(offsets[x], offsets[y]));
            const float sl = Lightness(s);
            const float dl = (sl - pixelL) / (0.12 * pixelL + 0.01);
            const float dc = ((s.r - sl) - pixelCr) / 0.03;
            const float w = weights[x] * weights[y] * exp(-(dl * dl + dc * dc));
            low += s * w;
            lowWeight += w;
        }
    }
    low /= lowWeight;

    const float lowL = Lightness(low);
    const float lowCr = low.r - lowL;
    const float3 sigma = (2.0 + (float3(7.0, 3.5, 2.0) - 2.0) * gRed) * (gRadius / 14.0);
    float3 accum = low;
    float3 weight = 1.0;

    [loop] for (int i = 0; i < kTaps; ++i)
    {
        const float r = gRadius * sqrt((i + 0.5) / kTaps);
        const float t = i * kGoldenAngle;
        const float2 at = centre + r * float2(cos(t), sin(t));
        const float3 tap = Fetch(at);
        const float tl = Lightness(tap);
        const float dl = (tl - lowL) / (0.12 * lowL + 0.01);
        const float dc = ((tap.r - tl) - lowCr) / 0.03;
        const float edge = exp(-(dl * dl + dc * dc));
        const float3 w = exp(-(r * r) / (2.0 * sigma * sigma)) * (MaskAt(at) * edge);
        accum += tap * w;
        weight += w;
    }

    const float3 scattered = accum / weight + gDetail * (pixel - low);
    const float3 result = pixel + (scattered - pixel) * k;
    gOut[id.xy] = float4(Decode(result), source.a);
}
