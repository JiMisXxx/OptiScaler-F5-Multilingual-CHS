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
