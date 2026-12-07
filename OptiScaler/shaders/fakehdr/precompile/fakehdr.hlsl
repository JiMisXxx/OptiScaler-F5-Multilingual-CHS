// Fake HDR: a look made from a soft contrast curve plus a small local bloom.
// Reimplemented from MagpieExtras' FakeHDR.hlsl, itself a port of the FakeHDR.fx ReShade
// shader by CeeJay.dk (ReShade Shaders). The tap pattern, the bloom mix and the curve are
// the shader's; the sampling, the pass and the integration are this fork's own.
//
// The original works on display-referred SDR values. A game can render linearly even on an
// SDR monitor (RDR2 does), so LinearInput applies the same look in display space and returns
// to linear, carrying highlights above the white level through unchanged.
//
// The dispatch covers the look's rectangle (OutputWidth x Height); the source holds it at its
// own origin and the destination is written where it sits (OutputOffset), so a bridge can look
// one view of a game texture that holds more than it and leave the rest as the game had it.

#ifdef VK_MODE
cbuffer Params : register(b0, space0)
#else
cbuffer Params : register(b0)
#endif
{
    uint OutputWidth;
    uint OutputHeight;
    float Power;
    float Radius1;
    float Radius2;
    uint LinearInput;
    float LinearWhite;
    uint OutputOffsetX;
    uint OutputOffsetY;
};

#ifdef VK_MODE
[[vk::binding(1, 0)]]
#endif
Texture2D<float4> Source : register(t0);

// FAKEHDR_ANY_FORMAT_TARGET writes a storage image declared without a format, which needs the
// game to enable shaderStorageImageWriteWithoutFormat. Otherwise dxc declares rgba16f from
// float4, and only 16-bit float targets can be written.
#ifdef VK_MODE
#ifdef FAKEHDR_ANY_FORMAT_TARGET
[[vk::image_format("unknown")]]
#else
[[vk::image_format("rgba16f")]]
#endif
[[vk::binding(2, 0)]]
#endif
RWTexture2D<float4> Dest : register(u0);

static const float2 kOffsets[8] = {
    float2(1.5, -1.5), float2(-1.5, -1.5), float2(1.5, 1.5), float2(-1.5, 1.5),
    float2(0.0, -2.5), float2(0.0, 2.5),   float2(-2.5, 0.0), float2(2.5, 0.0),
};

// A linear game image is brought to display space for the look and taken back afterwards.
// White is LinearWhite in the picture's linear units (1.0, or the game's pre-exposure when it
// hands one). Values above it are clipped here but restored from the original texel by CSMain.
float3 ToLook(float3 value) { return LinearInput ? pow(saturate(value / LinearWhite), 1.0f / 2.2f) : value; }
float3 FromLook(float3 value) { return LinearInput ? pow(saturate(value), 2.2f) * LinearWhite : value; }

// The original uses a linear sampler. The four loads here give the same bilinear result and
// keep the pass free of sampler state in every backend.
float3 SampleBilinear(float2 position, int2 maxCoord)
{
    float2 base = floor(position - 0.5f);
    float2 f = position - 0.5f - base;
    int2 i0 = int2(base);
    int2 i1 = i0 + 1;

    int2 c00 = clamp(i0, int2(0, 0), maxCoord);
    int2 c10 = clamp(int2(i1.x, i0.y), int2(0, 0), maxCoord);
    int2 c01 = clamp(int2(i0.x, i1.y), int2(0, 0), maxCoord);
    int2 c11 = clamp(i1, int2(0, 0), maxCoord);

    float3 top = lerp(Source.Load(int3(c00, 0)).rgb, Source.Load(int3(c10, 0)).rgb, f.x);
    float3 bottom = lerp(Source.Load(int3(c01, 0)).rgb, Source.Load(int3(c11, 0)).rgb, f.x);
    return ToLook(lerp(top, bottom, f.y));
}

[numthreads(16, 16, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= OutputWidth || id.y >= OutputHeight)
        return;

    int2 maxCoord = int2((int) OutputWidth - 1, (int) OutputHeight - 1);
    float2 center = float2(id.xy) + 0.5f;

    float4 src = Source.Load(int3(int2(id.xy), 0));
    float3 color = ToLook(src.rgb);
    float3 highlights = LinearInput ? max(src.rgb - LinearWhite, 0.0f) : 0.0f;

    float3 bloom1 = 0.0f;
    float3 bloom2 = 0.0f;

    [unroll] for (int k = 0; k < 8; k++)
    {
        bloom1 += SampleBilinear(center + kOffsets[k] * Radius1, maxCoord);
        bloom2 += SampleBilinear(center + kOffsets[k] * Radius2, maxCoord);
    }

    bloom1 *= 0.005f;
    bloom2 *= 0.01f;

    float3 hdr = (color + (bloom2 - bloom1)) * (Radius2 - Radius1);
    // pow(0, 0) is a NaN on some hardware (Power 0 on pure black); every other value at it gives
    // 1, so the floor keeps the black pixels from being the only poisoned ones.
    float3 result = saturate(pow(max(abs(color + hdr), 1e-6f), abs(Power)) + hdr);

    Dest[int2(id.xy) + int2(OutputOffsetX, OutputOffsetY)] = float4(FromLook(result) + highlights, src.a);
}
