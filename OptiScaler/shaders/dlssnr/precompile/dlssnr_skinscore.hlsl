// The skin score filter (DlssNr_SkinMask.h says why and how): one running average per token of the model's skin score,
// before the ramp. Same root signature as the skin mask pass.
//   t0 the raw scores (Buffer<float>)  t1 the old average (Buffer<float>)  t2 motion  u1 the new average (RWBuffer<float>)
cbuffer Params : register(b0)
{
    uint gCols;
    uint gRows;
    uint gHasOld;
    uint gHasMotion;
    uint gMotionW;
    uint gMotionH;
    uint gMotionBaseX;
    uint gMotionBaseY;
    float gModelW;
    float gModelH;
    float gMvToUvX;
    float gMvToUvY;
    float gMemory;
    float gJumpLo;
    float gJumpHi;
    float gMoveLo;
    float gMoveHi;
};

Buffer<float>      gRaw    : register(t0);
Buffer<float>      gOld    : register(t1);
Texture2D<float4>  gMotion : register(t2);
RWBuffer<float>    gOut    : register(u1);

[numthreads(8, 8, 1)]
void ScoreMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gCols || id.y >= gRows)
        return;

    const uint index = id.y * gCols + id.x;
    const float raw = gRaw[index];
    float result = raw;

    if (gHasOld != 0 && gMemory > 0.0 && isfinite(raw))
    {
        const float old = gOld[index];
        // the motion at the token's centre (the model's picture is the frame here; the packed layout passes no motion)
        float movePx = 0.0;
        if (gHasMotion != 0)
        {
            const float2 uv = saturate((float2(id.xy) * 16.0 + 8.0) / float2(gModelW, gModelH));
            const int2 mpos = int2(gMotionBaseX, gMotionBaseY) +
                              clamp(int2(floor(uv * float2(gMotionW, gMotionH))), int2(0, 0), int2(gMotionW - 1, gMotionH - 1));
            const float2 mv = gMotion.Load(int3(mpos, 0)).xy;
            movePx = all(isfinite(mv)) ? length(mv * float2(gMvToUvX, gMvToUvY) * float2(gModelW, gModelH)) : 1e6;
        }
        if (isfinite(old))
        {
            const float jump = smoothstep(gJumpLo, gJumpHi, abs(raw - old));
            const float move = smoothstep(gMoveLo, gMoveHi, movePx);
            const float w = gMemory * (1.0 - jump) * (1.0 - move);
            result = raw + (old - raw) * w;
        }
    }
    gOut[index] = result;
}
