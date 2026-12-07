#include "pch.h"

#include "RCAS_Common.h"

void RCAS_Common::FillMotionConstants(InternalConstants& OutConstants, const RcasConstants& InConstants)
{
    if (Config::Instance()->ContrastEnabled.value_or_default())
        OutConstants.Contrast = Config::Instance()->Contrast.value_or_default();
    else
        OutConstants.Contrast = 0.0f;

    OutConstants.Sharpness = InConstants.Sharpness;
    OutConstants.MvScaleX = InConstants.MvScaleX;
    OutConstants.MvScaleY = InConstants.MvScaleY;

    OutConstants.DisplaySizeMV =
        (OutConstants.MotionWidth == OutConstants.OutputWidth && OutConstants.MotionHeight == OutConstants.OutputHeight)
            ? 1
            : 0;

    OutConstants.DynamicSharpenEnabled = Config::Instance()->MotionSharpnessEnabled.value_or_default() ? 1 : 0;
    OutConstants.MotionSharpness = Config::Instance()->MotionSharpness.value_or_default();
    OutConstants.Debug = Config::Instance()->MotionSharpnessDebug.value_or_default() ? 1 : 0;
    OutConstants.Threshold = Config::Instance()->MotionThreshold.value_or_default();
    OutConstants.ScaleLimit = Config::Instance()->MotionScaleLimit.value_or_default();
}

void RCAS_Common::SetTimedShader(SharpenShader InShader)
{
    // Same names as the Method combo of the menu
    const char* name = "RCAS";

    switch (InShader)
    {
    case SharpenShader::DepthAware:
        name = "Depth Aware (RCAS)";
        break;
    case SharpenShader::LocalContrastDepthAware:
        name = "Depth Aware (DAS)";
        break;
    case SharpenShader::BabaNeural:
        name = "Neural (BaBa)";
        break;
    case SharpenShader::OptiSharpen:
        name = "OptiSharpen";
        break;
    default:
        break;
    }

    _timedShaderName = name;
}

void RCAS_Common::FillMotionConstants(InternalConstantsDA& OutConstants, const RcasConstants& InConstants)
{
    OutConstants.Sharpness = InConstants.Sharpness * 2.0f;
    OutConstants.MvScaleX = InConstants.MvScaleX;
    OutConstants.MvScaleY = InConstants.MvScaleY;

    OutConstants.DynamicSharpenEnabled = Config::Instance()->MotionSharpnessEnabled.value_or_default() ? 1 : 0;
    OutConstants.Debug = Config::Instance()->MotionSharpnessDebug.value_or_default() ? 3 : 0;
    OutConstants.MotionSharpness = Config::Instance()->MotionSharpness.value_or_default();
    OutConstants.MotionThreshold = Config::Instance()->MotionThreshold.value_or_default();
    OutConstants.MotionScaleLimit = Config::Instance()->MotionScaleLimit.value_or_default();

    OutConstants.DepthIsLinear = InConstants.DepthIsLinear ? 1 : 0;
    OutConstants.DepthIsReversed = InConstants.DepthIsReversed ? 1 : 0;
    OutConstants.DepthScale =
        Config::Instance()->DADepthScale.value_or(OutConstants.DepthIsLinear == 0 ? 35.0f : 250.0f);
    OutConstants.DepthBias =
        Config::Instance()->DADepthBias.value_or(OutConstants.DepthIsLinear == 0 ? 0.001f : 0.0015f);

    OutConstants.DepthLinearA = InConstants.CameraNear * InConstants.CameraFar;
    OutConstants.DepthLinearB = InConstants.CameraFar;
    OutConstants.DepthLinearC = InConstants.CameraFar - InConstants.CameraNear;

    OutConstants.DepthTextureScale = (float) OutConstants.DepthWidth / (float) OutConstants.OutputWidth;
    // true clamps to 0..1; unset: an SDR picture is clamped, an HDR one is not
    OutConstants.ClampOutput = Config::Instance()->DAClampOutput.value_or(!InConstants.IsHdr) ? 1 : 0;

    OutConstants.DisplaySizeMV =
        (OutConstants.MotionWidth == OutConstants.OutputWidth && OutConstants.MotionHeight == OutConstants.OutputHeight)
            ? 1
            : 0;
}

void RCAS_Common::FillMotionConstants(InternalConstantsBaba& OutConstants, const RcasConstants& InConstants)
{
    // Like the depth aware shaders: 0.5 is the ReShade shader's Intensity 1.0, 1.0 its maximum 2.0
    OutConstants.Sharpness = InConstants.Sharpness * 2.0f;
    OutConstants.EdgeResponse = std::clamp(Config::Instance()->BabaEdgeResponse.value_or_default(), -1.0f, 1.0f);
    OutConstants.Model = Config::Instance()->BabaModel.value_or_default();
    OutConstants.ViewMode = Config::Instance()->BabaDebugView.value_or_default();

    // HDR input is scene-linear: the shader gamma encodes its luma for the network. Off unless asked for: a game that
    // reports SDR can still send values above 1 (pre-tonemap colour), the shader scales for that
    OutConstants.HdrInput = InConstants.IsHdr ? 1 : 0;
    OutConstants.ClampOutput = Config::Instance()->DAClampOutput.value_or(false) ? 1 : 0;

    OutConstants.MvScaleX = InConstants.MvScaleX;
    OutConstants.MvScaleY = InConstants.MvScaleY;

    // No motion texture, nothing to read the motion from
    OutConstants.DynamicSharpenEnabled = (Config::Instance()->MotionSharpnessEnabled.value_or_default() &&
                                          OutConstants.MotionWidth > 0 && OutConstants.MotionHeight > 0)
                                             ? 1
                                             : 0;
    OutConstants.Debug = Config::Instance()->MotionSharpnessDebug.value_or_default() ? 1 : 0;
    OutConstants.MotionSharpness = Config::Instance()->MotionSharpness.value_or_default();
    OutConstants.MotionThreshold = Config::Instance()->MotionThreshold.value_or_default();
    OutConstants.MotionScaleLimit = Config::Instance()->MotionScaleLimit.value_or_default();

    OutConstants.DisplaySizeMV =
        (OutConstants.MotionWidth == OutConstants.OutputWidth && OutConstants.MotionHeight == OutConstants.OutputHeight)
            ? 1
            : 0;
}

const char* RCAS_Common::OptiVariantName(int InVariant)
{
    switch (InVariant)
    {
    case 0:
        return "Natural D10 fp32";
    case 1:
        return "Crisp D10 p50 fp32";
    case 2:
        return "Natural D10 fp16 packed";
    case 3:
        return "Crisp D10 p50 fp16 packed";
    case 4:
        return "Natural V4s3 fp32";
    case 5:
        return "Natural V4s3 fp16 packed";
    default:
        return "Natural D10 fp32";
    }
}

int RCAS_Common::OptiFp32FallbackVariant(int InVariant)
{
    switch (InVariant)
    {
    case 2:
        return 0;
    case 3:
        return 1;
    case 5:
        return 4;
    default:
        return -1;
    }
}

int RCAS_Common::OptiDx11SlotForVariant(int InVariant)
{
    switch (std::clamp(InVariant, 0, kOptiVariantCount - 1))
    {
    case 1:
    case 3:
        return 1;
    case 4:
    case 5:
        return 2;
    default:
        return 0;
    }
}

bool RCAS_Common::ShouldSkipNoOpSharpen(SharpenShader InShader, const RcasConstants& InConstants, bool InPlace)
{
    // de-turbo A5: skip dispatching a no-op sharpen pass when output is in-place, sharpness is 0, and all debug views are off
    if (!InPlace || InConstants.Sharpness != 0.0f || InShader == SharpenShader::DepthAware ||
        InShader == SharpenShader::LocalContrastDepthAware)
        return false;
    auto* cfg = Config::Instance();
    if (cfg->MotionSharpnessEnabled.value_or_default())
        return false;
    if (cfg->MotionSharpnessDebug.value_or_default())
        return false;
    if (InShader == SharpenShader::BabaNeural && cfg->BabaDebugView.value_or_default() != 0)
        return false;
    if (InShader == SharpenShader::OptiSharpen && cfg->OptiSharpenDebugView.value_or_default() != 0)
        return false;
    if (cfg->DAClampOutput.value_or(false))
        return false;
    return true;
}

void RCAS_Common::FillMotionConstantsOpti(InternalConstantsBaba& OutConstants, const RcasConstants& InConstants)
{
    OutConstants.Sharpness = InConstants.Sharpness * 2.0f;
    OutConstants.EdgeResponse = 0.0f;
    const int variant = std::clamp(Config::Instance()->OptiSharpenModel.value_or_default(), 0, kOptiVariantCount - 1);
    OutConstants.Model = (variant == 1 || variant == 3) ? 1 : 0;
    OutConstants.ViewMode = std::clamp(Config::Instance()->OptiSharpenDebugView.value_or_default(), 0, 2);

    // OptiSharpen is scale-equivariant across SDR, scRGB, linear HDR, and pre-tonemap
    OutConstants.HdrInput = 0;
    OutConstants.ClampOutput = Config::Instance()->DAClampOutput.value_or(false) ? 1 : 0;

    OutConstants.MvScaleX = InConstants.MvScaleX;
    OutConstants.MvScaleY = InConstants.MvScaleY;

    OutConstants.DynamicSharpenEnabled = (Config::Instance()->MotionSharpnessEnabled.value_or_default() &&
                                          OutConstants.MotionWidth > 0 && OutConstants.MotionHeight > 0)
                                             ? 1
                                             : 0;
    OutConstants.Debug = Config::Instance()->MotionSharpnessDebug.value_or_default() ? 1 : 0;
    OutConstants.MotionSharpness = Config::Instance()->MotionSharpness.value_or_default();
    OutConstants.MotionThreshold = Config::Instance()->MotionThreshold.value_or_default();
    OutConstants.MotionScaleLimit = Config::Instance()->MotionScaleLimit.value_or_default();

    OutConstants.DisplaySizeMV =
        (OutConstants.MotionWidth == OutConstants.OutputWidth && OutConstants.MotionHeight == OutConstants.OutputHeight)
            ? 1
            : 0;
}
