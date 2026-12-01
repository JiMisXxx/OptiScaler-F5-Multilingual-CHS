#include <pch.h>

#include <functional>
#include <vector>

#include "IFeature_Dx12.h"
#include "State.h"
#include <misc/DeferredRelease.h>
#include <menu/MenuLifetimeRule.h>
#include <resource_tracking/GenericDepth_Dx12.h>
#include <magic_enum.hpp>

void IFeature_Dx12::ResourceBarrier(ID3D12GraphicsCommandList* InCommandList, ID3D12Resource* InResource,
                                    D3D12_RESOURCE_STATES InBeforeState, D3D12_RESOURCE_STATES InAfterState) const
{
    if (InBeforeState == InAfterState)
        return;

    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = InResource;
    barrier.Transition.StateBefore = InBeforeState;
    barrier.Transition.StateAfter = InAfterState;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    InCommandList->ResourceBarrier(1, &barrier);
}

void IFeature_Dx12::ForwardBarrier(ID3D12GraphicsCommandList* InCommandList, ID3D12Resource* InResource,
                                   D3D12_RESOURCE_STATES InBeforeState, D3D12_RESOURCE_STATES InAfterState)
{
    ResourceBarrier(InCommandList, InResource, InBeforeState, InAfterState);
    _barrierTransitions.emplace_back(InResource, InBeforeState, InAfterState);
}

void IFeature_Dx12::RestoreBarriers(ID3D12GraphicsCommandList* InCommandList)
{
    for (const auto& [resource, before, after] : _barrierTransitions | std::views::reverse)
        ResourceBarrier(InCommandList, resource, after, before);

    _barrierTransitions.clear();
}

bool IFeature_Dx12::CheckSubrect(SubrectSlot InSlot, const Subrect& InRect, ID3D12Resource* InResource)
{
    const uint32_t slotBit = 1u << (uint32_t) InSlot;
    const auto desc = InResource->GetDesc();

    if ((uint64_t) InRect.X + InRect.Width > desc.Width || (uint64_t) InRect.Y + InRect.Height > desc.Height)
    {
        if (!(_subrectWarned & slotBit))
        {
            LOG_WARN("{} subrect {}x{} at ({}, {}) is outside the {}x{} texture, using it as is",
                     magic_enum::enum_name(InSlot), InRect.Width, InRect.Height, InRect.X, InRect.Y, desc.Width,
                     desc.Height);
            _subrectWarned |= slotBit;
        }

        return false;
    }

    if (!(_subrectLogged & slotBit))
    {
        LOG_INFO("{} subrect {}x{} at ({}, {}) of the {}x{} texture, copying it for {}", magic_enum::enum_name(InSlot),
                 InRect.Width, InRect.Height, InRect.X, InRect.Y, desc.Width, desc.Height, Name());
        _subrectLogged |= slotBit;
    }

    auto& copy = SubrectCopy[(size_t) InSlot];

    if (copy == nullptr)
        copy = std::make_unique<RC_Dx12>("Subrect Copy", Device, InSlot == SubrectSlot::Depth);

    return copy->IsInit();
}

ID3D12Resource* IFeature_Dx12::SubrectInput(ID3D12GraphicsCommandList* InCommandList, ID3D12Resource* InResource,
                                            SubrectSlot InSlot)
{
    const auto& rect = GetSubrect(InSlot);

    if (InResource == nullptr || !rect.HasOffset() || !CheckSubrect(InSlot, rect, InResource))
        return InResource;

    auto& copy = SubrectCopy[(size_t) InSlot];

    if (!copy->CreateBufferResource(Device, InResource, rect.Width, rect.Height, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
    {
        return InResource;
    }

    copy->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    if (!copy->Dispatch(InCommandList, InResource, copy->Buffer(), rect.X, rect.Y, 0, 0, rect.Width, rect.Height))
        return InResource;

    copy->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    _subrectCopied[(size_t) InSlot] = copy->Buffer();
    return copy->Buffer();
}

bool IFeature_Dx12::Init(ID3D12Device* InDevice, ID3D12GraphicsCommandList* InCommandList,
                         NVSDK_NGX_Parameter* InParameters)
{
    Device = InDevice;

    auto result = InitInternal(InCommandList, InParameters);

    if (result)
    {
        if (!Config::Instance()->OverlayMenu.value_or_default())
        {
            std::lock_guard lock(ImguiMutex);

            if (Imgui == nullptr && !ImguiRetiring.load())
                Imgui = std::make_unique<Menu_Dx12>(Util::GetProcessWindow(), InDevice);
        }

        OutputScaler = std::make_unique<OS_Dx12>("Output Scaling", InDevice, (TargetWidth() < DisplayWidth()));
        RCAS = std::make_unique<RCAS_Dx12>("RCAS", InDevice);
        // DLSS/DLSSD take the bias mask as is
        if (GetUpscalerType() != Upscaler::DLSS && GetUpscalerType() != Upscaler::DLSSD)
            Bias = std::make_unique<Bias_Dx12>("Bias", InDevice);
        Magnifier = std::make_unique<Magnifier_Dx12>("Magnifier", InDevice);
        F5Lut = std::make_unique<F5Lut_Dx12>("F5LUT", InDevice);

        UpscalerTime = std::make_unique<GpuTime_Dx12>(InDevice);
    }

    return result;
}

bool IFeature_Dx12::Evaluate(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters)
{
    // The depth finder only runs while the game is not calling an upscaler.
    GenericDepthDx12::NoteUpscalerCall();

    // Frees deferred objects even when presents aren't hooked
    DeferredRelease::Collect();

    _subrectCopied = {};

    if (!IsInited())
    {
        LOG_ERROR("Not inited!");
        return false;
    }

    if (Config::Instance()->OverrideSharpness.value_or_default())
        _sharpness = Config::Instance()->Sharpness.value_or_default();
    else
        _sharpness = GetSharpness(InParameters);

    if (_sharpness > 1.0f)
        _sharpness = 1.0f;

    // Those upcalers don't have their own sharpness so always need to use RCAS when sharpness is set
    auto upscaler = GetUpscalerType();
    bool useRcas = upscaler == Upscaler::XeSS ||
                   (upscaler == Upscaler::DLSS && Version() >= feature_version(2, 5, 1)) || upscaler == Upscaler::DLSSD;

    if (!useRcas)
        useRcas = Config::Instance()->RcasEnabled.value_or_default();

    if (_sharpness == 0.0f)
        useRcas = false;

    // Need RCAS for MAS
    if (!useRcas && (Config::Instance()->MotionSharpnessEnabled.value_or_default() &&
                     Config::Instance()->MotionSharpness.value_or_default() > 0.0f))
    {
        useRcas = true;
    }

    if (!RCAS->IsInit())
        useRcas = false;

    bool useOutputScaling =
        Config::Instance()->OutputScalingEnabled.value_or_default() && (LowResMV() || RenderWidth() == DisplayWidth());

    if (!OutputScaler->IsInit())
        useOutputScaling = false;

    ID3D12Resource* paramOutput = nullptr;
    ID3D12Resource* paramMotion = nullptr;
    ID3D12Resource* paramDepth = nullptr;

    InParameters->Get(NVSDK_NGX_Parameter_Output, &paramOutput);
    InParameters->Get(NVSDK_NGX_Parameter_MotionVectors, &paramMotion);
    InParameters->Get(NVSDK_NGX_Parameter_Depth, &paramDepth);

    // The output base is needed before EvaluateInternal, which reads them again with this frame's render size.
    // Kept as a copy, the backend reads the zeroed base when we place the output.
    ReadSubrects(InParameters);
    const Subrect outputRect = GetSubrect(SubrectSlot::Output);

    // Order is important as that's the order of shader dispatch
    std::vector<ShaderPass> pipeline;

    if (useOutputScaling)
    {
        pipeline.push_back(
            { // Setup
              [&](ID3D12Resource* nextOutput) -> ID3D12Resource*
              {
                  if (OutputScaler->CreateBufferResource(Device, nextOutput, TargetWidth(), TargetHeight(),
                                                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                  {
                      OutputScaler->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                      return OutputScaler->Buffer();
                  }
                  return nullptr;
              },

              // Dispatch
              [&](ID3D12Resource* input, ID3D12Resource* output) -> bool
              {
                  LOG_DEBUG("Scaling output...");
                  OutputScaler->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                  if (!OutputScaler->Dispatch(InCommandList, input, output))
                  {
                      Config::Instance()->OutputScalingEnabled.set_volatile_value(false);
                      State::Instance().changeBackend[Handle()->Id] = true;
                      return false;
                  }
                  return true;
              } });
    }

    _actualSharpness.reset();
    if (useRcas)
    {
        pipeline.push_back(
            { // Setup
              [&](ID3D12Resource* nextOutput) -> ID3D12Resource*
              {
                  // Same checks as Dispatch, a skipped pass must not take over the output
                  if (paramMotion && paramOutput &&
                      RCAS->CreateBufferResource(Device, nextOutput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) &&
                      RCAS->CanRender())
                  {
                      // Disable any built-in sharpness shaders
                      InParameters->Set(NVSDK_NGX_Parameter_Sharpness, 0.0f);
                      _actualSharpness = _sharpness;
                      _sharpness = 0.0f;

                      RCAS->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                      return RCAS->Buffer();
                  }
                  return nullptr;
              },

              // Dispatch
              [&](ID3D12Resource* input, ID3D12Resource* output) -> bool
              {
                  if (!RCAS->CanRender() || !paramMotion || !paramOutput)
                      return true;

                  RCAS->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                  RcasConstants rcasConstants {};

                  rcasConstants.Sharpness = _actualSharpness.value_or(_sharpness);
                  rcasConstants.DepthIsLinear = DepthLinear();
                  rcasConstants.DepthIsReversed = DepthInverted();
                  rcasConstants.IsHdr = IsHdr();

                  // Restore value
                  _sharpness = _actualSharpness.value_or(_sharpness);
                  _actualSharpness.reset();

                  InParameters->Get(NVSDK_NGX_Parameter_MV_Scale_X, &rcasConstants.MvScaleX);
                  InParameters->Get(NVSDK_NGX_Parameter_MV_Scale_Y, &rcasConstants.MvScaleY);

                  float nearPlane = 0.0f;
                  float farPlane = 0.0f;

                  // We need camera near and far for DLSSD
                  // We passthrough those values from the DLSSG params onto the upscaler's params
                  if (InParameters->Get("DLSSG.CameraNear", &nearPlane) == NVSDK_NGX_Result_Success &&
                      InParameters->Get("DLSSG.CameraFar", &farPlane) == NVSDK_NGX_Result_Success)
                  {
                      rcasConstants.CameraNear = nearPlane;
                      rcasConstants.CameraFar = farPlane;
                  }
                  else
                  {
                      rcasConstants.CameraNear = Config::Instance()->FsrCameraNear.value_or_default();
                      rcasConstants.CameraFar = Config::Instance()->FsrCameraFar.value_or_default();
                  }

                  // RCAS works on the view at (0, 0), reuse the backend's copies or crop for native subrect backends
                  auto viewInput = [&](SubrectSlot slot, ID3D12Resource* resource)
                  {
                      auto copied = _subrectCopied[(size_t) slot];
                      return copied != nullptr ? copied : SubrectInput(InCommandList, resource, slot);
                  };

                  if (!RCAS->Dispatch(InCommandList, input, viewInput(SubrectSlot::MV, paramMotion), rcasConstants,
                                      output, viewInput(SubrectSlot::Depth, paramDepth)))
                  {
                      Config::Instance()->RcasEnabled.set_volatile_value(false);
                      return false;
                  }
                  return true;
              } });
    }

    // F5LUT: the LUT stack on the upscaler's output, after sharpening, while NR is not grading it (F5Lut_Common.h)
    if (F5Lut != nullptr && F5Lut->ShouldRun(IsHdr()))
    {
        pipeline.push_back(
            { // Setup
              [&](ID3D12Resource* nextOutput) -> ID3D12Resource*
              {
                  if (F5Lut->CreateBufferResource(Device, nextOutput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                  {
                      F5Lut->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                      return F5Lut->Buffer();
                  }
                  return nullptr;
              },

              // Dispatch
              [&](ID3D12Resource* input, ID3D12Resource* output) -> bool
              {
                  F5Lut->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                  // The game's exposure sets the white point of a linear HDR frame (none with auto exposure)
                  ID3D12Resource* exposure = nullptr;
                  float preExposure = 1.0f;
                  if (IsHdr() && !AutoExposure())
                  {
                      if (InParameters->Get(NVSDK_NGX_Parameter_ExposureTexture, &exposure) != NVSDK_NGX_Result_Success)
                          InParameters->Get(NVSDK_NGX_Parameter_ExposureTexture, (void**) &exposure);
                      InParameters->Get(NVSDK_NGX_Parameter_DLSS_Pre_Exposure, &preExposure);
                  }

                  return F5Lut->Dispatch(InCommandList, input, output, IsHdr(), exposure, preExposure);
              } });
    }

    if (Magnifier->ShouldRun())
    {
        pipeline.push_back(
            { // Setup
              [&](ID3D12Resource* nextOutput) -> ID3D12Resource*
              {
                  // Same checks as Dispatch, a skipped pass must not take over the output
                  if (paramMotion && paramOutput &&
                      Magnifier->CreateBufferResource(Device, nextOutput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) &&
                      Magnifier->CanRender())
                  {
                      Magnifier->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                      return Magnifier->Buffer();
                  }

                  return nullptr;
              },

              // Dispatch
              [&](ID3D12Resource* input, ID3D12Resource* output) -> bool
              {
                  if (!Magnifier->CanRender() || !paramMotion || !paramOutput)
                      return true;

                  Magnifier->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                  return Magnifier->Dispatch(InCommandList, input, output);
              } });
    }

    // The upscaler and the passes work on the view at (0, 0) of our buffers, this last pass writes it to the output
    // base. Native subrect upscalers without passes write there by themselves.
    const bool nativeSubrects = upscaler == Upscaler::XeSS || upscaler == Upscaler::DLSS || upscaler == Upscaler::DLSSD;
    bool placeOutput = false;

    if (paramOutput && outputRect.HasOffset() && (!nativeSubrects || !pipeline.empty()) &&
        CheckSubrect(SubrectSlot::Output, outputRect, paramOutput))
    {
        // By value, the lambdas run after this scope
        RC_Dx12* copy = SubrectCopy[(size_t) SubrectSlot::Output].get();

        pipeline.push_back({ // Setup
                             [&, copy](ID3D12Resource* nextOutput) -> ID3D12Resource*
                             {
                                 if (!copy->CreateBufferResource(Device, nextOutput, outputRect.Width,
                                                                 outputRect.Height,
                                                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                                 {
                                     return nullptr;
                                 }

                                 copy->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                                 placeOutput = true;
                                 return copy->Buffer();
                             },

                             // Dispatch
                             [&, copy](ID3D12Resource* input, ID3D12Resource* output) -> bool
                             {
                                 copy->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                                 return copy->Dispatch(InCommandList, input, output, 0, 0, outputRect.X, outputRect.Y,
                                                       outputRect.Width, outputRect.Height);
                             } });
    }

    // RCAS setup and DLSS zero the game's sharpness, restored after EvaluateInternal
    float originalSharpness = 0.0f;
    bool hasSharpness =
        InParameters->Get(NVSDK_NGX_Parameter_Sharpness, &originalSharpness) == NVSDK_NGX_Result_Success;

    // Iterate BACKWARDS to establish where each shader needs to pull its input from
    ID3D12Resource* currentTarget = paramOutput;
    for (auto it = pipeline.rbegin(); it != pipeline.rend(); ++it)
    {
        ID3D12Resource* requiredInput = it->Setup(currentTarget);
        if (requiredInput)
        {
            it->outputBuffer = currentTarget;
            it->inputBuffer = requiredInput;
            currentTarget = requiredInput; // Shift the target back for the next previous stage
        }
    }

    // Upscaler will write to the first active shader, or just output
    InParameters->Set(NVSDK_NGX_Parameter_Output, currentTarget);
    struct RestoreOutput
    {
        NVSDK_NGX_Parameter* params;
        ID3D12Resource* output;
        ~RestoreOutput() { params->Set(NVSDK_NGX_Parameter_Output, output); }
    } restoreOutput { InParameters, paramOutput };

    if (placeOutput)
    {
        InParameters->Set(NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_X, 0u);
        InParameters->Set(NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_Y, 0u);
    }

    UpscalerTime->Start(InCommandList);

    _barrierTransitions.clear();

    // Game's real output, our pass buffers track their own state
    std::optional<int32_t> outputBarrier = Config::Instance()->OutputResourceBarrier;
    if (paramOutput && outputBarrier.has_value() && upscaler != Upscaler::DLSS && upscaler != Upscaler::DLSSD)
    {
        ForwardBarrier(InCommandList, paramOutput, (D3D12_RESOURCE_STATES) outputBarrier.value(),
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    auto evalResult = EvaluateInternal(InCommandList, InParameters);

    UpscalerTime->End(InCommandList);

    if (placeOutput)
    {
        InParameters->Set(NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_X, outputRect.X);
        InParameters->Set(NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_Y, outputRect.Y);
    }

    if (hasSharpness)
        InParameters->Set(NVSDK_NGX_Parameter_Sharpness, originalSharpness);

    if (!evalResult)
    {
        RestoreBarriers(InCommandList);
        return false;
    }

    // Iterate FORWARDS to execute the shaders in the defined order
    for (auto& pass : pipeline)
    {
        if (pass.inputBuffer && pass.outputBuffer)
        {
            if (!pass.Dispatch(pass.inputBuffer, pass.outputBuffer))
            {
                RestoreBarriers(InCommandList);
                return true;
            }
        }
    }

    // imgui
    if (!Config::Instance()->OverlayMenu.value_or_default() && _frameCount > 30)
    {
        std::lock_guard lock(ImguiMutex);

        menulife::Inputs menu;
        menu.hasMenu = Imgui != nullptr;
        menu.retiring = ImguiRetiring.load();
        menu.fits = menu.hasMenu && !Imgui->IsHandleDifferent() &&
                    (paramOutput == nullptr || Imgui->Fits(Device, paramOutput->GetDesc().Format));

        switch (menulife::Next(menu))
        {
        case menulife::Step::Draw:
            Imgui->Render(InCommandList, paramOutput);
            break;
        case menulife::Step::Create:
            // The window IsHandleDifferent compares with: the foreground one (another app while alt-tabbed) made it
            // differ at once and retire again
            Imgui = std::make_unique<Menu_Dx12>(Util::GetProcessWindow(), Device);
            break;
        case menulife::Step::Retire:
            RetireImgui("another window, device or output format");
            break;
        case menulife::Step::Wait:
            break;
        }
    }

    InParameters->Set(NVSDK_NGX_Parameter_Output, paramOutput);

    // After Imgui, which expects the output in UAV
    RestoreBarriers(InCommandList);

    return evalResult;
}

std::optional<double> IFeature_Dx12::ReadUpscalerTime(void* commandQueueVoid)
{
    if (!UpscalerTime || !RCAS || !OutputScaler)
        return std::nullopt;

    ID3D12CommandQueue* commandQueue = (ID3D12CommandQueue*) commandQueueVoid;

    lastUpscalerTime = UpscalerTime->ReadGpuTime(commandQueue);
    lastRcasTime = RCAS->ReadGpuTime(commandQueue);
    lastOutputScalingTime = OutputScaler->ReadGpuTime(commandQueue);

    return sumOpts(lastUpscalerTime, lastRcasTime, lastOutputScalingTime);
}

void IFeature_Dx12::ReadDetailedGpuTimes(void* commandQueueVoid, std::vector<DetailedGpuTime>& detailedGpuTimes)
{
    ID3D12CommandQueue* commandQueue = (ID3D12CommandQueue*) commandQueueVoid;

    detailedGpuTimes.clear();

    // Do not call ReadGpuTime twice for shaders
    if (lastUpscalerTime)
        detailedGpuTimes.emplace_back(DetailedGpuTime { ShortName(), lastUpscalerTime.value(), true });

    if (lastRcasTime)
        detailedGpuTimes.emplace_back(DetailedGpuTime { RCAS->Name(), lastRcasTime.value(), true });

    if (lastOutputScalingTime)
        detailedGpuTimes.emplace_back(DetailedGpuTime { OutputScaler->Name(), lastOutputScalingTime.value(), true });

    auto magnifierTime = Magnifier->ReadGpuTime(commandQueue);

    if (magnifierTime)
        detailedGpuTimes.emplace_back(DetailedGpuTime { Magnifier->Name(), magnifierTime.value(), false });

    if (F5Lut != nullptr)
    {
        if (auto f5LutTime = F5Lut->ReadGpuTime(commandQueue))
            detailedGpuTimes.emplace_back(DetailedGpuTime { F5Lut->Name(), f5LutTime.value(), false });
    }
}

IFeature_Dx12::IFeature_Dx12(unsigned int InHandleId, NVSDK_NGX_Parameter* InParameters) { ++LiveFeatures; }

void IFeature_Dx12::RetireImgui(const char* why)
{
    if (Imgui == nullptr)
        return;

    LOG_INFO("In-upscaler menu: retired ({}), freed after the delay; a new one only then", why);
    ImguiRetiring = true;
    Util::DelayedDestroy(std::make_unique<RetiredImgui>(std::move(Imgui)));
}

IFeature_Dx12::RetiredImgui::~RetiredImgui()
{
    {
        std::lock_guard lock(ImguiMutex);

        // Under the loader lock: left, as the feature destructor leaves its parts
        if (State::Instance().isShuttingDown)
            menu.release();
        else
            menu.reset();
    }

    ImguiRetiring = false;
}

IFeature_Dx12::~IFeature_Dx12()
{
    if (State::Instance().isShuttingDown)
    {
        // Returning alone still runs unique_ptr destructors under the loader lock.
        OutputScaler.release();
        RCAS.release();
        Bias.release();
        Magnifier.release();
        F5Lut.release();
        for (auto& copy : SubrectCopy)
            copy.release();
        UpscalerTime.release();
        return;
    }

    // Not the menu: the feature that replaces this one has been drawing with it, and its lists may still be on the GPU
    // (RE2 hung on AMD when it was freed here). It goes with the last feature, after the same delay.
    if (menulife::RetireOnFeatureGone(--LiveFeatures))
    {
        std::lock_guard lock(ImguiMutex);
        RetireImgui("the last upscaler feature is gone");
    }

    OutputScaler.reset();
    RCAS.reset();
    Bias.reset();
    // Its lattice and buffer may still be read by lists on the GPU
    Util::DelayedDestroy(std::move(F5Lut));

    // The last copy lists may still read them
    for (auto& copy : SubrectCopy)
    {
        if (copy != nullptr)
            Util::DelayedDestroy(std::move(copy));
    }
}
