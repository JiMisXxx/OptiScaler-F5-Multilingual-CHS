#include <pch.h>

#include <functional>
#include <vector>

#include "IFeature_Dx12.h"
#include "State.h"
#include <misc/DeferredRelease.h>
#include <menu/MenuLifetimeRule.h>
#include <resource_tracking/GenericDepth_Dx12.h>
#include <magic_enum.hpp>
#include <shaders/resource_copy/RC_Common.h>
#include <hooks/D3D12_Hooks.h>
#include <dlssnr/DlssNrFeature_Dx12.h>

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
    // Backends get our padded copies in place of the game's inputs, they track their own state
    if (IsPadBuffer(InResource))
        return;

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
    const auto desc = InResource->GetDesc();

    if (!SubrectFits(InSlot, InRect, desc.Width, desc.Height))
        return false;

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

ID3D12Resource* IFeature_Dx12::MaskInput(ID3D12Resource* InResource)
{
    if (InResource == nullptr || !RC_Formats::IsInteger(InResource->GetDesc().Format))
        return InResource;

    WarnIntegerMask(InResource->GetDesc().Format);
    return nullptr;
}

bool IFeature_Dx12::IsPadBuffer(ID3D12Resource* InResource) const
{
    return InResource != nullptr && std::ranges::any_of(PadCopy, [InResource](const auto& copy)
                                                        { return copy != nullptr && copy->Buffer() == InResource; });
}

ID3D12Resource* IFeature_Dx12::PadInput(ID3D12GraphicsCommandList* InCommandList, ID3D12Resource* InResource,
                                        PadSlot InSlot, uint32_t InWidth, uint32_t InHeight, uint32_t InPadWidth,
                                        uint32_t InPadHeight)
{
    auto& copy = PadCopy[InSlot];

    if (copy == nullptr)
        copy = std::make_unique<RC_Dx12>("Pad Copy", Device, InSlot == PadDepth);

    // Grows with dynamic resolution, the upscaler reads only the padded size from (0, 0)
    if (!copy->IsInit() ||
        !copy->CreateBufferResource(Device, InResource, InPadWidth, InPadHeight, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
    {
        return nullptr;
    }

    copy->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // Repeating the edges keeps the padding out of the view's border pixels
    if (!copy->Dispatch(InCommandList, InResource, copy->Buffer(), 0, 0, 0, 0, InWidth, InHeight, InPadWidth,
                        InPadHeight))
    {
        return nullptr;
    }

    copy->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    return copy->Buffer();
}

bool IFeature_Dx12::CheckPadRecreation(NVSDK_NGX_Parameter* InParameters, uint32_t InUpscaleWidth,
                                       uint32_t InUpscaleHeight)
{
    if (InUpscaleWidth == 0 || InUpscaleHeight == 0)
        return false;

    // Padding only shrinks, a bigger upscale size needs the max size upscaler back
    unsigned int maxWidth = 0;
    unsigned int maxHeight = 0;
    InParameters->Get("FSR.maxUpscaleSize.width", &maxWidth);
    InParameters->Get("FSR.maxUpscaleSize.height", &maxHeight);

    if ((InUpscaleWidth > DisplayWidth() || InUpscaleHeight > DisplayHeight()) &&
        (DisplayWidth() < maxWidth || DisplayHeight() < maxHeight))
    {
        LOG_INFO("Upscale size {}x{} is bigger than {}x{}, recreating the upscaler for the max size", InUpscaleWidth,
                 InUpscaleHeight, DisplayWidth(), DisplayHeight());
        InParameters->Set("OptiScaler.PadExactUpscaleSize", 0);
        State::Instance().changeBackend[Handle()->Id] = true;
        return true;
    }

    if (InUpscaleWidth == DisplayWidth() && InUpscaleHeight == DisplayHeight())
    {
        _padStableFrames = 0;
        return false;
    }

    if (InUpscaleWidth != _padLastUpscaleWidth || InUpscaleHeight != _padLastUpscaleHeight)
    {
        _padLastUpscaleWidth = InUpscaleWidth;
        _padLastUpscaleHeight = InUpscaleHeight;
        _padStableFrames = 0;
        return false;
    }

    // Padded this frame too, the new upscaler takes over on the next one
    if (++_padStableFrames == PadStableFrames)
    {
        LOG_INFO("Upscale size {}x{} stayed the same for {} frames, recreating the upscaler for it", InUpscaleWidth,
                 InUpscaleHeight, PadStableFrames);
        InParameters->Set("OptiScaler.PadExactUpscaleSize", 1);
        InParameters->Set("OptiScaler.PadExactWidth", InUpscaleWidth);
        InParameters->Set("OptiScaler.PadExactHeight", InUpscaleHeight);
        State::Instance().changeBackend[Handle()->Id] = true;
    }

    return false;
}

bool IFeature_Dx12::PadInputs(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters,
                              uint32_t InUpscaleWidth, uint32_t InUpscaleHeight, PadRestore& OutRestore)
{
    if (InUpscaleWidth == 0 || InUpscaleHeight == 0 || InUpscaleWidth > DisplayWidth() ||
        InUpscaleHeight > DisplayHeight() || (InUpscaleWidth == DisplayWidth() && InUpscaleHeight == DisplayHeight()))
    {
        return false;
    }

    auto disablePadding = [&](const char* reason)
    {
        LOG_ERROR("Can't pad {}, recreating the upscaler for the upscale size", reason);
        RestorePadding(InParameters, OutRestore);
        OutRestore = {};

        // Also for the next upscaler, the FFX inputs set it on the game's parameters
        _padToMaxUpscaleSize = false;
        InParameters->Set("OptiScaler.PadToMaxUpscaleSize", 0);
        State::Instance().changeBackend[Handle()->Id] = true;
        return false;
    };

    unsigned int renderWidth = 0;
    unsigned int renderHeight = 0;

    if (InParameters->Get(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, &renderWidth) !=
            NVSDK_NGX_Result_Success ||
        InParameters->Get(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, &renderHeight) !=
            NVSDK_NGX_Result_Success ||
        renderWidth == 0 || renderHeight == 0)
    {
        return disablePadding("without a render size");
    }

    // Same pixel size as the upscale size's render, the upscaler can't take more than it was created with
    auto padWidth = (uint32_t) ((uint64_t) renderWidth * DisplayWidth() / InUpscaleWidth);
    auto padHeight = (uint32_t) ((uint64_t) renderHeight * DisplayHeight() / InUpscaleHeight);

    if (padWidth > _maxRenderWidth || padHeight > _maxRenderHeight)
    {
        if (!_padWarned)
        {
            LOG_WARN("Render {}x{} for upscale size {}x{} needs {}x{}, more than {}x{}, the view will be scaled",
                     renderWidth, renderHeight, InUpscaleWidth, InUpscaleHeight, padWidth, padHeight, _maxRenderWidth,
                     _maxRenderHeight);
            _padWarned = true;
        }

        padWidth = std::min(padWidth, _maxRenderWidth);
        padHeight = std::min(padHeight, _maxRenderHeight);
    }

    // Checked first, a missing crop would leave the max size output in the game's
    auto& outputCopy = PadCopy[PadOutput];

    if (outputCopy == nullptr)
        outputCopy = std::make_unique<RC_Dx12>("Pad Copy", Device);

    if (!outputCopy->IsInit())
        return disablePadding("the output");

    struct PadInputDesc
    {
        PadSlot Slot;
        const char* Name;
        std::optional<int32_t> Barrier;
    };

    // XeSS and the FSR 2 backends read the FFX masks
    const PadInputDesc inputs[] = {
        { PadColor, NVSDK_NGX_Parameter_Color, Config::Instance()->ColorResourceBarrier },
        { PadDepth, NVSDK_NGX_Parameter_Depth, Config::Instance()->DepthResourceBarrier },
        { PadMV, NVSDK_NGX_Parameter_MotionVectors, Config::Instance()->MVResourceBarrier },
        { PadMask, NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Mask, Config::Instance()->MaskResourceBarrier },
        { PadReactive, "FSR.reactive", Config::Instance()->MaskResourceBarrier },
        { PadTransparency, "FSR.transparencyAndComposition", Config::Instance()->MaskResourceBarrier },
    };

    for (const auto& input : inputs)
    {
        ID3D12Resource* resource = nullptr;
        if (InParameters->Get(input.Name, &resource) != NVSDK_NGX_Result_Success)
            InParameters->Get(input.Name, (void**) &resource);

        if (resource == nullptr || (input.Slot >= PadMask && MaskInput(resource) == nullptr))
            continue;

        // The FFX inputs pass the reactive mask as the bias mask too
        ID3D12Resource* padded = nullptr;
        for (const auto& [name, game, copy] : OutRestore.Resources)
        {
            if (game == resource)
                padded = copy;
        }

        if (padded == nullptr)
        {
            // The backends' barrier forwarding skips our copies, the game's resource gets it here
            if (input.Barrier.has_value())
            {
                ForwardBarrier(InCommandList, resource, (D3D12_RESOURCE_STATES) input.Barrier.value(),
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }

            // Display resolution motion vectors pad the upscale size to the max one
            padded = input.Slot == PadMV && !LowResMV() ? PadInput(InCommandList, resource, input.Slot, InUpscaleWidth,
                                                                   InUpscaleHeight, DisplayWidth(), DisplayHeight())
                                                        : PadInput(InCommandList, resource, input.Slot, renderWidth,
                                                                   renderHeight, padWidth, padHeight);
        }

        // A missing input would mix padded and unpadded sizes
        if (padded == nullptr)
            return disablePadding(input.Name);

        OutRestore.Resources.emplace_back(input.Name, resource, padded);
        InParameters->Set(input.Name, (void*) padded);
    }

    OutRestore.RenderWidth = renderWidth;
    OutRestore.RenderHeight = renderHeight;
    InParameters->Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, padWidth);
    InParameters->Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, padHeight);

    return true;
}

void IFeature_Dx12::RestorePadding(NVSDK_NGX_Parameter* InParameters, const PadRestore& InRestore)
{
    for (const auto& [name, resource, padded] : InRestore.Resources)
        InParameters->Set(name, (void*) resource);

    if (InRestore.RenderWidth != 0)
    {
        InParameters->Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, InRestore.RenderWidth);
        InParameters->Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, InRestore.RenderHeight);

        // The backend read the padded size, frame generation describes the game's resources with it
        _renderWidth = InRestore.RenderWidth;
        _renderHeight = InRestore.RenderHeight;
    }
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
        FakeHdr = std::make_unique<FakeHdr_Dx12>("FakeHDR", InDevice);

        UpscalerTime = std::make_unique<GpuTime_Dx12>(InDevice);
    }

    return result;
}

void IFeature_Dx12::RunDeferredSharpen(ID3D12GraphicsCommandList* InCommandList,
                                       std::optional<D3D12_RESOURCE_STATES> outputState)
{
    if (!std::exchange(_sharpenDeferred, false) || InCommandList == nullptr || RCAS == nullptr || !RCAS->IsInit())
        return;

    // The output after the upscaler and Neural Rendering: what the caller says it is in, else OutputResourceBarrier
    // when set, else unordered access (the rule of the upscalers and of NR's pass). Given back in that state.
    const auto arrival =
        outputState.value_or((D3D12_RESOURCE_STATES) Config::Instance()->OutputResourceBarrier.value_or(
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS));

    // The buffer the output is read through was made when the frame decided to defer (deferSharpen). It has one mip, so
    // the copy takes the output's first subresource only, not the whole resource.
    const auto copyFirstSubresource = [&](ID3D12Resource* dest, ID3D12Resource* source)
    {
        D3D12_TEXTURE_COPY_LOCATION to {};
        to.pResource = dest;
        to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        to.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION from = to;
        from.pResource = source;
        InCommandList->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    };

    // The state envelope of the upscaler and Neural Rendering passes: the game's root signatures put back afterwards
    D3D12Hooks::SetRootSignatureTracking(false);
    {
        ScopedSkipHeapCapture skip {};

        RCAS->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_COPY_DEST);
        ResourceBarrier(InCommandList, _deferredOutput, arrival, D3D12_RESOURCE_STATE_COPY_SOURCE);
        copyFirstSubresource(RCAS->Buffer(), _deferredOutput);
        ResourceBarrier(InCommandList, _deferredOutput, D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        RCAS->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Motion and depth are back in the game's state (Evaluate undid the backend's forwarded barriers): put the
        // forwarded ones in again for the dispatch
        const auto barrier = [&](ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
        { ResourceBarrier(InCommandList, resource, before, after); };
        ForwardedTransitions::Apply(_deferredTransitions, barrier);

        if (!RCAS->Dispatch(InCommandList, RCAS->Buffer(), _deferredMotion, _deferredRcas, _deferredOutput,
                            _deferredDepth))
            Config::Instance()->RcasEnabled.set_volatile_value(false);

        ForwardedTransitions::Undo(_deferredTransitions, barrier);

        ResourceBarrier(InCommandList, _deferredOutput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, arrival);
    }
    D3D12Hooks::RestoreRoot(InCommandList);
    D3D12Hooks::SetRootSignatureTracking(true);
}

bool IFeature_Dx12::Evaluate(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters)
{
    // The depth finder only runs while the game is not calling an upscaler.
    GenericDepthDx12::NoteUpscalerCall();

    // Frees deferred objects even when presents aren't hooked
    DeferredRelease::Collect();

    _subrectCopied = {};

    // The padding forwards barriers before the backend
    _barrierTransitions.clear();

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

    // Smaller upscale sizes run at the max one, padded inputs and the upscale size cropped from the output
    PadRestore padRestore;
    unsigned int padUpscaleWidth = 0;
    unsigned int padUpscaleHeight = 0;
    const bool padding = _padToMaxUpscaleSize;

    if (padding)
    {
        InParameters->Get("FSR.upscaleSize.width", &padUpscaleWidth);
        InParameters->Get("FSR.upscaleSize.height", &padUpscaleHeight);

        if (CheckPadRecreation(InParameters, padUpscaleWidth, padUpscaleHeight))
            return true;
    }

    const bool padded =
        padding && PadInputs(InCommandList, InParameters, padUpscaleWidth, padUpscaleHeight, padRestore);

    // Recreated for the upscale size, this frame would be stretched
    if (padding && !_padToMaxUpscaleSize)
    {
        RestoreBarriers(InCommandList);
        return true;
    }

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

    // Sharpening after Neural Rendering: left for PostNrSharpen::Run when the caller runs NR's pass next
    // (not with padded inputs or views that start away from (0, 0): those passes crop and place, the deferred run
    // works on the whole output)
    bool deferSharpen = useRcas && PostNrSharpen::allowed && paramMotion != nullptr && paramOutput != nullptr &&
                        !padded && !GetSubrect(SubrectSlot::MV).HasOffset() &&
                        !GetSubrect(SubrectSlot::Depth).HasOffset() && !outputRect.HasOffset() &&
                        Config::Instance()->SharpenAfterNr.value_or_default() &&
                        DlssNr::RunsAfterUpscaleInList(upscaler == Upscaler::DLSSD);

    // The deferred run must be able to go ahead: Neural Rendering's pass stands down when the game's root signatures
    // cannot be put back, and so does this one; the buffer it reads the output through is made now (the output is read
    // through a copy, the shaders read around each pixel). The buffer ends every use as a shader input; a new buffer
    // starts in the state it is given, a kept one keeps the state RCAS tracked for it. A frame that cannot sharpen
    // later sharpens in the pipeline instead.
    if (deferSharpen)
    {
        auto* config = Config::Instance();
        const bool rootsBack = !(config->RestoreComputeSignature.value_or_default() ||
                                 config->RestoreGraphicSignature.value_or_default()) ||
                               D3D12Hooks::CanRestoreRootSignature(InCommandList);

        if (!rootsBack ||
            !RCAS->CreateBufferResource(Device, paramOutput, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
        {
            static bool said = false;
            if (!std::exchange(said, true))
                LOG_INFO("Sharpening after Neural Rendering: this frame cannot run it later ({}); it sharpens in the "
                         "upscaler's pass instead",
                         rootsBack ? "the sharpening buffer could not be made"
                                   : "the game's root signatures cannot be put back");
            deferSharpen = false;
        }
    }

    // The sharpening constants; puts back the sharpness the setup cleared
    auto makeRcasConstants = [&]()
    {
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

        return rcasConstants;
    };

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
    if (useRcas && !deferSharpen)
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

                  RcasConstants rcasConstants = makeRcasConstants();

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

    // Fake HDR: look on the sharpened image, before the F5LUT grade. Works with SDR and linear HDR input.
    // With sharpening deferred to Neural Rendering's pass ([Sharpness] AfterNeuralRendering) the look runs
    // before that sharpening: the deferred run is the last step on the picture, so the order is look, grade,
    // sharpen (without the deferral it is sharpen, look, grade).
    if (FakeHdr != nullptr && !FakeHdrHostedByBridge && Config::Instance()->FakeHdrEnabled.value_or_default())
    {
        // The game's pre-exposure sets the look's white on a linear HDR frame (none with auto exposure)
        float preExposure = 1.0f;
        if (IsHdr() && !AutoExposure())
            InParameters->Get(NVSDK_NGX_Parameter_DLSS_Pre_Exposure, &preExposure);

        auto settings = ClampFakeHdrSettings(Config::Instance()->FakeHdrPower.value_or_default(),
                                             Config::Instance()->FakeHdrRadius1.value_or_default(),
                                             Config::Instance()->FakeHdrRadius2.value_or_default());
        settings.LinearInput = IsHdr();
        if (settings.LinearInput && preExposure > 0.0f)
            settings.LinearWhite = preExposure;

        pipeline.push_back(
            { // Setup
              [&](ID3D12Resource* nextOutput) -> ID3D12Resource*
              {
                  if (FakeHdr->CreateBufferResource(Device, nextOutput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) &&
                      FakeHdr->CanRender())
                  {
                      FakeHdr->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                      return FakeHdr->Buffer();
                  }
                  return nullptr;
              },

              // Dispatch
              [&, settings](ID3D12Resource* input, ID3D12Resource* output) -> bool
              {
                  if (!FakeHdr->CanRender())
                      return true;

                  FakeHdr->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                  if (!FakeHdr->Dispatch(InCommandList, input, output, settings))
                  {
                      Config::Instance()->FakeHdrEnabled.set_volatile_value(false);
                      return false;
                  }
                  return true;
              } });
    }

    // F5LUT: the LUT stack on the upscaler's output, after sharpening (after NR's pass when the sharpening is deferred
    // to it, see PostNrSharpen), while NR is not grading it (F5Lut_Common.h)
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

    bool placeOutput = false;

    if (paramOutput && PlacesOutput(outputRect, !pipeline.empty()) &&
        CheckSubrect(SubrectSlot::Output, outputRect, paramOutput))
    {
        // By value, the lambdas run after this scope
        RC_Dx12* copy = SubrectCopy[(size_t) SubrectSlot::Output].get();

        pipeline.push_back({ // Setup
                             [&, copy](ID3D12Resource* nextOutput) -> ID3D12Resource*
                             {
                                 // Exact, output scaling and RCAS size their work by it
                                 if (!copy->CreateBufferResource(Device, nextOutput, outputRect.Width,
                                                                 outputRect.Height,
                                                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false))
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

    if (padded && paramOutput)
    {
        // By value, the lambdas run after this scope. PadInputs checked it's ready.
        RC_Dx12* copy = PadCopy[PadOutput].get();

        pipeline.push_back({ // Setup
                             [&, copy](ID3D12Resource* nextOutput) -> ID3D12Resource*
                             {
                                 // Exact, output scaling and RCAS size their work by it
                                 if (!copy->CreateBufferResource(Device, nextOutput, DisplayWidth(), DisplayHeight(),
                                                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false))
                                 {
                                     return nullptr;
                                 }

                                 copy->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                                 return copy->Buffer();
                             },

                             // Dispatch
                             [&, copy](ID3D12Resource* input, ID3D12Resource* output) -> bool
                             {
                                 copy->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                                 return copy->Dispatch(InCommandList, input, output, 0, 0, 0, 0, padUpscaleWidth,
                                                       padUpscaleHeight);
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
        SetSubrectBase(InParameters, SubrectSlot::Output, 0, 0);

    if (deferSharpen)
    {
        // As the RCAS setup does: the upscaler's own sharpening off, the value kept for the deferred constants
        _actualSharpness = _sharpness;
        InParameters->Set(NVSDK_NGX_Parameter_Sharpness, 0.0f);
        _sharpness = 0.0f;
    }

    UpscalerTime->Start(InCommandList);

    // Game's real output, our pass buffers track their own state
    std::optional<int32_t> outputBarrier = Config::Instance()->OutputResourceBarrier;
    if (paramOutput && outputBarrier.has_value() && upscaler != Upscaler::DLSS && upscaler != Upscaler::DLSSD)
    {
        ForwardBarrier(InCommandList, paramOutput, (D3D12_RESOURCE_STATES) outputBarrier.value(),
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    auto evalResult = EvaluateInternal(InCommandList, InParameters);

    UpscalerTime->End(InCommandList);

    if (padded)
        RestorePadding(InParameters, padRestore);

    if (placeOutput)
        SetSubrectBase(InParameters, SubrectSlot::Output, outputRect.X, outputRect.Y);

    if (hasSharpness)
        InParameters->Set(NVSDK_NGX_Parameter_Sharpness, originalSharpness);

    if (!evalResult)
    {
        RestoreBarriers(InCommandList);
        return false;
    }

    if (deferSharpen && RCAS->IsInit())
    {
        _deferredRcas = makeRcasConstants();
        _deferredMotion = paramMotion;
        _deferredDepth = paramDepth;
        _deferredOutput = paramOutput;

        // The backend moved the motion and depth into its read state; RestoreBarriers at the end of Evaluate moves them
        // back, so the deferred run needs those transitions again
        _deferredTransitions = ForwardedTransitions::Pick(_barrierTransitions, paramMotion, paramDepth);

        _sharpenDeferred = true;
        PostNrSharpen::pending = this;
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
        detailedGpuTimes.emplace_back(DetailedGpuTime { RCAS->TimedShaderName(), lastRcasTime.value(), true });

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

    if (FakeHdr != nullptr)
    {
        if (auto fakeHdrTime = FakeHdr->ReadGpuTime(commandQueue))
            detailedGpuTimes.emplace_back(DetailedGpuTime { FakeHdr->Name(), fakeHdrTime.value(), false });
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
        FakeHdr.release();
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
    // Its buffer may still be read by command lists in flight
    Util::DelayedDestroy(std::move(FakeHdr));

    // The last copy lists may still read them
    for (auto& copy : SubrectCopy)
    {
        if (copy != nullptr)
            Util::DelayedDestroy(std::move(copy));
    }
}
