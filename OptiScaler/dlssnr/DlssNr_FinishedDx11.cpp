#include "pch.h"

#include "DlssNr_FinishedDx11.h"

#include <Config.h>
#include <State.h>
#include <dlssnr/DlssNrFeature_Dx12.h>
#include <dlssnr/DlssNr_FinishedDx11Rules.h>
#include <native/VkPresentBridge.h>
#include <upscalers/IFeature_Dx11.h>
#include <upscalers/IFeature_Dx11wDx12.h>
#include <with_dx12/dx11_with_dx12.h>
#include <with_dx12/with_dx12.h>

#include <wrl/client.h>

// The D3D11 half of the capture: the game's depth and motion reach the paired D3D12 device through
// with_dx12/dx11_with_dx12.h's cache (the w/Dx12 bridge fills it at its evaluate; for a native D3D11 backend it is
// filled here, as inputs/FG/Upscaler_Inputs_Dx11wDx12.cpp does for frame generation), then the D3D12 half
// (shaders/dlssnr/DlssNr_FinishedDx11.inl) copies them into its ring on the same queue.

namespace
{
using Microsoft::WRL::ComPtr;

ID3D11Resource* NgxD3D11Resource(NVSDK_NGX_Parameter* params, const char* name)
{
    ID3D11Resource* resource = nullptr;

    if (params->Get(name, &resource) != NVSDK_NGX_Result_Success)
        params->Get(name, (void**) &resource);

    return resource;
}

// The depth transfer the cache may run (a D24S8 or D32S8 depth without NT handles) binds a compute shader, read view 0
// and write view 0 on the game's context: they are put back as they were. The w/Dx12 bridge keeps its own copy of that
// state.
struct ComputeStateBackup
{
    ID3D11DeviceContext* context;
    ComPtr<ID3D11ComputeShader> shader;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;

    explicit ComputeStateBackup(ID3D11DeviceContext* c) : context(c)
    {
        context->CSGetShader(&shader, nullptr, nullptr);
        context->CSGetShaderResources(0, 1, &srv);
        context->CSGetUnorderedAccessViews(0, 1, &uav);
    }

    ~ComputeStateBackup()
    {
        context->CSSetShader(shader.Get(), nullptr, 0);
        ID3D11ShaderResourceView* srvs[] = { srv.Get() };
        context->CSSetShaderResources(0, 1, srvs);
        ID3D11UnorderedAccessView* uavs[] = { uav.Get() };
        context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    }
};
} // namespace

namespace DlssNr::FinishedDx11
{

void OnEvaluate(ID3D11Device* device, ID3D11DeviceContext* context, NVSDK_NGX_Parameter* params, IFeature_Dx11* feature,
                bool ran)
{
    auto& cfg = *Config::Instance();

    if (!cfg.DlssNrFinishedPicture.value_or_default() || !cfg.DlssNrEnabled.value_or_default())
        return;

    if (device == nullptr || context == nullptr || params == nullptr || feature == nullptr || !ran)
        return;

    const auto& state = State::Instance();
    const bool beforeSr = cfg.DlssNrRunBeforeSr.value_or_default() || cfg.DlssNrDeferredDlss.value_or_default();

    // OptiScaler's frame generation on a D3D11 game (Dx11wDx12SC) runs it at its present, before frame generation;
    // only another bridge refuses
    const bool otherBridge = state.swapchainInteropApi != SwapchainInteropApi::None &&
                             state.swapchainInteropApi != SwapchainInteropApi::Dx11wDx12;

    if (const char* refusal = FinishedDx11Rules::CaptureRefusal(otherBridge, beforeSr, VkPresentBridge::DxvkGame()))
    {
        FinishedPictureNote(refusal);
        return;
    }

    ID3D11Resource* depth11 = NgxD3D11Resource(params, NVSDK_NGX_Parameter_Depth);
    ID3D11Resource* motion11 = NgxD3D11Resource(params, NVSDK_NGX_Parameter_MotionVectors);
    ID3D11Resource* output11 = NgxD3D11Resource(params, NVSDK_NGX_Parameter_Output);
    ComPtr<ID3D11Texture2D> output;

    if (motion11 == nullptr || output11 == nullptr || FAILED(output11->QueryInterface(IID_PPV_ARGS(&output))))
    {
        FinishedPictureNote("Waiting for the game's movement data.");
        return;
    }

    using Mask = Dx11WithDx12::ResourceMask;
    const Mask wanted = depth11 != nullptr ? Mask::Mv | Mask::Depth : Mask::Mv;

    if (feature->IsWithDx12())
    {
        // The bridge shared every input for this call already (IFeature_Dx11wDx12::ProcessDx11Textures). A prepare that
        // failed this call leaves the last good frame id behind while the cache's id (set at the start of every
        // prepare) moved on: then the shared copies are another frame's, or half of this one.
        if (Dx11WithDx12::GetUpscalerResourceCache().frameId != Dx11WithDx12::GetLastPreparedUpscalerFrameId() ||
            !Dx11WithDx12::HasPreparedUpscalerResources(Mask::Mv))
        {
            FinishedPictureNote("Waiting for the game's movement data.");
            return;
        }
    }
    else
    {
        if (!WithDx12::PrepareD3D12ForD3D11(device, D3D_FEATURE_LEVEL_11_0))
        {
            FinishedPictureNote("Finished Picture could not make the D3D12 device paired with this D3D11 device.");
            return;
        }

        Dx11WithDx12::Init(device, context);

        ComputeStateBackup backup(context);
        const auto prepared = Dx11WithDx12::PrepareUpscalerResources(
            params, wanted, Dx11WithDx12::GetUpscalerFrameIndex(), Dx11WithDx12::NextUpscalerFrameId(),
            cfg.DontUseNTShared.value_or_default(), false, true);

        if (!prepared.Success)
        {
            static bool logged = false;
            if (!logged)
            {
                logged = true;
                LOG_WARN("DLSS-NR finished picture (D3D11 game): sharing the game's depth and motion failed");
            }

            FinishedPictureNote("The game's depth and motion could not be shared with the D3D12 device.");
            return;
        }
    }

    auto& cache = Dx11WithDx12::GetUpscalerResourceCache();
    ID3D12Resource* depth12 = depth11 != nullptr && Dx11WithDx12::HasPreparedUpscalerResources(Mask::Depth)
                                  ? cache.Depth.Dx12Resource
                                  : nullptr;
    ID3D12Resource* motion12 = cache.Mv.Dx12Resource;

    D3D11_TEXTURE2D_DESC outputDesc {};
    output->GetDesc(&outputDesc);

    FinishedGameFrame frame;
    unsigned reset = 0;
    params->Get(NVSDK_NGX_Parameter_Reset, &reset);
    frame.reset = reset != 0;
    frame.depthInverted = feature->DepthInverted();
    frame.mvLowRes = feature->LowResMV();
    frame.rayReconstruction = feature->GetUpscalerType() == Upscaler::DLSSD;
    // The size the game asks DLSS for, as on D3D12 (an output texture can be larger than the picture); the texture's
    // size when it does not say
    params->Get(NVSDK_NGX_Parameter_OutWidth, &frame.outputWidth);
    params->Get(NVSDK_NGX_Parameter_OutHeight, &frame.outputHeight);

    if (frame.outputWidth == 0 || frame.outputHeight == 0)
    {
        frame.outputWidth = outputDesc.Width;
        frame.outputHeight = outputDesc.Height;
    }
    params->Get(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, &frame.renderWidth);
    params->Get(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, &frame.renderHeight);
    params->Get(NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X, &frame.depthBaseX);
    params->Get(NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y, &frame.depthBaseY);
    params->Get(NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_X, &frame.motionBaseX);
    params->Get(NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_Y, &frame.motionBaseY);

    // On the w/Dx12 path the shared depth and motion are crops that start at (0, 0), whatever base the game gave
    if (feature->IsWithDx12())
    {
        if (auto* bridge = dynamic_cast<IFeature_Dx11wDx12*>(feature); bridge != nullptr)
        {
            if (bridge->SubrectCropped(SubrectSlot::Depth))
                frame.depthBaseX = frame.depthBaseY = 0;

            if (bridge->SubrectCropped(SubrectSlot::MV))
                frame.motionBaseX = frame.motionBaseY = 0;
        }
    }

    params->Get(NVSDK_NGX_Parameter_MV_Scale_X, &frame.mvScaleX);
    params->Get(NVSDK_NGX_Parameter_MV_Scale_Y, &frame.mvScaleY);
    frame.captureEpoch = state.frameCount;

    ID3D12CommandQueue* queue = WithDx12::GetD3D12CommandQueue();

    if (!CaptureFinishedDx11(queue, depth12, motion12, frame))
        return;

    // The next frame's D3D11 copies into the shared textures wait (on the GPU) until the copies above have read them
    Dx11WithDx12::SyncDx12ToDx11();

    static bool loggedFirst = false;
    if (!loggedFirst)
    {
        loggedFirst = true;
        LOG_INFO("DLSS-NR finished picture (D3D11 game): the game's guides are taken at its upscaler call ({}, {}, "
                 "output {}x{}, depth {})",
                 feature->Name(), feature->IsWithDx12() ? "w/Dx12" : "native D3D11", frame.outputWidth,
                 frame.outputHeight, depth12 != nullptr ? "yes" : "no");
    }
}

} // namespace DlssNr::FinishedDx11
