#include "pch.h"

#include "RCAS_Dx12.h"

#include <sharpen-bytecode/RCAS_Shader.h>
#include <sharpen-bytecode/da_das_sharpen_Shader.h>
#include <sharpen-bytecode/da_rcas_sharpen_Shader.h>
#include <sharpen-bytecode/baba_neural_sharpen_Shader.h>
#include <sharpen-bytecode/optisharpen_natural_Shader.h>
#include <sharpen-bytecode/optisharpen_crisp_Shader.h>
#include <sharpen-bytecode/optisharpen_natural_fp16_Shader.h>
#include <sharpen-bytecode/optisharpen_crisp_fp16_Shader.h>
#include <sharpen-bytecode/optisharpen_v4s3_Shader.h>
#include <sharpen-bytecode/optisharpen_v4s3_fp16_Shader.h>

#include <Config.h>

bool RCAS_Dx12::DispatchRCAS(ID3D12GraphicsCommandList* InCmdList, ID3D12Resource* InResource,
                             ID3D12Resource* InMotionVectors, RcasConstants InConstants, ID3D12Resource* OutResource,
                             FrameDescriptorHeap& currentHeap)
{
    if (InMotionVectors == nullptr || _device == nullptr)
        return false;

    CreateShaderResourceView(_device, InResource, currentHeap.GetSrvCPU(0));
    CreateShaderResourceView(_device, InMotionVectors, currentHeap.GetSrvCPU(1));
    CreateUnorderedAccessView(_device, OutResource, currentHeap.GetUavCPU(0), 0);

    InternalConstants constants {};

    auto outDesc = OutResource->GetDesc();
    auto mvsDesc = InMotionVectors->GetDesc();

    constants.OutputWidth = (uint32_t) outDesc.Width;
    constants.OutputHeight = outDesc.Height;
    constants.MotionWidth = (uint32_t) mvsDesc.Width;
    constants.MotionHeight = mvsDesc.Height;

    FillMotionConstants(constants, InConstants);

    if (!CreateConstantsBuffer(_device, currentHeap, constants, currentHeap.GetCbvCPU(0)))
    {
        LOG_ERROR("[{0}] Failed to create a constants buffer", _name);
        return false;
    }

    ID3D12DescriptorHeap* heaps[] = { currentHeap.GetHeapCSU() };
    InCmdList->SetDescriptorHeaps(_countof(heaps), heaps);
    InCmdList->SetComputeRootSignature(_rootSignature);
    InCmdList->SetPipelineState(_pipelineState);
    InCmdList->SetComputeRootDescriptorTable(0, currentHeap.GetTableGPUStart());

    auto inDesc = InResource->GetDesc();
    UINT dispatchWidth = static_cast<UINT>((inDesc.Width + InNumThreadsX - 1) / InNumThreadsX);
    UINT dispatchHeight = (inDesc.Height + InNumThreadsY - 1) / InNumThreadsY;
    InCmdList->Dispatch(dispatchWidth, dispatchHeight, 1);

    return true;
}

bool RCAS_Dx12::DispatchDepthAdaptive(ID3D12PipelineState* pipelineState, ID3D12GraphicsCommandList* InCmdList,
                                      ID3D12Resource* InResource, ID3D12Resource* InMotionVectors,
                                      ID3D12Resource* InDepth, RcasConstants InConstants, ID3D12Resource* OutResource,
                                      FrameDescriptorHeap& currentHeap)
{
    if (InDepth == nullptr || pipelineState == nullptr || _device == nullptr)
        return false;

    CreateShaderResourceView(_device, InResource, currentHeap.GetSrvCPU(0));
    CreateShaderResourceView(_device, InMotionVectors, currentHeap.GetSrvCPU(1));
    CreateShaderResourceView(_device, InDepth, currentHeap.GetSrvCPU(2));
    CreateUnorderedAccessView(_device, OutResource, currentHeap.GetUavCPU(0), 0);

    InternalConstantsDA constants {};

    auto outDesc = OutResource->GetDesc();
    auto mvsDesc = InMotionVectors->GetDesc();
    auto depthDesc = InDepth->GetDesc();

    constants.OutputWidth = (uint32_t) outDesc.Width;
    constants.OutputHeight = outDesc.Height;
    constants.MotionWidth = (uint32_t) mvsDesc.Width;
    constants.MotionHeight = mvsDesc.Height;
    constants.DepthWidth = (uint32_t) depthDesc.Width;
    constants.DepthHeight = depthDesc.Height;

    FillMotionConstants(constants, InConstants);

    if (!CreateConstantsBuffer(_device, currentHeap, constants, currentHeap.GetCbvCPU(0)))
    {
        LOG_ERROR("[{0}] Failed to create a constants buffer", _name);
        return false;
    }

    ID3D12DescriptorHeap* heaps[] = { currentHeap.GetHeapCSU() };
    InCmdList->SetDescriptorHeaps(_countof(heaps), heaps);
    InCmdList->SetComputeRootSignature(_rootSignature);
    InCmdList->SetPipelineState(pipelineState);
    InCmdList->SetComputeRootDescriptorTable(0, currentHeap.GetTableGPUStart());

    UINT dispatchWidth = static_cast<UINT>((constants.OutputWidth + InNumThreadsX - 1) / InNumThreadsX);
    UINT dispatchHeight = (constants.OutputHeight + InNumThreadsY - 1) / InNumThreadsY;
    InCmdList->Dispatch(dispatchWidth, dispatchHeight, 1);

    return true;
}

bool RCAS_Dx12::DispatchBaba(ID3D12GraphicsCommandList* InCmdList, ID3D12Resource* InResource,
                             ID3D12Resource* InMotionVectors, RcasConstants InConstants, ID3D12Resource* OutResource,
                             FrameDescriptorHeap& currentHeap)
{
    if (_pipelineStateBaba == nullptr || _device == nullptr)
        return false;

    CreateShaderResourceView(_device, InResource, currentHeap.GetSrvCPU(0));
    CreateShaderResourceView(_device, InMotionVectors, currentHeap.GetSrvCPU(1));
    CreateUnorderedAccessView(_device, OutResource, currentHeap.GetUavCPU(0), 0);

    InternalConstantsBaba constants {};

    auto outDesc = OutResource->GetDesc();
    auto mvsDesc = InMotionVectors->GetDesc();

    constants.OutputWidth = (uint32_t) outDesc.Width;
    constants.OutputHeight = outDesc.Height;
    constants.MotionWidth = (uint32_t) mvsDesc.Width;
    constants.MotionHeight = mvsDesc.Height;

    FillMotionConstants(constants, InConstants);

    if (!CreateConstantsBuffer(_device, currentHeap, constants, currentHeap.GetCbvCPU(0)))
    {
        LOG_ERROR("[{0}] Failed to create a constants buffer", _name);
        return false;
    }

    ID3D12DescriptorHeap* heaps[] = { currentHeap.GetHeapCSU() };
    InCmdList->SetDescriptorHeaps(_countof(heaps), heaps);
    InCmdList->SetComputeRootSignature(_rootSignature);
    InCmdList->SetPipelineState(_pipelineStateBaba);
    InCmdList->SetComputeRootDescriptorTable(0, currentHeap.GetTableGPUStart());

    // 16x16 groups: the shader shares the neighbourhood's luma inside a group
    UINT dispatchWidth = static_cast<UINT>((constants.OutputWidth + 15) / 16);
    UINT dispatchHeight = (constants.OutputHeight + 15) / 16;
    InCmdList->Dispatch(dispatchWidth, dispatchHeight, 1);

    return true;
}

ID3D12PipelineState* RCAS_Dx12::EnsureOptiPipeline(int InVariant)
{
    int variant = std::clamp(InVariant, 0, kOptiVariantCount - 1);
    if (_pipelineStateOpti[variant] != nullptr)
        return _pipelineStateOpti[variant];
    if (_optiPipelineAttempted[variant] || _device == nullptr)
        return nullptr;

    _optiPipelineAttempted[variant] = true;

    const unsigned char* bytecode = optisharpen_natural_cso;
    size_t bytecodeSize = sizeof(optisharpen_natural_cso);
    switch (variant)
    {
    case 0:
        bytecode = optisharpen_natural_cso;
        bytecodeSize = sizeof(optisharpen_natural_cso);
        break;
    case 1:
        bytecode = optisharpen_crisp_cso;
        bytecodeSize = sizeof(optisharpen_crisp_cso);
        break;
    case 2:
        bytecode = optisharpen_natural_fp16_cso;
        bytecodeSize = sizeof(optisharpen_natural_fp16_cso);
        break;
    case 3:
        bytecode = optisharpen_crisp_fp16_cso;
        bytecodeSize = sizeof(optisharpen_crisp_fp16_cso);
        break;
    case 4:
        bytecode = optisharpen_v4s3_cso;
        bytecodeSize = sizeof(optisharpen_v4s3_cso);
        break;
    case 5:
        bytecode = optisharpen_v4s3_fp16_cso;
        bytecodeSize = sizeof(optisharpen_v4s3_fp16_cso);
        break;
    default:
        break;
    }

    LOG_INFO("[{0}] Creating OptiSharpen ({1}) pipeline", _name, OptiVariantName(variant));
    if (!CreateComputePipeline(_device, &_pipelineStateOpti[variant], bytecode, bytecodeSize, nullptr))
    {
        LOG_ERROR("[{0}] Failed to create pipeline for OptiSharpen ({1})", _name, OptiVariantName(variant));
        _pipelineStateOpti[variant] = nullptr;
    }

    return _pipelineStateOpti[variant];
}

bool RCAS_Dx12::DispatchOpti(ID3D12PipelineState* InPipelineState, ID3D12GraphicsCommandList* InCmdList,
                             ID3D12Resource* InResource, ID3D12Resource* InMotionVectors, RcasConstants InConstants,
                             ID3D12Resource* OutResource, FrameDescriptorHeap& currentHeap)
{
    if (InPipelineState == nullptr || _device == nullptr)
        return false;

    CreateShaderResourceView(_device, InResource, currentHeap.GetSrvCPU(0));
    CreateShaderResourceView(_device, InMotionVectors, currentHeap.GetSrvCPU(1));
    CreateUnorderedAccessView(_device, OutResource, currentHeap.GetUavCPU(0), 0);

    InternalConstantsBaba constants {};

    auto outDesc = OutResource->GetDesc();
    auto mvsDesc = InMotionVectors->GetDesc();

    constants.OutputWidth = (uint32_t) outDesc.Width;
    constants.OutputHeight = outDesc.Height;
    constants.MotionWidth = (uint32_t) mvsDesc.Width;
    constants.MotionHeight = mvsDesc.Height;

    FillMotionConstantsOpti(constants, InConstants);

    if (!CreateConstantsBuffer(_device, currentHeap, constants, currentHeap.GetCbvCPU(0)))
    {
        LOG_ERROR("[{0}] Failed to create a constants buffer", _name);
        return false;
    }

    ID3D12DescriptorHeap* heaps[] = { currentHeap.GetHeapCSU() };
    InCmdList->SetDescriptorHeaps(_countof(heaps), heaps);
    InCmdList->SetComputeRootSignature(_rootSignature);
    InCmdList->SetPipelineState(InPipelineState);
    InCmdList->SetComputeRootDescriptorTable(0, currentHeap.GetTableGPUStart());

    UINT dispatchWidth = static_cast<UINT>((constants.OutputWidth + 15) / 16);
    UINT dispatchHeight = (constants.OutputHeight + 15) / 16;
    InCmdList->Dispatch(dispatchWidth, dispatchHeight, 1);

    return true;
}

bool RCAS_Dx12::CreateBufferResource(ID3D12Device* InDevice, ID3D12Resource* InSource, D3D12_RESOURCE_STATES InState)
{
    auto resourceFlags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    auto oldBuffer = _buffer;
    auto result = Shader_Dx12::CreateBufferResource(InDevice, InSource, InState, &_buffer, resourceFlags);

    if (result && _buffer != oldBuffer)
    {
        _buffer->SetName(L"RCAS_DA_Buffer");
        _bufferState = InState;
    }

    return result;
}

void RCAS_Dx12::SetBufferState(ID3D12GraphicsCommandList* InCommandList, D3D12_RESOURCE_STATES InState)
{
    return Shader_Dx12::SetBufferState(InCommandList, InState, _buffer, &_bufferState);
}

bool RCAS_Dx12::Dispatch(ID3D12GraphicsCommandList* InCmdList, ID3D12Resource* InResource,
                         ID3D12Resource* InMotionVectors, RcasConstants InConstants, ID3D12Resource* OutResource,
                         ID3D12Resource* InDepth)
{
    if (!_init || _device == nullptr || InCmdList == nullptr || InResource == nullptr || OutResource == nullptr ||
        InMotionVectors == nullptr)
        return false;

    LOG_DEBUG("[{0}] Start!", _name);

    ScopedGpuTime_Dx12 scopedGpuTime(GpuTime.get(), InCmdList);

    _counter++;
    _counter = _counter % RCAS_NUM_OF_HEAPS;
    FrameDescriptorHeap& currentHeap = _frameHeaps[_counter];

    auto sharpnessShader = Config::Instance()->SharpnessShader.value_or_default();

    // Depth aware shaders fall back to plain RCAS without depth
    if (InDepth == nullptr &&
        (sharpnessShader == SharpenShader::LocalContrastDepthAware || sharpnessShader == SharpenShader::DepthAware))
        sharpnessShader = SharpenShader::RCAS;

    // Neural (BaBa) uses RCAS when its pipeline could not be made
    if (sharpnessShader == SharpenShader::BabaNeural && _pipelineStateBaba == nullptr)
    {
        if (!_babaFallbackLogged)
        {
            LOG_WARN("[{0}] Neural (BaBa) sharpening is not available, using RCAS", _name);
            _babaFallbackLogged = true;
        }

        sharpnessShader = SharpenShader::RCAS;
    }

    if (ShouldSkipNoOpSharpen(sharpnessShader, InConstants, InResource == OutResource))
        return true;

    ID3D12PipelineState* optiPipeline = nullptr;
    if (sharpnessShader == SharpenShader::OptiSharpen)
    {
        int variant = std::clamp(Config::Instance()->OptiSharpenModel.value_or_default(), 0, kOptiVariantCount - 1);
        optiPipeline = EnsureOptiPipeline(variant);
        if (optiPipeline == nullptr)
        {
            int fb = OptiFp32FallbackVariant(variant);
            if (fb >= 0)
                optiPipeline = EnsureOptiPipeline(fb);
        }
        if (optiPipeline == nullptr)
        {
            if (!_optiFallbackLogged)
            {
                LOG_WARN("[{0}] OptiSharpen is not available, using RCAS", _name);
                _optiFallbackLogged = true;
            }
            sharpnessShader = SharpenShader::RCAS;
        }
    }

    SetTimedShader(sharpnessShader);

    if (sharpnessShader == SharpenShader::OptiSharpen)
    {
        return DispatchOpti(optiPipeline, InCmdList, InResource, InMotionVectors, InConstants, OutResource,
                            currentHeap);
    }
    else if (sharpnessShader == SharpenShader::BabaNeural)
    {
        return DispatchBaba(InCmdList, InResource, InMotionVectors, InConstants, OutResource, currentHeap);
    }
    else if (sharpnessShader == SharpenShader::LocalContrastDepthAware)
    {
        return DispatchDepthAdaptive(_pipelineStateDASDA, InCmdList, InResource, InMotionVectors, InDepth, InConstants,
                                     OutResource, currentHeap);
    }
    else if (sharpnessShader == SharpenShader::DepthAware)
    {
        return DispatchDepthAdaptive(_pipelineStateDA, InCmdList, InResource, InMotionVectors, InDepth, InConstants,
                                     OutResource, currentHeap);
    }
    else if (sharpnessShader == SharpenShader::RCAS)
    {
        return DispatchRCAS(InCmdList, InResource, InMotionVectors, InConstants, OutResource, currentHeap);
    }
    else
    {
        return false;
    }
}

RCAS_Dx12::RCAS_Dx12(std::string InName, ID3D12Device* InDevice) : Shader_Dx12(InName, InDevice)
{
    if (InDevice == nullptr)
    {
        LOG_ERROR("InDevice is nullptr!");
        return;
    }

    LOG_DEBUG("{0} start!", _name);

    if (!SetupRootSignature(InDevice, 3, 1, 1))
    {
        LOG_ERROR("Failed to setup root signature");
        return;
    }

    if (!CreateComputePipeline(InDevice, &_pipelineState, rcas_cso, sizeof(rcas_cso), rcasCode.c_str()))
    {
        LOG_ERROR("[{0}] Failed to create compute pipeline", _name);
        return;
    }

    if (!CreateComputePipeline(InDevice, &_pipelineStateDA, da_rcas_sharpen_cso, sizeof(da_rcas_sharpen_cso),
                               daRcasSharpenCode.c_str()))
    {
        LOG_ERROR("[{0}] Failed to create compute pipeline DA", _name);
        return;
    }

    if (!CreateComputePipeline(InDevice, &_pipelineStateDASDA, da_das_sharpen_cso, sizeof(da_das_sharpen_cso),
                               dasDASharpenCode.c_str()))
    {
        LOG_ERROR("[{0}] Failed to create compute pipeline DAS DA", _name);
        return;
    }

    // Not fatal: Neural (BaBa) falls back to RCAS without it
    if (!CreateComputePipeline(InDevice, &_pipelineStateBaba, baba_neural_sharpen_cso, sizeof(baba_neural_sharpen_cso),
                               nullptr))
    {
        LOG_ERROR("[{0}] Failed to create compute pipeline Neural (BaBa), RCAS will be used instead", _name);
        _pipelineStateBaba = nullptr;
    }

    _init = InitHeaps(InDevice, _frameHeaps, RCAS_NUM_OF_HEAPS);
}

RCAS_Dx12::~RCAS_Dx12()
{
    if (State::Instance().isShuttingDown)
        return;

    DeferredRelease::Release(_pipelineStateDA);
    DeferredRelease::Release(_pipelineStateDASDA);
    DeferredRelease::Release(_pipelineStateBaba);
    for (int i = 0; i < kOptiVariantCount; i++)
        DeferredRelease::Release(_pipelineStateOpti[i]);

    for (int i = 0; i < RCAS_NUM_OF_HEAPS; i++)
    {
        _frameHeaps[i].ReleaseHeaps();
    }

    DeferredRelease::Release(_buffer);
}
