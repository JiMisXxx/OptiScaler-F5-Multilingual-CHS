#include "pch.h"

#include "FakeHdr_Dx12.h"

#include "precompile/FakeHdr_Shader.h"

bool FakeHdr_Dx12::CreateBufferResource(ID3D12Device* InDevice, ID3D12Resource* InSource, D3D12_RESOURCE_STATES InState)
{
    auto resourceFlags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    auto oldBuffer = _buffer;
    auto result = Shader_Dx12::CreateBufferResource(InDevice, InSource, InState, &_buffer, resourceFlags);

    if (result && _buffer != oldBuffer)
    {
        _buffer->SetName(L"FakeHDR_Buffer");
        _bufferState = InState;
    }

    return result;
}

void FakeHdr_Dx12::SetBufferState(ID3D12GraphicsCommandList* InCommandList, D3D12_RESOURCE_STATES InState)
{
    return Shader_Dx12::SetBufferState(InCommandList, InState, _buffer, &_bufferState);
}

bool FakeHdr_Dx12::Dispatch(ID3D12GraphicsCommandList* InCmdList, ID3D12Resource* InResource,
                            ID3D12Resource* OutResource, FakeHdrSettings settings, const FakeHdrRegion& region)
{
    if (!_init || _device == nullptr || InCmdList == nullptr || InResource == nullptr || OutResource == nullptr)
        return false;

    LOG_DEBUG("[{0}] Start!", _name);

    ScopedGpuTime_Dx12 scopedGpuTime(GpuTime.get(), InCmdList);

    _counter++;
    _counter = _counter % FAKEHDR_NUM_OF_HEAPS;
    FrameDescriptorHeap& currentHeap = _frameHeaps[_counter];

    CreateShaderResourceView(_device, InResource, currentHeap.GetSrvCPU(0));
    CreateUnorderedAccessView(_device, OutResource, currentHeap.GetUavCPU(0), 0);

    FakeHdrConstants constants {};
    auto outDesc = OutResource->GetDesc();
    // The dispatch covers the look's rectangle: the whole resource, or the view the caller named
    constants.OutputWidth = region.Width != 0 ? region.Width : (uint32_t) outDesc.Width;
    constants.OutputHeight = region.Height != 0 ? region.Height : outDesc.Height;
    constants.OutputOffsetX = region.X;
    constants.OutputOffsetY = region.Y;
    constants.Power = settings.Power;
    constants.Radius1 = settings.Radius1;
    constants.Radius2 = settings.Radius2;
    constants.LinearInput = settings.LinearInput ? 1u : 0u;
    constants.LinearWhite = settings.LinearWhite;

    static bool logged = false;
    if (!logged)
    {
        logged = true;
        LOG_INFO("[{0}] first dispatch: {1}x{2}, Power {3:.2f}, radii {4:.2f}/{5:.2f}", _name, constants.OutputWidth,
                 constants.OutputHeight, constants.Power, constants.Radius1, constants.Radius2);
    }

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

    // The look's rectangle decides the thread grid: threads outside it return in the shader
    UINT dispatchWidth = static_cast<UINT>((constants.OutputWidth + InNumThreadsX - 1) / InNumThreadsX);
    UINT dispatchHeight = (constants.OutputHeight + InNumThreadsY - 1) / InNumThreadsY;
    InCmdList->Dispatch(dispatchWidth, dispatchHeight, 1);

    return true;
}

FakeHdr_Dx12::FakeHdr_Dx12(std::string InName, ID3D12Device* InDevice) : Shader_Dx12(InName, InDevice)
{
    if (InDevice == nullptr)
    {
        LOG_ERROR("InDevice is nullptr!");
        return;
    }

    LOG_DEBUG("{0} start!", _name);

    if (!SetupRootSignature(InDevice, 1, 1, 1))
    {
        LOG_ERROR("Failed to setup root signature");
        return;
    }

    if (!CreateComputePipeline(InDevice, &_pipelineState, fakehdr_cso, sizeof(fakehdr_cso), nullptr))
    {
        LOG_ERROR("[{0}] Failed to create compute pipeline", _name);
        return;
    }

    _init = InitHeaps(InDevice, _frameHeaps, FAKEHDR_NUM_OF_HEAPS);
}

FakeHdr_Dx12::~FakeHdr_Dx12()
{
    if (State::Instance().isShuttingDown)
        return;

    for (int i = 0; i < FAKEHDR_NUM_OF_HEAPS; i++)
        _frameHeaps[i].ReleaseHeaps();

    DeferredRelease::Release(_buffer);
}
