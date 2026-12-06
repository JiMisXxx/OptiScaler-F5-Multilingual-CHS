// Skin softening on Direct3D 12 (the maths, the rules and the reasons are in DlssNr_SkinScatter.h, the kernel in
// precompile/dlssnr_skinscatter.hlsl). Included by DlssNr_Dx12.cpp after the skin mask pass, whose root signature,
// descriptor heaps and constants buffers it shares (one dispatch at a time, in the order the frame records them).

bool DlssNr_Dx12::SkinScatterPipelineReady()
{
    if (_scatterPipeline != nullptr)
        return true;
    if (_scatterPipelineFailed || !SkinMaskPipelineReady() || _skinRootSignature == nullptr)
        return false;

    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc {};
    psoDesc.pRootSignature = _skinRootSignature;
    psoDesc.CS = CD3DX12_SHADER_BYTECODE(dlssnr_skinscatter_cso, sizeof(dlssnr_skinscatter_cso));
    ID3D12PipelineState* pso = nullptr;
    if (FAILED(_device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&pso))) || pso == nullptr)
    {
        _scatterPipelineFailed = true;
        LOG_WARN("DLSS-NR: the skin softening pass could not be built; it stays off");
        return false;
    }
    _scatterPipeline = pso;
    return true;
}

// `picture` is in the non-pixel shader resource state, `mask` too (the state the skin mask rests in), `out` in the
// unordered access state; all three are the caller's. `out` has the picture's format and at least its active size.
bool DlssNr_Dx12::DispatchSkinScatter(ID3D12GraphicsCommandList* cmd, const DlssNrSkinScatter::Constants& constants,
                                      ID3D12Resource* picture, ID3D12Resource* mask, ID3D12Resource* out)
{
    if (cmd == nullptr || picture == nullptr || mask == nullptr || out == nullptr || constants.Width == 0 ||
        constants.Height == 0 || !SkinScatterPipelineReady())
        return false;

    const uint32_t slot = _skinHeapIndex;
    _skinHeapIndex = (_skinHeapIndex + 1) % kSkinHeapCount;
    FrameDescriptorHeap& heap = _skinHeaps[slot];

    // Every slot gets a valid view of something the kernel does not write; the unread ones are never touched
    ID3D12Resource* const srvs[5] = { picture, mask, picture, picture, picture };
    for (uint32_t i = 0; i < 5; ++i)
        CreateShaderResourceView(_device, srvs[i], heap.GetSrvCPU(i));
    CreateUnorderedAccessView(_device, out, heap.GetUavCPU(0), 0);
    CreateUnorderedAccessView(_device, out, heap.GetUavCPU(1), 0);
    if (!CreateConstantsBuffer(_device, _skinConstantBuffers[slot], constants, heap.GetCbvCPU(0)))
        return false;

    ID3D12DescriptorHeap* heaps[] = { heap.GetHeapCSU() };
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(_skinRootSignature);
    cmd->SetPipelineState(_scatterPipeline);
    cmd->SetComputeRootDescriptorTable(0, heap.GetTableGPUStart());
    cmd->Dispatch((constants.Width + 7) / 8, (constants.Height + 7) / 8, 1);
    return true;
}
