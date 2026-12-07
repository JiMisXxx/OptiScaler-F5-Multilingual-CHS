// The per-region look on Direct3D 12: the control texture handed to the model as DLSSNR.ControlMask (the maths, the
// reasons and the one-frame lag are in DlssNr_RegionLook.h, the kernel in precompile/dlssnr_controlmask.hlsl). Included
// by DlssNr_Dx12.cpp after DlssNr_SkinMask.inl (it reads the held mask through SkinMaskForStyle).
//
// Per Neural Rendering call that runs the model:
//  - before the model, RegionLookPrepare writes the texture from the held skin mask (the one the call before made; flat
//    at the Rest values when there is none) on the same list, and leaves it at rest as a shader resource;
//  - the forwarder is handed the texture before each evaluate (dlssnr_call_set_control_mask) and takes it back when the
//    look is off, so a texture of ours never outlives its use as a stale pointer in the shared parameter block.
// The texture is one resource rewritten every call, in order with the model's reads on the same queue like the other
// scratch textures here; a resize parks the old one (ParkNrResource) until the GPU is done with it.

namespace
{
struct RegionFrame
{
    DlssNr_Dx12* pass = nullptr;
    ID3D12GraphicsCommandList* cmd = nullptr;
    ID3D12Device* device = nullptr;
    unsigned int source = 0;               // [DlssNr] SkinMaskSource, clamped
    unsigned int width = 0, height = 0;    // the model's picture = the texture's size
    // Compress screen edges: the model's picture is the packed one, the held mask is on the native screen
    const DlssNr::Spatial::Layout* packed = nullptr;
    DlssNrRegionLook::Ratios ratios;
};

void RegionLookNoteWhy(DlssNrRegionLook::Why why)
{
    DlssNrRegionLook::gStatusWhy = (uint32_t) why;
    static std::atomic<int> lastWhy { -1 };
    const int before = lastWhy.exchange((int) why, std::memory_order_relaxed);
    if (before == (int) why)
        return;
    // Off with nothing asked for is the normal case and says nothing
    if (why == DlssNrRegionLook::Why::Off && before < 0)
        return;
    LOG_INFO("DLSS-NR per-region look: {}", DlssNrRegionLook::WhyText(why));
}

// The texture (made again when the model's picture changes size) and the 1x1 stand-in for "no held mask"
bool RegionLookEnsureTextures(ID3D12Device* device, unsigned int width, unsigned int height)
{
    if (g_nr.regionTexture != nullptr && (g_nr.regionTexture->GetDesc().Width != width ||
                                          g_nr.regionTexture->GetDesc().Height != height))
        ParkNrResource(g_nr.regionTexture);
    if (g_nr.regionTexture == nullptr)
    {
        g_nr.regionTexture = CreateScratch(device, DXGI_FORMAT_R8G8B8A8_UNORM, width, height);
        g_nr.regionState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }
    if (g_nr.regionDummy == nullptr)
    {
        g_nr.regionDummy = CreateScratch(device, DXGI_FORMAT_R32_FLOAT, 1, 1);
        g_nr.regionDummyState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }
    return g_nr.regionTexture != nullptr && g_nr.regionDummy != nullptr;
}

// The texture for this call's model, at rest as a shader resource, or null when it could not be made
ID3D12Resource* RegionLookPrepare(const RegionFrame& f)
{
    if (f.pass == nullptr || f.cmd == nullptr || f.device == nullptr || f.width == 0 || f.height == 0)
        return nullptr;

    // What the gap limit left, for the menu (cheap, every call)
    DlssNrRegionLook::gStatusValues[0] = f.ratios.toneSkinValue;
    DlssNrRegionLook::gStatusValues[1] = f.ratios.toneRestValue;
    DlssNrRegionLook::gStatusValues[2] = f.ratios.structureSkinValue;
    DlssNrRegionLook::gStatusValues[3] = f.ratios.structureRestValue;
    DlssNrRegionLook::gStatusLimited = f.ratios.limited;

    try
    {
        if (!RegionLookEnsureTextures(f.device, f.width, f.height) || !f.pass->SkinMaskReady())
            return nullptr;

        // The mask of the call before (age 2 now), or none: SkinMaskForStyle is the same rule "Faces only" reads by
        ID3D12Resource* const held = SkinMaskForStyle(f.source);

        DlssNrRegionLook::Constants c {};
        c.Width = f.width;
        c.Height = f.height;
        if (held != nullptr)
        {
            c.HasMask = 1u;
            c.MaskW = (uint32_t) held->GetDesc().Width;
            c.MaskH = held->GetDesc().Height;
        }
        c.ToneRest = f.ratios.toneRest;
        c.ToneSkin = f.ratios.toneSkin;
        c.StructureRest = f.ratios.structureRest;
        c.StructureSkin = f.ratios.structureSkin;
        if (f.packed != nullptr)
            DlssNrSkinMask::SetWarp(c, pw::MakeShaderConstants(f.packed->warp));

        ID3D12Resource* const tex = g_nr.regionTexture;
        Barrier(f.cmd, tex, g_nr.regionState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        g_nr.regionState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        Barrier(f.cmd, g_nr.regionDummy, g_nr.regionDummyState, kSkinRest);
        g_nr.regionDummyState = kSkinRest;

        const bool ok = f.pass->DispatchControlMask(f.cmd, c, held, g_nr.regionDummy, tex);

        // Back to rest whatever happened, so the next call finds the state it expects
        Barrier(f.cmd, tex, g_nr.regionState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        g_nr.regionState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        if (!ok)
            return nullptr;

        // One line per model feature (and when the held mask comes or goes), so a game log proves what was handed over
        static void* loggedFeature = nullptr;
        static ID3D12Resource* loggedTexture = nullptr;
        static int loggedHeld = -1;
        if (loggedFeature != g_nr.feature || loggedTexture != tex || loggedHeld != (held != nullptr ? 1 : 0))
        {
            loggedFeature = g_nr.feature;
            loggedTexture = tex;
            loggedHeld = held != nullptr ? 1 : 0;
            LOG_INFO("DLSS-NR per-region look: DLSSNR.ControlMask = {}x{} R8G8B8A8_UNORM, resource {:p}, GPU address "
                     "0x{:X}; model created at tone (what reached the runtime; whether it honours > 2 is untested) {} structure {} skin -1 (mode B); held skin mask {}; G tone {:.3f} "
                     "(rest) .. {:.3f} (skin), B structure {:.3f} (rest) .. {:.3f} (skin); values after the skin / rest gap limit "
                     "(gap limit {}): tone rest {:.3f} skin {:.3f}, structure rest {:.3f} skin {:.3f}",
                     f.width, f.height, (void*) tex, (unsigned long long) tex->GetGPUVirtualAddress(),
                     DlssNrRegionLook::kCap, DlssNrRegionLook::kCap,
                     held != nullptr ? "used" : "none (flat at the Rest values)", f.ratios.toneRest,
                     f.ratios.toneSkin, f.ratios.structureRest, f.ratios.structureSkin,
                     f.ratios.limited ? "changed them" : "left them", f.ratios.toneRestValue, f.ratios.toneSkinValue,
                     f.ratios.structureRestValue, f.ratios.structureSkinValue);
        }
        return tex;
    }
    catch (...)
    {
        return nullptr;
    }
}
} // namespace

bool DlssNr_Dx12::ControlMaskPipelineReady()
{
    if (_controlPipeline != nullptr)
        return true;
    if (_controlPipelineFailed || !SkinMaskPipelineReady() || _skinRootSignature == nullptr)
        return false;

    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc {};
    psoDesc.pRootSignature = _skinRootSignature;
    psoDesc.CS = CD3DX12_SHADER_BYTECODE(dlssnr_controlmask_cso, sizeof(dlssnr_controlmask_cso));
    ID3D12PipelineState* pso = nullptr;
    if (FAILED(_device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&pso))) || pso == nullptr)
    {
        _controlPipelineFailed = true;
        LOG_WARN("DLSS-NR: the control texture pass could not be built; the per-region look is off");
        return false;
    }
    _controlPipeline = pso;
    return true;
}

bool DlssNr_Dx12::DispatchControlMask(ID3D12GraphicsCommandList* cmd, const DlssNrRegionLook::Constants& constants,
                                      ID3D12Resource* heldMask, ID3D12Resource* dummyMask, ID3D12Resource* out)
{
    if (cmd == nullptr || out == nullptr || dummyMask == nullptr || constants.Width == 0 || constants.Height == 0 ||
        !ControlMaskPipelineReady())
        return false;

    const uint32_t slot = _skinHeapIndex;
    _skinHeapIndex = (_skinHeapIndex + 1) % kSkinHeapCount;
    FrameDescriptorHeap& heap = _skinHeaps[slot];

    // Every slot gets a valid view of something the kernel does not write: the held mask (or the stand-in) at t3, the
    // stand-in elsewhere; the output at u1 (u0 is the same texture, never touched)
    ID3D12Resource* const mask = heldMask != nullptr ? heldMask : dummyMask;
    D3D12_SHADER_RESOURCE_VIEW_DESC buffer {};
    buffer.Format = DXGI_FORMAT_R32_FLOAT;
    buffer.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    buffer.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    buffer.Buffer.NumElements = 1;
    _device->CreateShaderResourceView(nullptr, &buffer, heap.GetSrvCPU(0));
    for (uint32_t i = 0; i < 4; ++i)
        CreateShaderResourceView(_device, i == 2 ? mask : dummyMask, heap.GetSrvCPU(1 + i));
    CreateUnorderedAccessView(_device, out, heap.GetUavCPU(0), 0);
    CreateUnorderedAccessView(_device, out, heap.GetUavCPU(1), 0);
    if (!CreateConstantsBuffer(_device, _skinConstantBuffers[slot], constants, heap.GetCbvCPU(0)))
        return false;

    ID3D12DescriptorHeap* heaps[] = { heap.GetHeapCSU() };
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(_skinRootSignature);
    cmd->SetPipelineState(_controlPipeline);
    cmd->SetComputeRootDescriptorTable(0, heap.GetTableGPUStart());
    cmd->Dispatch((constants.Width + 7) / 8, (constants.Height + 7) / 8, 1);
    return true;
}
