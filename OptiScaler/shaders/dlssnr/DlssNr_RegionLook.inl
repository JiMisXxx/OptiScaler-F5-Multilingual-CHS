// The per-region look on Direct3D 12: the control texture handed to the model as DLSSNR.ControlMask (the maths, the
// reasons and the one-frame lag are in DlssNr_RegionLook.h, the kernel in precompile/dlssnr_controlmask.hlsl). Included
// by DlssNr_Dx12.cpp after DlssNr_SkinMask.inl (it reads the held mask through SkinMaskForStyle).
//
// Where the look is decided (before the model is built), RegionLookEnsureResources makes the textures (one per different
// look, see DlssNrRegionLook::MakePlan) and the pass's pipeline, so a model is never built at the cap for a texture that
// cannot exist: a failure turns the look off instead.
//
// Per Neural Rendering call that runs the model:
//  - before the first pass, RegionLookPrepare writes every texture from the held skin mask (the one the call before made;
//    flat at the Rest values when there is none) on the same list, and leaves them at rest as shader resources. They are
//    all written before the first evaluate and not touched between the passes;
//  - the forwarder is handed a pass's texture before that pass's evaluate (dlssnr_call_set_control_mask), null for a pass
//    that does not follow the regions, and takes it back when the look is off, so a texture of ours never outlives its use
//    as a stale pointer in the shared parameter block.
// The textures are rewritten every call, in order with the model's reads on the same queue like the other scratch
// textures here; a resize or a texture no longer needed parks the old one (ParkNrResource) until the GPU is done with it.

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
    const DlssNrRegionLook::Plan* plan = nullptr; // the textures to write (their ratios) and which pass uses which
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
    LOG_INFO("DLSS-NR per-region look: {}",
             DlssNrRegionLook::WhyText(why, Config::Instance()->DlssNrModelSkinMask.value_or_default()));
}

// The textures (one per different look; made again when the model's picture changes size, the ones no longer needed are
// parked) and the 1x1 stand-in for "no held mask". False = something could not be made.
bool RegionLookEnsureTextures(ID3D12Device* device, unsigned int width, unsigned int height, unsigned int count)
{
    bool ok = true;
    for (unsigned int i = 0; i < DlssNrRegionLook::kMaxTextures; ++i)
    {
        ID3D12Resource*& tex = g_nr.regionTexture[i];
        if (i >= count)
        {
            ParkNrResource(tex);
            g_nr.regionState[i] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            continue;
        }
        if (tex != nullptr && (tex->GetDesc().Width != width || tex->GetDesc().Height != height))
            ParkNrResource(tex);
        if (tex == nullptr)
        {
            tex = CreateScratch(device, DXGI_FORMAT_R8G8B8A8_UNORM, width, height);
            g_nr.regionState[i] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
        ok = ok && tex != nullptr;
    }
    if (g_nr.regionDummy == nullptr)
    {
        g_nr.regionDummy = CreateScratch(device, DXGI_FORMAT_R32_FLOAT, 1, 1);
        g_nr.regionDummyState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }
    return ok && g_nr.regionDummy != nullptr;
}

// What the look needs before a model is built for it: the pass's pipeline and every texture of the plan. Called where the
// look is decided, so a failure turns the look off before any model is made at the cap (a model built at the cap that
// runs without its texture would show tone and structure 3 everywhere).
bool RegionLookEnsureResources(DlssNr_Dx12* pass, ID3D12Device* device, unsigned int width, unsigned int height,
                               unsigned int count)
{
    if (pass == nullptr || device == nullptr || width == 0 || height == 0 || count == 0)
        return false;
    try
    {
        return pass->ControlMaskReady() && RegionLookEnsureTextures(device, width, height, count);
    }
    catch (...)
    {
        return false;
    }
}

// The look is off: nothing of it is kept (parked until the GPU is done, like every resource here)
void RegionLookRelease()
{
    for (unsigned int i = 0; i < DlssNrRegionLook::kMaxTextures; ++i)
    {
        ParkNrResource(g_nr.regionTexture[i]);
        g_nr.regionState[i] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }
    ParkNrResource(g_nr.regionDummy);
    g_nr.regionDummyState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
}

// Writes every texture of the plan for this call's model(s), all at rest as shader resources when it returns true. False
// when one could not be written: the caller must not run the model this frame (it is built at the cap).
bool RegionLookPrepare(const RegionFrame& f)
{
    if (f.pass == nullptr || f.cmd == nullptr || f.device == nullptr || f.width == 0 || f.height == 0 ||
        f.plan == nullptr || f.plan->textureCount == 0 || f.plan->textureCount > DlssNrRegionLook::kMaxTextures)
        return false;
    const DlssNrRegionLook::Plan& plan = *f.plan;

    // What the gap limit left on the first following pass, for the menu (cheap, every call)
    DlssNrRegionLook::gStatusValues[0] = plan.textures[0].toneSkinValue;
    DlssNrRegionLook::gStatusValues[1] = plan.textures[0].toneRestValue;
    DlssNrRegionLook::gStatusValues[2] = plan.textures[0].structureSkinValue;
    DlssNrRegionLook::gStatusValues[3] = plan.textures[0].structureRestValue;
    DlssNrRegionLook::gStatusLimited = plan.textures[0].limited;

    try
    {
        if (!f.pass->SkinMaskReady() || g_nr.regionDummy == nullptr)
            return false;
        for (unsigned int i = 0; i < plan.textureCount; ++i)
        {
            ID3D12Resource* const tex = g_nr.regionTexture[i];
            if (tex == nullptr || tex->GetDesc().Width != f.width || tex->GetDesc().Height != f.height)
                return false;
        }

        // The mask of the call before (age 2 now), or none: SkinMaskForStyle is the same rule "Faces only" reads by
        ID3D12Resource* const held = SkinMaskForStyle(f.source);

        Barrier(f.cmd, g_nr.regionDummy, g_nr.regionDummyState, kSkinRest);
        g_nr.regionDummyState = kSkinRest;

        bool ok = true;
        for (unsigned int i = 0; i < plan.textureCount; ++i)
        {
            const DlssNrRegionLook::Ratios& ratios = plan.textures[i];
            ID3D12Resource* const tex = g_nr.regionTexture[i];

            DlssNrRegionLook::Constants c {};
            c.Width = f.width;
            c.Height = f.height;
            if (held != nullptr)
            {
                c.HasMask = 1u;
                c.MaskW = (uint32_t) held->GetDesc().Width;
                c.MaskH = held->GetDesc().Height;
            }
            c.ToneRest = ratios.toneRest;
            c.ToneSkin = ratios.toneSkin;
            c.StructureRest = ratios.structureRest;
            c.StructureSkin = ratios.structureSkin;
            if (f.packed != nullptr)
                DlssNrSkinMask::SetWarp(c, pw::MakeShaderConstants(f.packed->warp));

            Barrier(f.cmd, tex, g_nr.regionState[i], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            g_nr.regionState[i] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

            // Back to rest whatever happened, so the next call finds the state it expects
            if (ok)
                ok = f.pass->DispatchControlMask(f.cmd, c, held, g_nr.regionDummy, tex);
            Barrier(f.cmd, tex, g_nr.regionState[i], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            g_nr.regionState[i] = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        }
        if (!ok)
            return false;

        // One line per texture and model feature (and when the held mask comes or goes, or the passes change), so a game
        // log proves what was handed over
        static void* loggedFeature = nullptr;
        static ID3D12Resource* loggedTexture[DlssNrRegionLook::kMaxTextures] = {};
        static std::string loggedPasses[DlssNrRegionLook::kMaxTextures];
        static int loggedHeld = -1;
        bool changed = loggedFeature != g_nr.feature || loggedHeld != (held != nullptr ? 1 : 0);
        for (unsigned int i = 0; i < DlssNrRegionLook::kMaxTextures; ++i)
        {
            const std::string passes = i < plan.textureCount ? DlssNrRegionLook::PassesText(plan, i) : std::string();
            ID3D12Resource* const tex = i < plan.textureCount ? g_nr.regionTexture[i] : nullptr;
            changed = changed || loggedTexture[i] != tex || loggedPasses[i] != passes;
            loggedTexture[i] = tex;
            loggedPasses[i] = passes;
        }
        loggedFeature = g_nr.feature;
        loggedHeld = held != nullptr ? 1 : 0;
        if (changed)
        {
            for (unsigned int i = 0; i < plan.textureCount; ++i)
            {
                const DlssNrRegionLook::Ratios& ratios = plan.textures[i];
                ID3D12Resource* const tex = g_nr.regionTexture[i];
                LOG_INFO("DLSS-NR per-region look: DLSSNR.ControlMask {} of {} for {} = {}x{} R8G8B8A8_UNORM, resource {:p}, "
                         "GPU address 0x{:X}; model created at tone (what reached the runtime; whether it honours > 2 is "
                         "untested) {} structure {} skin -1 (mode B); held skin mask {}; G tone {:.3f} (rest) .. {:.3f} "
                         "(skin), B structure {:.3f} (rest) .. {:.3f} (skin); values after the skin / rest gap limit (gap "
                         "limit {}): tone rest {:.3f} skin {:.3f}, structure rest {:.3f} skin {:.3f}",
                         i + 1, plan.textureCount, loggedPasses[i], f.width, f.height, (void*) tex,
                         (unsigned long long) tex->GetGPUVirtualAddress(), DlssNrRegionLook::kCap,
                         DlssNrRegionLook::kCap, held != nullptr ? "used" : "none (flat at the Rest values)",
                         ratios.toneRest, ratios.toneSkin, ratios.structureRest, ratios.structureSkin,
                         ratios.limited ? "changed them" : "left them", ratios.toneRestValue, ratios.toneSkinValue,
                         ratios.structureRestValue, ratios.structureSkinValue);
            }
        }
        return true;
    }
    catch (...)
    {
        return false;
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
