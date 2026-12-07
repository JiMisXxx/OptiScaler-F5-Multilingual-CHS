// The per-region look on Direct3D 12: the control texture handed to the model as DLSSNR.ControlMask (the maths, the
// reasons and the one-frame lag are in DlssNr_RegionLook.h, the kernel in precompile/dlssnr_controlmask.hlsl). Included
// by DlssNr_Dx12.cpp after DlssNr_SkinMask.inl (it reads the held mask through SkinMaskForStyle).
//
// Where the look is decided (before the model is built), RegionLookEnsureResources makes the textures (one per different
// look, see DlssNrRegionLook::MakePlan) and the pass's pipeline, so a model is never built at the cap for a texture that
// cannot exist: a failure turns the look off instead.
//
// Per Neural Rendering call that runs the model:
//  - before the first pass, RegionLookPrepare writes the textures the passes of this call use (a following pass below
//    the call's pass count) from the held skin mask (an earlier call's, up to kMaxHeldAgeForLook; flat at the Rest values
//    when there is none) on the same list, and leaves them at rest as shader resources. They are all written before the
//    first evaluate and not touched between the passes; a call where no following pass runs writes nothing;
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
    unsigned effectivePasses = 1;                 // the passes this call runs: only their textures are written
};

void RegionLookNoteWhy(DlssNrRegionLook::Why why)
{
    DlssNrRegionLook::gStatusWhy = (uint32_t) why;
    // The reason and the reader's state: a fault after start changes the words without changing the reason
    const auto reader = SkinMaskReaderNow();
    static std::atomic<int> lastWhy { -1 };
    const int key = (int) why * 8 + (why == DlssNrRegionLook::Why::TapOff ? (int) reader : 0);
    const int before = lastWhy.exchange(key, std::memory_order_relaxed);
    if (before == key)
        return;
    // Off with nothing asked for is the normal case and says nothing
    if (why == DlssNrRegionLook::Why::Off && before < 0)
        return;
    LOG_INFO("DLSS-NR per-region look: {}",
             DlssNrRegionLook::WhyText(why, reader));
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

// What the gap limit left on the first following pass, for the menu (cheap, every call the look is decided)
void RegionLookNoteValues(const DlssNrRegionLook::Plan& plan)
{
    if (plan.textureCount == 0)
        return;
    DlssNrRegionLook::gStatusValues[0] = plan.textures[0].toneSkinValue;
    DlssNrRegionLook::gStatusValues[1] = plan.textures[0].toneRestValue;
    DlssNrRegionLook::gStatusValues[2] = plan.textures[0].structureSkinValue;
    DlssNrRegionLook::gStatusValues[3] = plan.textures[0].structureRestValue;
    DlssNrRegionLook::gStatusLimited = plan.textures[0].limited;
}

// One line per texture and model feature (and when the held mask comes or goes, or the passes change), so a game log
// proves what was handed over. What was logged is kept per view, like the textures: a global would log every call of a
// game that shows two views. Its own try block: a log that throws must not turn the look off.
void RegionLookLog(const RegionFrame& f, const bool* used, DlssNrSkinMask::LookMask use)
{
    try
    {
        const DlssNrRegionLook::Plan& plan = *f.plan;
        struct Logged
        {
            void* feature = nullptr;
            int held = -1;
            unsigned count = 0;
            unsigned width = 0, height = 0;
            ID3D12Resource* texture[DlssNrRegionLook::kMaxTextures] = {};
            bool used[DlssNrRegionLook::kMaxTextures] = {};
            int passTexture[DlssNrRegionLook::kMaxPasses] = {};
        };
        static Logged loggedPerView[kAllSlots + 1] {};
        Logged& logged = loggedPerView[g_loadedSlot + 1];

        Logged now;
        now.feature = g_nr.feature;
        now.held = (int) use;
        now.count = plan.textureCount;
        now.width = f.width;
        now.height = f.height;
        for (unsigned i = 0; i < DlssNrRegionLook::kMaxTextures; ++i)
        {
            now.texture[i] = i < plan.textureCount ? g_nr.regionTexture[i] : nullptr;
            now.used[i] = used[i];
        }
        for (unsigned p = 0; p < DlssNrRegionLook::kMaxPasses; ++p)
            now.passTexture[p] = plan.passTexture[p];

        bool changed = logged.feature != now.feature || logged.held != now.held || logged.count != now.count ||
                       logged.width != now.width || logged.height != now.height;
        for (unsigned i = 0; i < DlssNrRegionLook::kMaxTextures; ++i)
            changed = changed || logged.texture[i] != now.texture[i] || logged.used[i] != now.used[i];
        for (unsigned p = 0; p < DlssNrRegionLook::kMaxPasses; ++p)
            changed = changed || logged.passTexture[p] != now.passTexture[p];
        if (!changed)
            return;
        logged = now;

        for (unsigned i = 0; i < plan.textureCount; ++i)
        {
            if (!used[i])
                continue;
            const DlssNrRegionLook::Ratios& ratios = plan.textures[i];
            ID3D12Resource* const tex = g_nr.regionTexture[i];
            LOG_INFO("DLSS-NR per-region look: DLSSNR.ControlMask {} of {} for {} = {}x{} R8G8B8A8_UNORM, resource {:p}, "
                     "GPU address 0x{:X}; model created at tone (what reached the runtime; whether it honours > 2 is "
                     "untested) {} structure {} skin -1 (mode B); held skin mask: {}; G tone {:.3f} (rest) .. {:.3f} "
                     "(skin), B structure {:.3f} (rest) .. {:.3f} (skin); values after the skin / rest gap limit (gap "
                     "limit {}): tone rest {:.3f} skin {:.3f}, structure rest {:.3f} skin {:.3f}",
                     i + 1, plan.textureCount, DlssNrRegionLook::PassesText(plan, i), f.width, f.height, (void*) tex,
                     (unsigned long long) tex->GetGPUVirtualAddress(), DlssNrRegionLook::kCap, DlssNrRegionLook::kCap,
                     DlssNrSkinMask::LookMaskText(use), ratios.toneRest, ratios.toneSkin, ratios.structureRest,
                     ratios.structureSkin, ratios.limited ? "changed them" : "left them", ratios.toneRestValue,
                     ratios.toneSkinValue, ratios.structureRestValue, ratios.structureSkinValue);
        }
    }
    catch (...)
    {
    }
}

// Writes the textures the following passes below f.effectivePasses use (UsedTextures), all at rest as shader resources
// when it returns true; nothing is written, and true is returned, when no following pass runs in this call. False when
// one could not be written: the caller keeps the game's frame (the model's following passes are built at the cap and
// must not run without their texture). No log or string work in here, so only a failed write can say no.
bool RegionLookPrepare(const RegionFrame& f)
{
    if (f.pass == nullptr || f.cmd == nullptr || f.device == nullptr || f.width == 0 || f.height == 0 ||
        f.plan == nullptr || f.plan->textureCount == 0 || f.plan->textureCount > DlssNrRegionLook::kMaxTextures)
        return false;
    const DlssNrRegionLook::Plan& plan = *f.plan;
    bool used[DlssNrRegionLook::kMaxTextures];
    if (DlssNrRegionLook::UsedTextures(plan, f.effectivePasses, used) == 0)
        return true;

    DlssNrSkinMask::LookMask use = DlssNrSkinMask::LookMask::NoneYet;
    try
    {
        if (!f.pass->SkinMaskReady() || g_nr.regionDummy == nullptr)
            return false;
        for (unsigned int i = 0; i < plan.textureCount; ++i)
        {
            ID3D12Resource* const tex = g_nr.regionTexture[i];
            if (used[i] && (tex == nullptr || tex->GetDesc().Width != f.width || tex->GetDesc().Height != f.height))
                return false;
        }

        // The mask of an earlier call (age 2 or more), or none: the same held mask "Faces only" reads, with the look's
        // own age limit (SkinMaskForLook); the menu and the log say what was really used
        ID3D12Resource* const held = SkinMaskForLook(f.source, use);
        DlssNrSkinMask::gStatusLookMask = (uint32_t) use;

        Barrier(f.cmd, g_nr.regionDummy, g_nr.regionDummyState, kSkinRest);
        g_nr.regionDummyState = kSkinRest;

        bool ok = true;
        for (unsigned int i = 0; i < plan.textureCount; ++i)
        {
            if (!used[i])
                continue;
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
    }
    catch (...)
    {
        return false;
    }
    RegionLookLog(f, used, use);
    return true;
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
