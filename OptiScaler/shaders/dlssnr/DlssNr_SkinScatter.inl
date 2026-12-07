// Skin softening on Direct3D 12 (the maths, the rules and the reasons are in DlssNr_SkinScatter.h, the kernel in
// precompile/dlssnr_skinscatter.hlsl). Included by DlssNr_Dx12.cpp after the skin mask pass, whose descriptor heaps and
// constants buffers it shares (one dispatch at a time, in the order the frame records them). Its shader is built on a
// worker thread: the pass is off ("preparing the shader") until it is ready, and no frame waits for it.

// What the worker builds (a shader build takes seconds on some drivers, so it never runs on the render thread) and hands
// over: every skin pass kernel on one root signature. The device is held by a reference until the worker is done, and
// the whole block lives until the last of the renderer and the worker lets go of it, so a renderer that goes away
// first leaves the worker something valid to finish in. Creating a root signature or a pipeline state from a device is
// free-threaded; what the worker makes is published under the lock and adopted by the render thread alone.
struct DlssNr_Dx12::SkinScatterBuild
{
    std::mutex lock;
    int state = 1; // 1 building, 2 ready, 3 failed (under the lock)
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> tokens, up, score, scatter;
    double ms = 0.0;
    bool skinTaken = false;  // the mask pass adopted root / tokens / up
    bool scoreTaken = false; // the score filter adopted its kernel
};

void DlssNr_Dx12::StartSkinScatterBuild()
{
    if (_scatterBuild != nullptr || _scatterPipeline != nullptr || _scatterPipelineFailed || !_init || _device == nullptr)
        return;

    auto build = std::make_shared<SkinScatterBuild>();
    build->device = _device;
    _scatterBuild = build;
    try
    {
        std::thread(
            [build]
            {
                const auto start = std::chrono::steady_clock::now();
                bool ok = false;
                try
                {
                    ID3D12Device* device = build->device.Get();
                    ok = SUCCEEDED(CreateSkinPassRootSignature(device, &build->root)) && build->root != nullptr;
                    const auto make = [&](const unsigned char* bytes, size_t size,
                                          Microsoft::WRL::ComPtr<ID3D12PipelineState>& out)
                    {
                        D3D12_COMPUTE_PIPELINE_STATE_DESC desc {};
                        desc.pRootSignature = build->root.Get();
                        desc.CS = CD3DX12_SHADER_BYTECODE(bytes, size);
                        return SUCCEEDED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&out)));
                    };
                    // The softening first (it is what the player asked for), then the mask's kernels it needs
                    ok = ok && make(dlssnr_skinscatter_cso, sizeof(dlssnr_skinscatter_cso), build->scatter);
                    ok = ok && make(dlssnr_skinmask_tokens_cso, sizeof(dlssnr_skinmask_tokens_cso), build->tokens);
                    ok = ok && make(dlssnr_skinmask_up_cso, sizeof(dlssnr_skinmask_up_cso), build->up);
                    ok = ok && make(dlssnr_skinscore_cso, sizeof(dlssnr_skinscore_cso), build->score);
                }
                catch (...)
                {
                    ok = false;
                }
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                std::lock_guard<std::mutex> guard(build->lock);
                build->ms = ms;
                build->state = ok ? 2 : 3;
            })
            .detach();
    }
    catch (...)
    {
        _scatterBuild.reset();
        _scatterPipelineFailed = true;
        LOG_WARN("DLSS-NR: the skin softening's shader worker could not be started; it stays off");
    }
}

// The mask pass takes what the worker built, when it is done and nothing was built here first
bool DlssNr_Dx12::AdoptPrebuiltSkin(ID3D12PipelineState*& tokens, ID3D12PipelineState*& up)
{
    if (_scatterBuild == nullptr || _skinRootSignature != nullptr)
        return false;
    std::lock_guard<std::mutex> guard(_scatterBuild->lock);
    if (_scatterBuild->state != 2 || _scatterBuild->skinTaken)
        return false;
    _scatterBuild->skinTaken = true;
    _skinRootSignature = _scatterBuild->root.Get();
    _skinRootSignature->AddRef();
    tokens = _scatterBuild->tokens.Get();
    tokens->AddRef();
    up = _scatterBuild->up.Get();
    up->AddRef();
    return true;
}

bool DlssNr_Dx12::AdoptPrebuiltScore()
{
    if (_scatterBuild == nullptr || _scorePipeline != nullptr)
        return false;
    std::lock_guard<std::mutex> guard(_scatterBuild->lock);
    if (_scatterBuild->state != 2 || !_scatterBuild->skinTaken || _scatterBuild->scoreTaken ||
        _skinRootSignature != _scatterBuild->root.Get())
        return false;
    _scatterBuild->scoreTaken = true;
    _scorePipeline = _scatterBuild->score.Get();
    _scorePipeline->AddRef();
    return true;
}

// Never blocks: starts the build the first time it is asked, and says no until the worker is done. Called each frame
// the setting is on.
bool DlssNr_Dx12::SkinScatterPipelineReady()
{
    if (_scatterPipeline != nullptr)
        return true;
    if (_scatterPipelineFailed)
        return false;
    if (_scatterBuild == nullptr)
    {
        StartSkinScatterBuild();
        return false;
    }

    double ms = 0.0;
    {
        std::lock_guard<std::mutex> guard(_scatterBuild->lock);
        if (_scatterBuild->state == 1)
            return false;
        if (_scatterBuild->state == 2)
        {
            _scatterPipeline = _scatterBuild->scatter.Get();
            _scatterPipeline->AddRef();
            _scatterRoot = _scatterBuild->root.Get();
            _scatterRoot->AddRef();
            ms = _scatterBuild->ms;
        }
    }
    if (_scatterPipeline == nullptr)
    {
        _scatterPipelineFailed = true;
        LOG_WARN("DLSS-NR: the skin softening pass could not be built; it stays off");
        return false;
    }
    LOG_INFO("DLSS-NR skin softening: shader ready in {:.0f} ms", ms);
    return true;
}

// The build is under way: the pass is off and says so
bool DlssNr_Dx12::SkinScatterPreparing() const
{
    if (_scatterBuild == nullptr || _scatterPipeline != nullptr || _scatterPipelineFailed)
        return false;
    std::lock_guard<std::mutex> guard(_scatterBuild->lock);
    return _scatterBuild->state == 1;
}

// `picture` is in the non-pixel shader resource state, `mask` too (the state the skin mask rests in), `out` in the
// unordered access state; all three are the caller's. `out` has the picture's format and at least its active size.
bool DlssNr_Dx12::DispatchSkinScatter(ID3D12GraphicsCommandList* cmd, const DlssNrSkinScatter::Constants& constants,
                                      ID3D12Resource* picture, ID3D12Resource* mask, ID3D12Resource* out)
{
    if (cmd == nullptr || picture == nullptr || mask == nullptr || out == nullptr || constants.Width == 0 ||
        constants.Height == 0 || _scatterRoot == nullptr || !SkinMaskPipelineReady() || !SkinScatterPipelineReady())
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
    cmd->SetComputeRootSignature(_scatterRoot);
    cmd->SetPipelineState(_scatterPipeline);
    cmd->SetComputeRootDescriptorTable(0, heap.GetTableGPUStart());
    cmd->Dispatch((constants.Width + 7) / 8, (constants.Height + 7) / 8, 1);
    return true;
}
