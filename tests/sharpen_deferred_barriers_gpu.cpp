// Debug layer test for the state handling of the sharpening that is deferred to after Neural Rendering
// ([Sharpness] AfterNeuralRendering, IFeature_Dx12::RunDeferredSharpen), D3D12 WARP, no game.
//
// The deferred run cannot be linked without the game's hooks and the sharpening shaders, so this test runs the barrier
// sequence of RunDeferredSharpen on real resources with the debug layer and GPU based validation on, using the
// production bookkeeping (OptiScaler/upscalers/ForwardedTransitions.h):
//   - the backend forwards the motion vectors from the game's state (unordered access, as an Unreal game leaves them) to
//     the read state, Evaluate undoes it (RestoreBarriers), and the deferred run puts it in again around its dispatch
//     and takes it out after it: zero debug layer errors, and the dispatch reads the motion it should
//   - the output (three mips, like a game's) is read through a one mip buffer with a copy of subresource 0
//   - the negative control: the same run without the transition back in makes the debug layer report errors, so the test
//     would see the old behaviour (motion bound as a shader input in the game's state)
//   - Pick keeps only the motion and depth transitions, in order, and Undo runs them backwards
// It does not cover the decision to defer, the RCAS shader or the callers (PostNrSharpen::Scope / Run).
//
//   vcvars64, then from the repo root:
//   cl /std:c++20 /EHsc /O2 tests\sharpen_deferred_barriers_gpu.cpp d3d12.lib dxgi.lib d3dcompiler.lib
//   sharpen_deferred_barriers_gpu.exe            (exit 1 on a miss)

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../OptiScaler/upscalers/ForwardedTransitions.h"

using Microsoft::WRL::ComPtr;

namespace
{
constexpr UINT kSize = 64;

int g_fails = 0;

void Check(bool ok, const char* what)
{
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    g_fails += !ok;
}

struct Gpu
{
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    UINT64 fenceValue = 0;
    ComPtr<ID3D12InfoQueue> info;

    bool Init()
    {
        ComPtr<ID3D12Debug> debug;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
        {
            debug->EnableDebugLayer();
            ComPtr<ID3D12Debug1> debug1;
            if (SUCCEEDED(debug.As(&debug1)))
                debug1->SetEnableGPUBasedValidation(TRUE);
        }
        else
        {
            printf("no D3D12 debug layer on this machine\n");
            return false;
        }

        ComPtr<IDXGIFactory4> factory;
        ComPtr<IDXGIAdapter> warp;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))))
            return false;
        if (FAILED(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
            return false;

        D3D12_COMMAND_QUEUE_DESC qd {};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue));
        device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator));
        device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list));
        device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
        device.As(&info);
        return true;
    }

    void Submit()
    {
        list->Close();
        ID3D12CommandList* lists[] = { list.Get() };
        queue->ExecuteCommandLists(1, lists);
        queue->Signal(fence.Get(), ++fenceValue);
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        fence->SetEventOnCompletion(fenceValue, event);
        WaitForSingleObject(event, 20000);
        CloseHandle(event);
        allocator->Reset();
        list->Reset(allocator.Get(), nullptr);
    }

    UINT64 Errors()
    {
        UINT64 errors = 0;
        if (!info)
            return errors;
        for (UINT64 i = 0; i < info->GetNumStoredMessages(); i++)
        {
            SIZE_T size = 0;
            info->GetMessage(i, nullptr, &size);
            std::vector<char> bytes(size);
            auto* message = (D3D12_MESSAGE*) bytes.data();
            if (SUCCEEDED(info->GetMessage(i, message, &size)) &&
                (message->Severity == D3D12_MESSAGE_SEVERITY_ERROR || message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION))
            {
                errors++;
                if (errors <= 2)
                    printf("  debug layer: %s\n", message->pDescription);
            }
        }
        return errors;
    }

    ComPtr<ID3D12Resource> Texture(DXGI_FORMAT format, UINT mips, D3D12_RESOURCE_STATES state)
    {
        D3D12_HEAP_PROPERTIES hp { D3D12_HEAP_TYPE_DEFAULT };
        D3D12_RESOURCE_DESC rd {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = kSize;
        rd.Height = kSize;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = (UINT16) mips;
        rd.Format = format;
        rd.SampleDesc.Count = 1;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        ComPtr<ID3D12Resource> r;
        device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r));
        return r;
    }

    ComPtr<ID3D12Resource> Buffer(UINT64 size, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state)
    {
        D3D12_HEAP_PROPERTIES hp { type };
        D3D12_RESOURCE_DESC rd {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = size;
        rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> r;
        device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r));
        return r;
    }

    void Barrier(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
    {
        D3D12_RESOURCE_BARRIER b {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = r;
        b.Transition.StateBefore = before;
        b.Transition.StateAfter = after;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        list->ResourceBarrier(1, &b);
    }

    // Fills subresource 0 of a texture (in the unordered access state before and after) with `bytesPerPixel` bytes per pixel
    void Fill(ID3D12Resource* texture, UINT bytesPerPixel, const std::vector<unsigned char>& pixels)
    {
        const UINT pitch = kSize * bytesPerPixel; // 256 or 512: a multiple of the row pitch alignment
        auto upload = Buffer((UINT64) pitch * kSize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mapped = nullptr;
        upload->Map(0, nullptr, &mapped);
        memcpy(mapped, pixels.data(), pixels.size());
        upload->Unmap(0, nullptr);

        D3D12_TEXTURE_COPY_LOCATION to {};
        to.pResource = texture;
        to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION from {};
        from.pResource = upload.Get();
        from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        from.PlacedFootprint.Footprint.Format = texture->GetDesc().Format;
        from.PlacedFootprint.Footprint.Width = kSize;
        from.PlacedFootprint.Footprint.Height = kSize;
        from.PlacedFootprint.Footprint.Depth = 1;
        from.PlacedFootprint.Footprint.RowPitch = pitch;

        Barrier(texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        Barrier(texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Submit();
    }

    std::vector<unsigned char> Read(ID3D12Resource* texture, D3D12_RESOURCE_STATES state, UINT bytesPerPixel)
    {
        const UINT pitch = kSize * bytesPerPixel;
        auto readback = Buffer((UINT64) pitch * kSize, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_TEXTURE_COPY_LOCATION from {};
        from.pResource = texture;
        from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION to {};
        to.pResource = readback.Get();
        to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        to.PlacedFootprint.Footprint.Format = texture->GetDesc().Format;
        to.PlacedFootprint.Footprint.Width = kSize;
        to.PlacedFootprint.Footprint.Height = kSize;
        to.PlacedFootprint.Footprint.Depth = 1;
        to.PlacedFootprint.Footprint.RowPitch = pitch;
        Barrier(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        Barrier(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state);
        Submit();

        std::vector<unsigned char> out((size_t) pitch * kSize);
        void* mapped = nullptr;
        readback->Map(0, nullptr, &mapped);
        memcpy(out.data(), mapped, out.size());
        readback->Unmap(0, nullptr);
        return out;
    }
};

// The shader the deferred run stands in for: reads the motion (t0) and the copy of the output (t1), writes the output
const char* kShader = R"(
Texture2D<float2> Motion : register(t0);
Texture2D<float4> Source : register(t1);
RWTexture2D<float4> Dest : register(u0);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    float2 m = Motion.Load(int3(id.xy, 0));
    Dest[id.xy] = float4(Source.Load(int3(id.xy, 0)).r, m.x * 0.5, m.y * 0.5, 1.0);
}
)";

using ForwardedTransitions::Transition;

// One game frame: Evaluate (the backend forwards the motion, then RestoreBarriers undoes it), then the deferred run.
// putTransitionsBackIn false is the old behaviour. Returns the output read back.
std::vector<unsigned char> Frame(Gpu& gpu, ID3D12RootSignature* rootSignature, ID3D12PipelineState* pso,
                                 ID3D12DescriptorHeap* heap, ID3D12Resource* motion, ID3D12Resource* output,
                                 ID3D12Resource* buffer, bool putTransitionsBackIn)
{
    const auto uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    const auto read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    auto barrier = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
    { gpu.Barrier(r, before, after); };

    // Evaluate: the game's motion is in the unordered access state; the backend takes it as a shader input
    std::vector<Transition> forwarded;
    barrier(motion, uav, read);
    forwarded.emplace_back(motion, uav, read);

    // ... the upscaler and Neural Rendering run here; at the end of Evaluate the motion goes back to the game's state
    ForwardedTransitions::Undo(forwarded, barrier);

    // The deferred run (IFeature_Dx12::RunDeferredSharpen): only the motion (and depth) transitions are kept
    const auto deferred = ForwardedTransitions::Pick(forwarded, motion, nullptr);

    gpu.Barrier(buffer, read, D3D12_RESOURCE_STATE_COPY_DEST);
    gpu.Barrier(output, uav, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION to {};
    to.pResource = buffer;
    to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_TEXTURE_COPY_LOCATION from = to;
    from.pResource = output;
    gpu.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    gpu.Barrier(output, D3D12_RESOURCE_STATE_COPY_SOURCE, uav);
    gpu.Barrier(buffer, D3D12_RESOURCE_STATE_COPY_DEST, read);

    if (putTransitionsBackIn)
        ForwardedTransitions::Apply(deferred, barrier);

    ID3D12DescriptorHeap* heaps[] = { heap };
    gpu.list->SetDescriptorHeaps(1, heaps);
    gpu.list->SetComputeRootSignature(rootSignature);
    gpu.list->SetPipelineState(pso);
    gpu.list->SetComputeRootDescriptorTable(0, heap->GetGPUDescriptorHandleForHeapStart());
    gpu.list->Dispatch(kSize / 8, kSize / 8, 1);

    if (putTransitionsBackIn)
        ForwardedTransitions::Undo(deferred, barrier);

    // The game's resources are in its state again: reading them back through a copy checks it (the debug layer)
    return gpu.Read(output, uav, 4);
}
} // namespace

int main()
{
    // The bookkeeping alone
    {
        auto* a = (ID3D12Resource*) 0x10;
        auto* b = (ID3D12Resource*) 0x20;
        auto* c = (ID3D12Resource*) 0x30;
        std::vector<Transition> forwarded = { { a, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE },
                                              { c, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE },
                                              { b, D3D12_RESOURCE_STATE_DEPTH_READ,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE } };
        const auto picked = ForwardedTransitions::Pick(forwarded, a, b);
        Check(picked.size() == 2 && std::get<0>(picked[0]) == a && std::get<0>(picked[1]) == b,
              "Pick keeps the motion and depth transitions in order and drops the others");
        Check(ForwardedTransitions::Pick(forwarded, nullptr, nullptr).empty(), "Pick with no resources keeps nothing");

        std::vector<std::string> log;
        auto record = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
        { log.push_back(std::to_string((uintptr_t) r) + ":" + std::to_string(before) + ">" + std::to_string(after)); };
        ForwardedTransitions::Apply(picked, record);
        ForwardedTransitions::Undo(picked, record);
        // unordered access 8, non pixel shader input 64, depth read 32
        Check(log.size() == 4 && log[0] == "16:8>64" && log[1] == "32:32>64" && log[2] == "32:64>32" &&
                  log[3] == "16:64>8",
              "Apply goes forwards from the game's state, Undo backwards back to it");
    }

    // The GPU part checks barriers with the debug layer; a machine without it (no Graphics Tools) skips that part
    {
        ComPtr<ID3D12Debug> probe;
        if (FAILED(D3D12GetDebugInterface(IID_PPV_ARGS(&probe))))
        {
            printf("SKIP GPU part: no D3D12 debug layer on this machine (bookkeeping checks above ran)\n");
            return g_fails == 0 ? 0 : 1;
        }
    }

    Gpu gpu;
    if (!gpu.Init())
    {
        printf("FAIL no WARP device or no debug layer\n");
        return 1;
    }

    // Resources: motion in the game's state (unordered access), an output with three mips, the one mip buffer
    auto motion = gpu.Texture(DXGI_FORMAT_R32G32_FLOAT, 1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto output = gpu.Texture(DXGI_FORMAT_R8G8B8A8_UNORM, 3, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto buffer = gpu.Texture(DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    std::vector<unsigned char> motionBytes(kSize * kSize * 8), outputBytes(kSize * kSize * 4);
    for (UINT i = 0; i < kSize * kSize; i++)
    {
        float mv[2] = { 0.5f, 1.0f };
        memcpy(&motionBytes[i * 8], mv, 8);
        outputBytes[i * 4 + 0] = 64; // 0.25
        outputBytes[i * 4 + 3] = 255;
    }
    gpu.Fill(motion.Get(), 8, motionBytes);
    gpu.Fill(output.Get(), 4, outputBytes);

    // Shader, root signature, descriptors (t0 motion, t1 the copy, u0 the output)
    D3D12_DESCRIPTOR_RANGE ranges[2] = { { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0 },
                                         { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 2 } };
    D3D12_ROOT_PARAMETER param {};
    param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    param.DescriptorTable = { 2, ranges };
    D3D12_ROOT_SIGNATURE_DESC rsd { 1, &param, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> rsBlob, err;
    D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsBlob, &err);
    ComPtr<ID3D12RootSignature> rootSignature;
    gpu.device->CreateRootSignature(0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS(&rootSignature));

    ComPtr<ID3DBlob> cs;
    if (FAILED(D3DCompile(kShader, strlen(kShader), "shader", nullptr, nullptr, "CSMain", "cs_5_0", 0, 0, &cs, &err)))
    {
        printf("FAIL compile: %s\n", err ? (const char*) err->GetBufferPointer() : "?");
        return 1;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd {};
    pd.pRootSignature = rootSignature.Get();
    pd.CS = { cs->GetBufferPointer(), cs->GetBufferSize() };
    ComPtr<ID3D12PipelineState> pso;
    gpu.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));

    D3D12_DESCRIPTOR_HEAP_DESC hd { D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    ComPtr<ID3D12DescriptorHeap> heap;
    gpu.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap));
    const UINT step = gpu.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto cpu = heap->GetCPUDescriptorHandleForHeapStart();
    D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Texture2D.MipLevels = 1;
    srv.Format = DXGI_FORMAT_R32G32_FLOAT;
    gpu.device->CreateShaderResourceView(motion.Get(), &srv, cpu);
    cpu.ptr += step;
    srv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    gpu.device->CreateShaderResourceView(buffer.Get(), &srv, cpu);
    cpu.ptr += step;
    D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc {};
    uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    uavDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    gpu.device->CreateUnorderedAccessView(output.Get(), nullptr, &uavDesc, cpu);

    gpu.info->ClearStoredMessages();

    // The deferred run with the transitions back in: no error, the dispatch read the motion (0.5 * 0.5, 1.0 * 0.5)
    {
        auto pixels = Frame(gpu, rootSignature.Get(), pso.Get(), heap.Get(), motion.Get(), output.Get(), buffer.Get(), true);
        const UINT64 errors = gpu.Errors();
        Check(errors == 0, "deferred run with the forwarded transitions put back in: no debug layer error");
        const unsigned char* p = &pixels[(kSize / 2 * kSize + kSize / 2) * 4];
        Check(std::abs(p[0] - 64) <= 1 && std::abs(p[1] - 64) <= 1 && std::abs(p[2] - 128) <= 1,
              "the dispatch read the motion and the copy of the output's first mip");
    }

    // The negative control: the old behaviour, motion bound as a shader input in the game's state
    gpu.info->ClearStoredMessages();
    {
        Frame(gpu, rootSignature.Get(), pso.Get(), heap.Get(), motion.Get(), output.Get(), buffer.Get(), false);
        const UINT64 errors = gpu.Errors();
        Check(errors > 0, "negative control: without the transition back in the debug layer reports errors");
        printf("  (%llu errors in the negative control)\n", (unsigned long long) errors);
    }

    printf("%s (%d failed)\n", g_fails ? "FAILED" : "ALL PASS", g_fails);
    return g_fails ? 1 : 0;
}
