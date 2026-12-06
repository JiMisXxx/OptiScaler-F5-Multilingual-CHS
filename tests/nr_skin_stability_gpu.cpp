// WARP Direct3D 12 test of the skin score filter (precompile/dlssnr_skinscore.hlsl, as committed in
// dlssnr_skinscore_Shader.h) against DlssNrSkinMask::FilterScore (the same maths on the CPU):
//   - memory 0 gives the raw scores bit for bit (the setting off is exactly the old behaviour),
//   - with an old average and a motion texture: still tokens are averaged, moving tokens and big jumps take the raw score,
//   - no old average (first frame, after a reset): the raw scores,
//   - not-a-number scores and averages are handled like the CPU version,
//   - with the debug layer on (when installed) the runtime reports no error or warning.
// The renderer builds the filter on the skin mask pass's root signature, which this test uses too.
//
// Build (vcvars64, from the repo root):
//   cl /nologo /std:c++20 /EHsc /W3 /I. /IOptiScaler tests\nr_skin_stability_gpu.cpp /link d3d12.lib dxgi.lib
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_4.h>
#include "../OptiScaler/include/d3dx/d3dx12.h"
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "../OptiScaler/shaders/dlssnr/DlssNr_SkinMask.h"
#include "../OptiScaler/shaders/dlssnr/precompile/dlssnr_skinscore_Shader.h"

using Microsoft::WRL::ComPtr;
using namespace DlssNrSkinMask;

namespace
{
int g_failures = 0;
// The GPU's float to 8-bit conversion and Quantize may round a value that sits exactly between two steps either way
bool Within1(uint32_t a, uint32_t b) { return a + 1 >= b && b + 1 >= a; }
void Check(bool ok, const std::string& what)
{
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    g_failures += ok ? 0 : 1;
}

constexpr D3D12_RESOURCE_STATES SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr D3D12_RESOURCE_STATES UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

struct Gpu
{
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    UINT64 value = 0;
    HANDLE event = nullptr;
    ComPtr<ID3D12InfoQueue> info;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pso;

    void Submit()
    {
        list->Close();
        ID3D12CommandList* lists[] = { list.Get() };
        queue->ExecuteCommandLists(1, lists);
        queue->Signal(fence.Get(), ++value);
        fence->SetEventOnCompletion(value, event);
        WaitForSingleObject(event, 10000);
        allocator->Reset();
        list->Reset(allocator.Get(), nullptr);
    }
};

ComPtr<ID3D12Resource> Tex(Gpu& g, DXGI_FORMAT f, UINT w, UINT h, D3D12_RESOURCE_STATES state)
{
    D3D12_HEAP_PROPERTIES hp {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1; d.Format = f; d.SampleDesc.Count = 1;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> t;
    g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&t));
    return t;
}

ComPtr<ID3D12Resource> Buf(Gpu& g, UINT64 bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state)
{
    D3D12_HEAP_PROPERTIES hp {};
    hp.Type = type;
    auto d = CD3DX12_RESOURCE_DESC::Buffer(bytes);
    ComPtr<ID3D12Resource> b;
    g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&b));
    return b;
}

void Barrier(Gpu& g, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b)
{
    if (a == b) return;
    auto br = CD3DX12_RESOURCE_BARRIER::Transition(r, a, b);
    g.list->ResourceBarrier(1, &br);
}

void Upload(Gpu& g, ID3D12Resource* tex, const void* data, UINT w, UINT h, UINT texel, D3D12_RESOURCE_STATES now)
{
    const UINT pitch = (w * texel + 255) & ~255u;
    auto up = Buf(g, (UINT64) pitch * h, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* p = nullptr;
    up->Map(0, nullptr, (void**) &p);
    for (UINT y = 0; y < h; ++y)
        std::memcpy(p + (size_t) y * pitch, (const uint8_t*) data + (size_t) y * w * texel, (size_t) w * texel);
    up->Unmap(0, nullptr);
    Barrier(g, tex, now, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dst {}, src {};
    dst.pResource = tex; dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.pResource = up.Get(); src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    src.PlacedFootprint.Footprint = { tex->GetDesc().Format, w, h, 1, pitch };
    g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Barrier(g, tex, D3D12_RESOURCE_STATE_COPY_DEST, SRV);
    g.Submit();
}

// The RGBA8 texture back as bytes (left in the shader-resource state)
std::vector<uint8_t> ReadBytes(Gpu& g, ID3D12Resource* tex, UINT w, UINT h)
{
    const UINT pitch = (w * 4 + 255) & ~255u;
    auto rb = Buf(g, (UINT64) pitch * h, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    Barrier(g, tex, SRV, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst {}, src {};
    dst.pResource = rb.Get(); dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Footprint = { tex->GetDesc().Format, w, h, 1, pitch };
    src.pResource = tex; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Barrier(g, tex, D3D12_RESOURCE_STATE_COPY_SOURCE, SRV);
    g.Submit();
    std::vector<uint8_t> out((size_t) w * h * 4);
    uint8_t* p = nullptr;
    rb->Map(0, nullptr, (void**) &p);
    for (UINT y = 0; y < h; ++y)
        std::memcpy(&out[(size_t) y * w * 4], p + (size_t) y * pitch, (size_t) w * 4);
    rb->Unmap(0, nullptr);
    return out;
}

bool MakeGpu(Gpu& g)
{
    ComPtr<ID3D12Debug> debug;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
        debug->EnableDebugLayer();
    ComPtr<IDXGIFactory4> factory;
    CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    ComPtr<IDXGIAdapter> warp;
    if (factory == nullptr || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))))
        return false;
    if (FAILED(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&g.device))))
        return false;
    g.device.As(&g.info);
    D3D12_COMMAND_QUEUE_DESC qd {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    g.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue));
    g.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.allocator));
    g.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.allocator.Get(), nullptr, IID_PPV_ARGS(&g.list));
    g.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence));
    g.event = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    // The skin mask pass's root signature (DlssNr_SkinMask.inl), which the control pass shares
    D3D12_STATIC_SAMPLER_DESC sampler {};
    sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.MaxLOD = D3D12_FLOAT32_MAX;
    sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    CD3DX12_DESCRIPTOR_RANGE1 ranges[3] = {
        CD3DX12_DESCRIPTOR_RANGE1(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 5, 0),
        CD3DX12_DESCRIPTOR_RANGE1(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0),
        CD3DX12_DESCRIPTOR_RANGE1(D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 0),
    };
    CD3DX12_ROOT_PARAMETER1 parameter {};
    parameter.InitAsDescriptorTable(_countof(ranges), ranges);
    CD3DX12_VERSIONED_ROOT_SIGNATURE_DESC rd {};
    rd.Init_1_1(1, &parameter, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE);
    ComPtr<ID3DBlob> blob, err;
    if (FAILED(D3D12SerializeVersionedRootSignature(&rd, &blob, &err)))
        return false;
    g.device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&g.root));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd {};
    pd.pRootSignature = g.root.Get();
    pd.CS = { dlssnr_skinscore_cso, sizeof(dlssnr_skinscore_cso) };
    return SUCCEEDED(g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso)));
}


// Runs the filter the way the renderer does (DispatchScoreFilter) and reads the new scores back
std::vector<float> Run(Gpu& g, UINT cols, UINT rows, const std::vector<float>& raw, const std::vector<float>& old,
                       bool hasOld, const std::vector<float>* motion, UINT mw, UINT mh, float memory, float mvToUv)
{
    const UINT count = cols * rows;
    auto makeBuffer = [&](D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags)
    {
        D3D12_HEAP_PROPERTIES hp {};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        auto d = CD3DX12_RESOURCE_DESC::Buffer((UINT64) count * 4, flags);
        ComPtr<ID3D12Resource> b;
        g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&b));
        return b;
    };
    auto fill = [&](ID3D12Resource* dst, const std::vector<float>& data)
    {
        auto up = Buf(g, (UINT64) count * 4, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* p = nullptr;
        up->Map(0, nullptr, &p);
        std::memcpy(p, data.data(), (size_t) count * 4);
        up->Unmap(0, nullptr);
        auto b1 = CD3DX12_RESOURCE_BARRIER::Transition(dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        g.list->ResourceBarrier(1, &b1);
        g.list->CopyBufferRegion(dst, 0, up.Get(), 0, (UINT64) count * 4);
        auto b2 = CD3DX12_RESOURCE_BARRIER::Transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, SRV);
        g.list->ResourceBarrier(1, &b2);
        g.Submit();
    };
    auto rawBuf = makeBuffer(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE);
    auto oldBuf = makeBuffer(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE);
    fill(rawBuf.Get(), raw);
    fill(oldBuf.Get(), old);
    auto outBuf = makeBuffer(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    Barrier(g, outBuf.Get(), D3D12_RESOURCE_STATE_COMMON, UAV);

    ComPtr<ID3D12Resource> motionTex;
    if (motion != nullptr)
    {
        motionTex = Tex(g, DXGI_FORMAT_R32G32B32A32_FLOAT, mw, mh, SRV);
        std::vector<float> rgba((size_t) mw * mh * 4, 0.0f);
        for (size_t i = 0; i < (size_t) mw * mh; ++i)
        {
            rgba[i * 4] = (*motion)[i * 2];
            rgba[i * 4 + 1] = (*motion)[i * 2 + 1];
        }
        Upload(g, motionTex.Get(), rgba.data(), mw, mh, 16, SRV);
    }

    ScoreConstants c {};
    c.Cols = cols;
    c.Rows = rows;
    c.HasOld = hasOld ? 1 : 0;
    c.HasMotion = motion != nullptr ? 1 : 0;
    c.MotionW = mw;
    c.MotionH = mh;
    c.ModelW = (float) cols * 16.0f;
    c.ModelH = (float) rows * 16.0f;
    c.MvToUvX = c.MvToUvY = mvToUv;
    c.Memory = memory;
    c.JumpLo = kJumpLo;
    c.JumpHi = kJumpHi;
    c.MoveLo = kMoveLo;
    c.MoveHi = kMoveHi;
    auto cb = Buf(g, sizeof(ScoreConstants), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mapped = nullptr;
    cb->Map(0, nullptr, &mapped);
    std::memcpy(mapped, &c, sizeof(c));
    cb->Unmap(0, nullptr);

    D3D12_DESCRIPTOR_HEAP_DESC hd {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 8;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    g.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap));
    const UINT inc = g.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto cpu = [&](UINT i) { auto h2 = heap->GetCPUDescriptorHandleForHeapStart(); h2.ptr += (SIZE_T) i * inc; return h2; };

    // the renderer's views (DlssNr_SkinMask.inl, DispatchScoreFilter)
    D3D12_SHADER_RESOURCE_VIEW_DESC buffer {};
    buffer.Format = DXGI_FORMAT_R32_FLOAT;
    buffer.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    buffer.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    buffer.Buffer.NumElements = count;
    g.device->CreateShaderResourceView(rawBuf.Get(), &buffer, cpu(0));
    g.device->CreateShaderResourceView(oldBuf.Get(), &buffer, cpu(1));
    D3D12_SHADER_RESOURCE_VIEW_DESC tex {};
    tex.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    tex.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    tex.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    tex.Texture2D.MipLevels = 1;
    g.device->CreateShaderResourceView(motionTex.Get(), &tex, cpu(2));
    g.device->CreateShaderResourceView(nullptr, &tex, cpu(3));
    g.device->CreateShaderResourceView(nullptr, &tex, cpu(4));
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
    uav.Format = DXGI_FORMAT_R32_FLOAT;
    uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uav.Buffer.NumElements = count;
    g.device->CreateUnorderedAccessView(outBuf.Get(), nullptr, &uav, cpu(5));
    g.device->CreateUnorderedAccessView(outBuf.Get(), nullptr, &uav, cpu(6));
    D3D12_CONSTANT_BUFFER_VIEW_DESC cv {};
    cv.BufferLocation = cb->GetGPUVirtualAddress();
    cv.SizeInBytes = 256;
    g.device->CreateConstantBufferView(&cv, cpu(7));

    ID3D12DescriptorHeap* heaps[] = { heap.Get() };
    g.list->SetDescriptorHeaps(1, heaps);
    g.list->SetComputeRootSignature(g.root.Get());
    g.list->SetPipelineState(g.pso.Get());
    g.list->SetComputeRootDescriptorTable(0, heap->GetGPUDescriptorHandleForHeapStart());
    g.list->Dispatch((cols + 7) / 8, (rows + 7) / 8, 1);

    auto rb = Buf(g, (UINT64) count * 4, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    Barrier(g, outBuf.Get(), UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
    g.list->CopyBufferRegion(rb.Get(), 0, outBuf.Get(), 0, (UINT64) count * 4);
    g.Submit();
    std::vector<float> out(count);
    void* p = nullptr;
    rb->Map(0, nullptr, &p);
    std::memcpy(out.data(), p, (size_t) count * 4);
    rb->Unmap(0, nullptr);
    return out;
}
} // namespace

int main()
{
    Gpu g;
    if (!MakeGpu(g))
    {
        std::printf("no WARP device: skipped\n");
        return 0;
    }

    constexpr UINT cols = 12, rows = 7;
    const UINT count = cols * rows;
    std::vector<float> raw(count), old(count);
    for (UINT i = 0; i < count; ++i)
    {
        raw[i] = 0.05f + 0.04f * (float) (i % 17);          // 0.05 .. 0.69
        old[i] = raw[i] + ((int) (i % 5) - 2) * 0.03f;            // small differences
    }
    old[3] = raw[3] + 0.6f;                                  // a big jump
    // motion: the left half of the picture moves 3 pixels a frame, the rest is still. mvToUv converts the vector to uv at
    // the model's size: 1 vector unit = 1 pixel.
    constexpr UINT mw = 48, mh = 28;
    std::vector<float> motion((size_t) mw * mh * 2, 0.0f);
    for (UINT y = 0; y < mh; ++y)
        for (UINT x = 0; x < mw / 2; ++x)
            motion[((size_t) y * mw + x) * 2] = 3.0f;
    const float mvToUv = 1.0f / (cols * 16.0f);

    // CPU reference per token (the motion read at the token's centre: texel of the centre)
    const auto reference = [&](float memory, bool hasOld, bool withMotion)
    {
        std::vector<float> ref(count);
        for (UINT y = 0; y < rows; ++y)
            for (UINT x = 0; x < cols; ++x)
            {
                float move = 0.0f;
                if (withMotion)
                {
                    const float u = std::clamp((x * 16.0f + 8.0f) / (cols * 16.0f), 0.0f, 1.0f);
                    const float v = std::clamp((y * 16.0f + 8.0f) / (rows * 16.0f), 0.0f, 1.0f);
                    const int tx = std::clamp((int) std::floor(u * mw), 0, (int) mw - 1);
                    const int ty = std::clamp((int) std::floor(v * mh), 0, (int) mh - 1);
                    const float mx = motion[((size_t) ty * mw + tx) * 2];
                    move = std::fabs(mx * mvToUv * cols * 16.0f);
                }
                ref[y * cols + x] = FilterScore(raw[y * cols + x], old[y * cols + x], hasOld, memory, move);
            }
        return ref;
    };
    const auto worstDiff = [&](const std::vector<float>& a, const std::vector<float>& b)
    {
        float worst = 0.0f;
        for (size_t i = 0; i < a.size(); ++i)
            worst = std::max(worst, std::fabs(a[i] - b[i]));
        return worst;
    };

    {
        const auto out = Run(g, cols, rows, raw, old, true, &motion, mw, mh, 0.0f, mvToUv);
        Check(std::memcmp(out.data(), raw.data(), (size_t) count * 4) == 0, "memory 0: the raw scores, bit for bit");
    }
    {
        const auto out = Run(g, cols, rows, raw, old, false, &motion, mw, mh, 0.8f, mvToUv);
        Check(std::memcmp(out.data(), raw.data(), (size_t) count * 4) == 0, "no old average: the raw scores, bit for bit");
    }
    {
        const float memory = StabilityMemory(0.6f);
        const auto out = Run(g, cols, rows, raw, old, true, &motion, mw, mh, memory, mvToUv);
        const float worst = worstDiff(out, reference(memory, true, true));
        Check(worst < 2e-5f, "stability 0.6 with motion matches the CPU filter (worst " + std::to_string(worst) + ")");
        Check(out[3] == raw[3], "a big jump takes the raw score");
        // a still token (right half) is averaged, a moving one (left half) is not
        const UINT still = cols - 1 + cols * 2, moving = 1 + cols * 2;
        Check(std::fabs(out[still] - raw[still]) > 1e-6f || old[still] == raw[still], "a still token is averaged");
        Check(out[moving] == raw[moving], "a moving token takes the raw score");
    }
    {
        const float memory = StabilityMemory(1.0f);
        const auto out = Run(g, cols, rows, raw, old, true, nullptr, 1, 1, memory, mvToUv);
        const float worst = worstDiff(out, reference(memory, true, false));
        Check(worst < 2e-5f, "stability 1 without motion matches the CPU filter (worst " + std::to_string(worst) + ")");
    }
    {
        std::vector<float> bad = raw, badOld = old;
        bad[5] = std::numeric_limits<float>::quiet_NaN();
        badOld[6] = std::numeric_limits<float>::quiet_NaN();
        const auto out = Run(g, cols, rows, bad, badOld, true, nullptr, 1, 1, 0.8f, mvToUv);
        Check(std::isnan(out[5]) && out[6] == bad[6], "a bad raw score is passed on, a bad old average is dropped");
    }

    if (g.info != nullptr)
    {
        const UINT64 n = g.info->GetNumStoredMessages();
        UINT bad = 0;
        for (UINT64 i = 0; i < n; ++i)
        {
            SIZE_T len = 0;
            g.info->GetMessage(i, nullptr, &len);
            std::vector<char> buf(len);
            auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
            g.info->GetMessage(i, msg, &len);
            if (msg->Severity <= D3D12_MESSAGE_SEVERITY_WARNING)
            {
                std::printf("  layer: %s\n", msg->pDescription);
                ++bad;
            }
        }
        Check(bad == 0, "the debug layer reported no error or warning");
    }

    std::printf(g_failures == 0 ? "nr_skin_stability_gpu: all checks passed\n" : "nr_skin_stability_gpu: %d FAILED\n",
                g_failures);
    return g_failures == 0 ? 0 : 1;
}
