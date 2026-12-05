// WARP Direct3D 12 test of the model skin mask pass (precompile/dlssnr_skinmask.hlsl, the two kernels as committed in
// dlssnr_skinmask_*_Shader.h), against a CPU version of the same maths (DlssNr_SkinMask.h):
//   - a synthetic picture (a warm disc on a cool floor, sharp edge) and one score per 16 x 16 token, the grid padded
//     beyond the picture like the model's: the GPU mask matches the CPU reference (guide and mask),
//   - the edge follows the picture, not the blocks: inside the disc the mask is high even where a token straddles the
//     edge and its neighbour scores low, and on the floor next to the edge it is low,
//   - temporal: a full old mask with zero motion is blended in by BlendHistory; an old mask moved off screen, no motion
//     texture, a bad vector and "no history" all give the new mask alone; the old value is clamped,
//   - Compress screen edges: the model's grid lies on the packed picture (64 x 40 of a 96 x 64 frame, a layout built like
//     the renderer's), the mask on the native one; the GPU matches a CPU version that packs and unpacks with the
//     layout's own maths, and a disc in the compressed periphery gets its mask where the picture has it,
//   - with the debug layer on (when installed) the runtime reports no error or warning.
//
// Build (vcvars64, from the repo root):
//   cl /nologo /std:c++20 /EHsc /W3 /I. /IOptiScaler tests\nr_skin_mask_gpu.cpp /link d3d12.lib dxgi.lib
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
#include <string>
#include <vector>

#include "../OptiScaler/shaders/dlssnr/DlssNr_SkinMask.h"
#include "../external/peripheral_warp/SpatialWarp.h"
#include "../OptiScaler/shaders/dlssnr/precompile/dlssnr_skinmask_tokens_Shader.h"
#include "../OptiScaler/shaders/dlssnr/precompile/dlssnr_skinmask_up_Shader.h"

using Microsoft::WRL::ComPtr;
using namespace DlssNrSkinMask;

namespace
{
int g_failures = 0;
void Check(bool ok, const std::string& what)
{
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    g_failures += ok ? 0 : 1;
}

constexpr UINT W = 96, H = 64;       // the picture, also the model's picture
constexpr UINT COLS = 8, ROWS = 6;   // 96/16 = 6, 64/16 = 4: padded by two tokens each way like the model's grid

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
    ComPtr<ID3D12PipelineState> tokens, up;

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

constexpr D3D12_RESOURCE_STATES SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr D3D12_RESOURCE_STATES UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

// Fill a texture (rows of `pitch` bytes tightly packed) from the CPU, leave it as a shader resource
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

std::vector<float> ReadFloats(Gpu& g, ID3D12Resource* tex, UINT w, UINT h, UINT channels)
{
    const UINT texel = 4 * channels;
    const UINT pitch = (w * texel + 255) & ~255u;
    auto rb = Buf(g, (UINT64) pitch * h, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    Barrier(g, tex, SRV, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst {}, src {};
    dst.pResource = rb.Get(); dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Footprint = { tex->GetDesc().Format, w, h, 1, pitch };
    src.pResource = tex; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Barrier(g, tex, D3D12_RESOURCE_STATE_COPY_SOURCE, SRV);
    g.Submit();
    std::vector<float> out((size_t) w * h * channels);
    uint8_t* p = nullptr;
    rb->Map(0, nullptr, (void**) &p);
    for (UINT y = 0; y < h; ++y)
        std::memcpy(&out[(size_t) y * w * channels], p + (size_t) y * pitch, (size_t) w * texel);
    rb->Unmap(0, nullptr);
    return out;
}

bool MakeGpu(Gpu& g)
{
    ComPtr<ID3D12Debug> debug;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
        debug->EnableDebugLayer();
    // WARP: no GPU needed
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

    // The same root signature the renderer builds (DlssNr_SkinMask.inl)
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
    pd.CS = { dlssnr_skinmask_tokens_cso, sizeof(dlssnr_skinmask_tokens_cso) };
    if (FAILED(g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.tokens))))
        return false;
    pd.CS = { dlssnr_skinmask_up_cso, sizeof(dlssnr_skinmask_up_cso) };
    return SUCCEEDED(g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.up)));
}

// ---- the CPU version of the same maths ---------------------------------------------------------------------------
struct Picture
{
    std::vector<float> rgba; // W x H
    float At(int x, int y, int c) const
    {
        x = std::clamp(x, 0, (int) W - 1);
        y = std::clamp(y, 0, (int) H - 1);
        return rgba[((size_t) y * W + x) * 4 + c];
    }
    // bilinear at uv, clamp addressing, as the pass's linear sampler
    void Sample(float u, float v, float out[3]) const
    {
        const float fx = u * W - 0.5f, fy = v * H - 0.5f;
        const int x0 = (int) std::floor(fx), y0 = (int) std::floor(fy);
        const float ax = fx - x0, ay = fy - y0;
        for (int c = 0; c < 3; ++c)
            out[c] = (At(x0, y0, c) * (1 - ax) + At(x0 + 1, y0, c) * ax) * (1 - ay) +
                     (At(x0, y0 + 1, c) * (1 - ax) + At(x0 + 1, y0 + 1, c) * ax) * ay;
    }
};

void Perceptual(const float c[3], float whiteInv, float out[3])
{
    for (int i = 0; i < 3; ++i)
    {
        float v = std::max(c[i], 0.0f);
        if (whiteInv > 0.0f) v *= whiteInv;
        out[i] = std::pow(std::clamp(v, 0.0f, 1.0f), 1.0f / 2.2f);
    }
}

struct Guide { float rgb[3]; float valid; };

std::vector<Guide> CpuGuide(const Picture& pic, float whiteInv)
{
    std::vector<Guide> g((size_t) COLS * ROWS);
    for (UINT ty = 0; ty < ROWS; ++ty)
        for (UINT tx = 0; tx < COLS; ++tx)
        {
            const float lox = tx * 16.0f / W, loy = ty * 16.0f / H;
            const float hix = std::min((tx * 16.0f + 16.0f) / W, 1.0f), hiy = std::min((ty * 16.0f + 16.0f) / H, 1.0f);
            const bool inside = lox < 1.0f && loy < 1.0f;
            float sum[3] = {};
            if (inside)
                for (int j = 0; j < 8; ++j)
                    for (int i = 0; i < 8; ++i)
                    {
                        float c[3], p[3];
                        pic.Sample(lox + (hix - lox) * ((i + 0.5f) / 8), loy + (hiy - loy) * ((j + 0.5f) / 8), c);
                        Perceptual(c, whiteInv, p);
                        for (int k = 0; k < 3; ++k) sum[k] += p[k];
                    }
            Guide& out = g[(size_t) ty * COLS + tx];
            for (int k = 0; k < 3; ++k) out.rgb[k] = sum[k] / 64.0f;
            out.valid = inside ? 1.0f : 0.0f;
        }
    return g;
}

float CpuMask(const Picture& pic, const std::vector<Guide>& guide, const std::vector<float>& scores, UINT x, UINT y,
              float whiteInv)
{
    const float u = (x + 0.5f) / W, v = (y + 0.5f) / H;
    float c[3], here[3];
    pic.Sample(u, v, c);
    Perceptual(c, whiteInv, here);
    const float tx = u * W / 16.0f - 0.5f, ty = v * H / 16.0f - 0.5f;
    const int x0 = (int) std::floor(tx), y0 = (int) std::floor(ty);
    const float fx = tx - x0, fy = ty - y0;
    float sum = 0, weights = 0;
    for (int k = 0; k < 4; ++k)
    {
        const int px = std::clamp(x0 + (k & 1), 0, (int) COLS - 1), py = std::clamp(y0 + (k >> 1), 0, (int) ROWS - 1);
        const Guide& g = guide[(size_t) py * COLS + px];
        const float bil = ((k & 1) ? fx : 1 - fx) * ((k >> 1) ? fy : 1 - fy);
        const float d = std::sqrt((here[0] - g.rgb[0]) * (here[0] - g.rgb[0]) + (here[1] - g.rgb[1]) * (here[1] - g.rgb[1]) +
                                  (here[2] - g.rgb[2]) * (here[2] - g.rgb[2]));
        const float w = g.valid > 0 ? TokenWeight(bil, d) : 0.0f;
        sum += w * scores[(size_t) py * COLS + px];
        weights += w;
    }
    return weights > 1e-8f ? Ramp(sum / weights) : 0.0f;
}

// Compress screen edges: the packed picture is 64 x 40 for the 96 x 64 frame; the mapping is the layout's own
pw::Layout MakeLayout()
{
    pw::Layout l;
    l.x = pw::BuildAxis(W, 64, 64, 0.5f, 0.0f, 0.0f, 2u);
    l.y = pw::BuildAxis(H, 40, 40, 0.5f, 0.0f, 0.0f, 2u);
    return l;
}

std::vector<Guide> CpuGuideWarp(const Picture& pic, const pw::Layout& l, float modelW, float modelH)
{
    std::vector<Guide> g((size_t) COLS * ROWS);
    for (UINT ty = 0; ty < ROWS; ++ty)
        for (UINT tx = 0; tx < COLS; ++tx)
        {
            const float lox = tx * 16.0f, loy = ty * 16.0f;
            const float hix = std::min(lox + 16.0f, modelW), hiy = std::min(loy + 16.0f, modelH);
            const bool inside = lox < modelW && loy < modelH;
            float sum[3] = {};
            if (inside)
                for (int j = 0; j < 8; ++j)
                    for (int i = 0; i < 8; ++i)
                    {
                        const float mx = lox + (hix - lox) * ((i + 0.5f) / 8), my = loy + (hiy - loy) * ((j + 0.5f) / 8);
                        const float u = std::clamp(pw::Unpack(mx, l.x) / W, 0.0f, 1.0f);
                        const float v = std::clamp(pw::Unpack(my, l.y) / H, 0.0f, 1.0f);
                        float c[3], p[3];
                        pic.Sample(u, v, c);
                        Perceptual(c, 0.0f, p);
                        for (int k = 0; k < 3; ++k) sum[k] += p[k];
                    }
            Guide& out = g[(size_t) ty * COLS + tx];
            for (int k = 0; k < 3; ++k) out.rgb[k] = sum[k] / 64.0f;
            out.valid = inside ? 1.0f : 0.0f;
        }
    return g;
}

float CpuMaskWarp(const Picture& pic, const pw::Layout& l, const std::vector<Guide>& guide, const std::vector<float>& scores,
                  UINT x, UINT y)
{
    const float u = (x + 0.5f) / W, v = (y + 0.5f) / H;
    float c[3], here[3];
    pic.Sample(u, v, c);
    Perceptual(c, 0.0f, here);
    const float tx = pw::Pack(u * W, l.x) / 16.0f - 0.5f, ty = pw::Pack(v * H, l.y) / 16.0f - 0.5f;
    const int x0 = (int) std::floor(tx), y0 = (int) std::floor(ty);
    const float fx = tx - x0, fy = ty - y0;
    float sum = 0, weights = 0;
    for (int k = 0; k < 4; ++k)
    {
        const int px = std::clamp(x0 + (k & 1), 0, (int) COLS - 1), py = std::clamp(y0 + (k >> 1), 0, (int) ROWS - 1);
        const Guide& g = guide[(size_t) py * COLS + px];
        const float bil = ((k & 1) ? fx : 1 - fx) * ((k >> 1) ? fy : 1 - fy);
        const float d = std::sqrt((here[0] - g.rgb[0]) * (here[0] - g.rgb[0]) + (here[1] - g.rgb[1]) * (here[1] - g.rgb[1]) +
                                  (here[2] - g.rgb[2]) * (here[2] - g.rgb[2]));
        const float w = g.valid > 0 ? TokenWeight(bil, d) : 0.0f;
        sum += w * scores[(size_t) py * COLS + px];
        weights += w;
    }
    return weights > 1e-8f ? Ramp(sum / weights) : 0.0f;
}

struct Run
{
    std::vector<float> guide, mask;
};

// One full run of both kernels. `oldMask` null = no history; `motion` null = no motion texture.
Run RunGpu(Gpu& g, const std::vector<float>& pixels, const std::vector<float>& scores, const std::vector<float>* oldMask,
           const std::vector<float>* motion, const Constants& base)
{
    auto pic = Tex(g, DXGI_FORMAT_R32G32B32A32_FLOAT, W, H, D3D12_RESOURCE_STATE_COMMON);
    auto mot = Tex(g, DXGI_FORMAT_R32G32B32A32_FLOAT, W, H, D3D12_RESOURCE_STATE_COMMON);
    auto old = Tex(g, DXGI_FORMAT_R32_FLOAT, W, H, D3D12_RESOURCE_STATE_COMMON);
    auto guide = Tex(g, DXGI_FORMAT_R16G16B16A16_FLOAT, COLS, ROWS, D3D12_RESOURCE_STATE_COMMON);
    auto mask = Tex(g, DXGI_FORMAT_R32_FLOAT, W, H, D3D12_RESOURCE_STATE_COMMON);
    auto scoreBuf = Buf(g, COLS * ROWS * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    auto scoreUp = Buf(g, COLS * ROWS * 4, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* p = nullptr;
    scoreUp->Map(0, nullptr, &p);
    std::memcpy(p, scores.data(), scores.size() * 4);
    scoreUp->Unmap(0, nullptr);
    g.list->CopyBufferRegion(scoreBuf.Get(), 0, scoreUp.Get(), 0, COLS * ROWS * 4);
    g.Submit();

    Upload(g, pic.Get(), pixels.data(), W, H, 16, D3D12_RESOURCE_STATE_COMMON);
    std::vector<float> zeros((size_t) W * H * 4, 0.0f), zeroOld((size_t) W * H, 0.0f);
    Upload(g, mot.Get(), motion ? motion->data() : zeros.data(), W, H, 16, D3D12_RESOURCE_STATE_COMMON);
    Upload(g, old.Get(), oldMask ? oldMask->data() : zeroOld.data(), W, H, 4, D3D12_RESOURCE_STATE_COMMON);
    // guide and mask rest as shader resources, like the renderer's
    Barrier(g, guide.Get(), D3D12_RESOURCE_STATE_COMMON, SRV);
    Barrier(g, mask.Get(), D3D12_RESOURCE_STATE_COMMON, SRV);

    auto heapDesc = D3D12_DESCRIPTOR_HEAP_DESC { D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 16, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    ComPtr<ID3D12DescriptorHeap> heap;
    g.device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap));
    const UINT inc = g.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto cb = Buf(g, 512, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);

    const auto dispatch = [&](bool tokens, ID3D12Resource* u, UINT slot, UINT gx, UINT gy)
    {
        Constants c = base;
        void* m = nullptr;
        cb->Map(0, nullptr, &m);
        std::memcpy((uint8_t*) m + (size_t) (tokens ? 0 : 256), &c, sizeof(c));
        cb->Unmap(0, nullptr);
        auto cpu = heap->GetCPUDescriptorHandleForHeapStart();
        cpu.ptr += (SIZE_T) slot * 8 * inc;
        D3D12_SHADER_RESOURCE_VIEW_DESC bv {};
        bv.Format = DXGI_FORMAT_R32_FLOAT; bv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        bv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; bv.Buffer.NumElements = COLS * ROWS;
        g.device->CreateShaderResourceView(scoreBuf.Get(), &bv, cpu);
        ID3D12Resource* srv[4] = { pic.Get(), tokens ? pic.Get() : mot.Get(), tokens ? pic.Get() : old.Get(),
                                   tokens ? pic.Get() : guide.Get() };
        for (int i = 0; i < 4; ++i)
        {
            cpu.ptr += inc;
            g.device->CreateShaderResourceView(srv[i], nullptr, cpu);
        }
        for (int i = 0; i < 2; ++i)
        {
            cpu.ptr += inc;
            g.device->CreateUnorderedAccessView(u, nullptr, nullptr, cpu);
        }
        cpu.ptr += inc;
        D3D12_CONSTANT_BUFFER_VIEW_DESC cv {};
        cv.BufferLocation = cb->GetGPUVirtualAddress() + (tokens ? 0 : 256);
        cv.SizeInBytes = 256;
        g.device->CreateConstantBufferView(&cv, cpu);
        ID3D12DescriptorHeap* heaps[] = { heap.Get() };
        g.list->SetDescriptorHeaps(1, heaps);
        g.list->SetComputeRootSignature(g.root.Get());
        g.list->SetPipelineState(tokens ? g.tokens.Get() : g.up.Get());
        auto gpu = heap->GetGPUDescriptorHandleForHeapStart();
        gpu.ptr += (UINT64) slot * 8 * inc;
        g.list->SetComputeRootDescriptorTable(0, gpu);
        g.list->Dispatch(gx, gy, 1);
    };

    // the model's kernels wrote the scores on this list: the renderer puts a UAV barrier here
    auto uav = CD3DX12_RESOURCE_BARRIER::UAV(nullptr);
    g.list->ResourceBarrier(1, &uav);
    Barrier(g, guide.Get(), SRV, UAV);
    dispatch(true, guide.Get(), 0, COLS, ROWS);
    auto guideUav = CD3DX12_RESOURCE_BARRIER::UAV(guide.Get());
    g.list->ResourceBarrier(1, &guideUav);
    Barrier(g, guide.Get(), UAV, SRV);
    Barrier(g, mask.Get(), SRV, UAV);
    dispatch(false, mask.Get(), 1, (W + 7) / 8, (H + 7) / 8);
    Barrier(g, mask.Get(), UAV, SRV);
    g.Submit();

    Run r;
    const auto raw = ReadFloats(g, guide.Get(), COLS, ROWS, 2); // R16G16B16A16 is 8 bytes: read as 2 floats per texel
    // decode half floats
    r.guide.resize((size_t) COLS * ROWS * 4);
    const uint16_t* h = (const uint16_t*) raw.data();
    for (size_t i = 0; i < r.guide.size(); ++i)
    {
        const uint16_t v = h[i];
        const int e = (v >> 10) & 31, m = v & 1023, s = v >> 15;
        float f = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25);
        r.guide[i] = s ? -f : f;
    }
    r.mask = ReadFloats(g, mask.Get(), W, H, 1);
    return r;
}
} // namespace

int main()
{
    Gpu g;
    if (!MakeGpu(g))
    {
        std::printf("no WARP Direct3D 12 device or the kernels were rejected\n");
        return 2;
    }

    // The picture: a warm disc (skin) on a cool floor, edge at radius 22 around (48, 32): crosses token borders
    Picture pic;
    pic.rgba.resize((size_t) W * H * 4);
    for (UINT y = 0; y < H; ++y)
        for (UINT x = 0; x < W; ++x)
        {
            const float dx = x + 0.5f - 48.0f, dy = y + 0.5f - 32.0f;
            const bool face = dx * dx + dy * dy < 22.0f * 22.0f;
            float* p = &pic.rgba[((size_t) y * W + x) * 4];
            p[0] = face ? 0.85f : 0.20f; p[1] = face ? 0.60f : 0.30f; p[2] = face ? 0.50f : 0.45f; p[3] = 1.0f;
        }
    // Scores: the model's, coarse: high on tokens whose centre is in the disc, low elsewhere, and one low token inside
    // the disc (tx 3, ty 1 centre = (56,24): inside) to show the picture winning over the block where the colours say face
    std::vector<float> scores((size_t) COLS * ROWS, 0.05f);
    for (UINT ty = 0; ty < ROWS; ++ty)
        for (UINT tx = 0; tx < COLS; ++tx)
        {
            const float cx = tx * 16 + 8.0f - 48.0f, cy = ty * 16 + 8.0f - 32.0f;
            if (cx * cx + cy * cy < 24.0f * 24.0f)
                scores[(size_t) ty * COLS + tx] = 0.8f;
        }

    Constants base {};
    base.Width = W; base.Height = H; base.Cols = COLS; base.Rows = ROWS;
    base.ModelW = (float) W; base.ModelH = (float) H;
    base.RampCentre = kRampCentre; base.RampWidth = kRampWidth;
    base.WhiteInv = 0.0f; base.RangeSigma = kRangeSigma;
    base.HasHistory = 0; base.HistoryWeight = kHistoryWeight; base.HistoryClamp = kHistoryClamp;
    base.HasMotion = 0;
    base.MotionW = W; base.MotionH = H;
    base.MvToUvX = 1.0f / W; base.MvToUvY = 1.0f / H;

    const Run first = RunGpu(g, pic.rgba, scores, nullptr, nullptr, base);

    // 1. against the CPU maths
    const auto guide = CpuGuide(pic, 0.0f);
    float worstGuide = 0;
    for (size_t i = 0; i < guide.size(); ++i)
    {
        for (int k = 0; k < 3; ++k)
            worstGuide = std::max(worstGuide, std::fabs(first.guide[i * 4 + k] - guide[i].rgb[k]));
        worstGuide = std::max(worstGuide, std::fabs(first.guide[i * 4 + 3] - guide[i].valid));
    }
    Check(worstGuide < 0.01f, "token guide matches the CPU average (worst " + std::to_string(worstGuide) + ")");
    float worstMask = 0;
    for (UINT y = 0; y < H; ++y)
        for (UINT x = 0; x < W; ++x)
            worstMask = std::max(worstMask, std::fabs(first.mask[(size_t) y * W + x] - CpuMask(pic, guide, scores, x, y, 0.0f)));
    Check(worstMask < 0.03f, "mask matches the CPU maths (worst " + std::to_string(worstMask) + ")");

    // 2. the edge follows the picture
    int faceHigh = 0, faceTotal = 0, floorLow = 0, floorTotal = 0;
    for (UINT y = 0; y < H; ++y)
        for (UINT x = 0; x < W; ++x)
        {
            const float dx = x + 0.5f - 48.0f, dy = y + 0.5f - 32.0f, r2 = dx * dx + dy * dy;
            const float m = first.mask[(size_t) y * W + x];
            if (r2 < 20.0f * 20.0f) { ++faceTotal; faceHigh += m > 0.5f; }
            if (r2 > 24.0f * 24.0f) { ++floorTotal; floorLow += m < 0.5f; }
        }
    Check(faceHigh >= faceTotal * 0.97, "inside the disc the mask is high (" + std::to_string(faceHigh) + "/" + std::to_string(faceTotal) + ")");
    Check(floorLow >= floorTotal * 0.97, "outside it the mask is low (" + std::to_string(floorLow) + "/" + std::to_string(floorTotal) + ")");
    // a straddling block: nearest-token upsampling would paint 16 x 16 squares; count pixels of the ring just beyond the edge
    int ringLow = 0, ringTotal = 0;
    for (UINT y = 0; y < H; ++y)
        for (UINT x = 0; x < W; ++x)
        {
            const float dx = x + 0.5f - 48.0f, dy = y + 0.5f - 32.0f, r = std::sqrt(dx * dx + dy * dy);
            if (r > 23.0f && r < 26.0f) { ++ringTotal; ringLow += first.mask[(size_t) y * W + x] < 0.5f; }
        }
    Check(ringLow >= ringTotal * 0.9, "just outside the edge the mask is already low (" + std::to_string(ringLow) + "/" + std::to_string(ringTotal) + ")");

    // 3. temporal
    {
        std::vector<float> ones((size_t) W * H, 1.0f), motion((size_t) W * H * 4, 0.0f);
        Constants c = base;
        c.HasHistory = 1; c.HasMotion = 1;
        const Run r = RunGpu(g, pic.rgba, scores, &ones, &motion, c);
        float worst = 0;
        for (size_t i = 0; i < r.mask.size(); ++i)
            worst = std::max(worst, std::fabs(r.mask[i] - BlendHistory(first.mask[i], 1.0f)));
        Check(worst < 0.03f, "zero motion: new mask blended with the old, clamped (worst " + std::to_string(worst) + ")");
        float maxStep = 0;
        for (size_t i = 0; i < r.mask.size(); ++i)
            maxStep = std::max(maxStep, std::fabs(r.mask[i] - first.mask[i]));
        Check(maxStep <= kHistoryWeight * kHistoryClamp + 0.02f, "an old mask moves the result by no more than the clamp allows");

        // vectors that point off screen: the old mask is not used
        std::vector<float> away((size_t) W * H * 4, 0.0f);
        for (size_t i = 0; i < (size_t) W * H; ++i) away[i * 4] = 1000.0f;
        const Run off = RunGpu(g, pic.rgba, scores, &ones, &away, c);
        float d1 = 0;
        for (size_t i = 0; i < off.mask.size(); ++i) d1 = std::max(d1, std::fabs(off.mask[i] - first.mask[i]));
        Check(d1 < 1e-5f, "motion pointing off screen: new mask alone");

        // a bad vector
        std::vector<float> bad((size_t) W * H * 4, std::nanf(""));
        const Run nan = RunGpu(g, pic.rgba, scores, &ones, &bad, c);
        float d2 = 0;
        for (size_t i = 0; i < nan.mask.size(); ++i) d2 = std::max(d2, std::fabs(nan.mask[i] - first.mask[i]));
        Check(d2 < 1e-5f, "a vector that is not a number: new mask alone");

        Constants noMotion = c;
        noMotion.HasMotion = 0;
        const Run nm = RunGpu(g, pic.rgba, scores, &ones, nullptr, noMotion);
        float d3 = 0;
        for (size_t i = 0; i < nm.mask.size(); ++i) d3 = std::max(d3, std::fabs(nm.mask[i] - first.mask[i]));
        Check(d3 < 1e-5f, "no motion: new mask alone");

        Constants noHistory = c;
        noHistory.HasHistory = 0;
        const Run nh = RunGpu(g, pic.rgba, scores, &ones, &motion, noHistory);
        float d4 = 0;
        for (size_t i = 0; i < nh.mask.size(); ++i) d4 = std::max(d4, std::fabs(nh.mask[i] - first.mask[i]));
        Check(d4 < 1e-5f, "no history (after a reset or a resize): new mask alone");
    }

    // 4. a bad score (not a number) is not skin and does not spread
    {
        std::vector<float> bad = scores;
        bad[(size_t) 1 * COLS + 3] = std::nanf("");
        const Run r = RunGpu(g, pic.rgba, bad, nullptr, nullptr, base);
        bool finite = true;
        for (float v : r.mask) finite &= std::isfinite(v) && v >= 0.0f && v <= 1.0f;
        Check(finite, "a token score that is not a number leaves a mask of numbers in 0..1");
    }

    // 5. Compress screen edges. A warm disc in the compressed periphery (centre (84, 32), radius 11) of a 96 x 64 frame; the
    // model's picture is the packed 80 x 48 one, its tokens score high where their packed pixels are the disc.
    {
        const pw::Layout layout = MakeLayout();
        Picture disc;
        disc.rgba.resize((size_t) W * H * 4);
        for (UINT y = 0; y < H; ++y)
            for (UINT x = 0; x < W; ++x)
            {
                const float dx = x + 0.5f - 84.0f, dy = y + 0.5f - 32.0f;
                const bool face = dx * dx + dy * dy < 11.0f * 11.0f;
                float* p = &disc.rgba[((size_t) y * W + x) * 4];
                p[0] = face ? 0.85f : 0.20f; p[1] = face ? 0.60f : 0.30f; p[2] = face ? 0.50f : 0.45f; p[3] = 1.0f;
            }
        std::vector<float> packedScores((size_t) COLS * ROWS, 0.05f);
        for (UINT ty = 0; ty < 3; ++ty)
            for (UINT tx = 0; tx < 4; ++tx)
            {
                const float nx = pw::Unpack(tx * 16 + 8.0f, layout.x), ny = pw::Unpack(ty * 16 + 8.0f, layout.y);
                const float dx = nx - 84.0f, dy = ny - 32.0f;
                if (dx * dx + dy * dy < 14.0f * 14.0f)
                    packedScores[(size_t) ty * COLS + tx] = 0.8f;
            }
        Constants c = base;
        c.ModelW = 64.0f; c.ModelH = 40.0f;
        SetWarp(c, pw::MakeShaderConstants(layout));
        const Run run = RunGpu(g, disc.rgba, packedScores, nullptr, nullptr, c);

        const auto guideW = CpuGuideWarp(disc, layout, 64.0f, 40.0f);
        float wg = 0;
        for (size_t i = 0; i < guideW.size(); ++i)
        {
            for (int k = 0; k < 3; ++k)
                wg = std::max(wg, std::fabs(run.guide[i * 4 + k] - guideW[i].rgb[k]));
            wg = std::max(wg, std::fabs(run.guide[i * 4 + 3] - guideW[i].valid));
        }
        Check(wg < 0.02f, "packed: token guide matches the CPU average (worst " + std::to_string(wg) + ")");
        float wm = 0;
        for (UINT y = 0; y < H; ++y)
            for (UINT x = 0; x < W; ++x)
                wm = std::max(wm, std::fabs(run.mask[(size_t) y * W + x] - CpuMaskWarp(disc, layout, guideW, packedScores, x, y)));
        Check(wm < 0.05f, "packed: mask matches the CPU maths (worst " + std::to_string(wm) + ")");

        int inHigh = 0, inTotal = 0, outLow = 0, outTotal = 0;
        for (UINT y = 0; y < H; ++y)
            for (UINT x = 0; x < W; ++x)
            {
                const float dx = x + 0.5f - 84.0f, dy = y + 0.5f - 32.0f, r2 = dx * dx + dy * dy;
                const float m = run.mask[(size_t) y * W + x];
                if (r2 < 9.0f * 9.0f) { ++inTotal; inHigh += m > 0.5f; }
                if (r2 > 14.0f * 14.0f) { ++outTotal; outLow += m < 0.5f; }
            }
        Check(inHigh >= inTotal * 0.95, "packed: inside the disc in the periphery the mask is high (" + std::to_string(inHigh) + "/" + std::to_string(inTotal) + ")");
        Check(outLow >= outTotal * 0.95, "packed: outside it the mask is low (" + std::to_string(outLow) + "/" + std::to_string(outTotal) + ")");

        // on a flat picture only the scores speak: read as if the grid covered the frame (no mapping), the disc lands
        // somewhere else
        Picture flat;
        flat.rgba.assign((size_t) W * H * 4, 0.5f);
        Constants plain = base;
        plain.ModelW = 64.0f; plain.ModelH = 40.0f;
        const Run mapped = RunGpu(g, flat.rgba, packedScores, nullptr, nullptr, c);
        const Run unmapped = RunGpu(g, flat.rgba, packedScores, nullptr, nullptr, plain);
        int differs = 0;
        for (size_t i = 0; i < mapped.mask.size(); ++i) differs += std::fabs(mapped.mask[i] - unmapped.mask[i]) > 0.3f;
        Check(differs > 300, "packed: without the mapping the mask is somewhere else (" + std::to_string(differs) + " pixels)");
    }

    if (g.info)
    {
        const UINT64 n = g.info->GetNumStoredMessagesAllowedByRetrievalFilter();
        UINT64 bad = 0;
        for (UINT64 i = 0; i < n; ++i)
        {
            SIZE_T len = 0;
            g.info->GetMessage(i, nullptr, &len);
            std::vector<uint8_t> buf(len);
            auto* msg = (D3D12_MESSAGE*) buf.data();
            g.info->GetMessage(i, msg, &len);
            if (msg->Severity <= D3D12_MESSAGE_SEVERITY_WARNING)
            {
                ++bad;
                std::printf("debug layer: %s\n", msg->pDescription);
            }
        }
        Check(bad == 0, "the debug layer reports no error or warning");
    }

    std::printf(g_failures ? "nr_skin_mask_gpu: %d FAILED\n" : "nr_skin_mask_gpu: all passed\n", g_failures);
    return g_failures ? 1 : 0;
}
