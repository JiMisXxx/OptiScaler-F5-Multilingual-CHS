// WARP Direct3D 12 test of the per-region look's control texture pass (precompile/dlssnr_controlmask.hlsl, as committed
// in dlssnr_controlmask_Shader.h), against a CPU version of the same maths (DlssNr_RegionLook.h):
//   - no held mask: every texel is R = A = 255 with G / B at the Rest values,
//   - a held mask of another size (bilinear, edge clamped): G / B follow lerp(rest, skin, mask) within one 8-bit step,
//   - a mask with not-a-number and out-of-range values reads as none / clamped,
//   - the user's slider survives the whole trip: stored G, times the cap, is the slider within one 8-bit step,
//   - with the debug layer on (when installed) the runtime reports no error or warning.
//   - Compress screen edges: the model's picture is the packed one and the held mask is on the native screen. Each texel
//     is unpacked to a native uv (pw::Unpack, the PeripheralWarp mapping the skin mask pass uses too) before the mask is
//     read. Both curves, a layout off centre, a mask of another size, and the unpacked cases next to them unchanged.
// It uses the skin mask pass's root signature (the renderer builds the control pass on it).
//
// Build (vcvars64, from the repo root):
//   cl /nologo /std:c++20 /EHsc /W3 /I. /IOptiScaler tests\nr_region_look_gpu.cpp /link d3d12.lib dxgi.lib
// Optional bit-identity check against the kernel as it was before the packed mapping: add /DREGION_LOOK_OLD_BLOB="path"
// (quote it for the include) with that older dlssnr_controlmask_Shader.h; every unpacked case then has to match it byte
// for byte.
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

#include "../OptiScaler/shaders/dlssnr/DlssNr_RegionLook.h"
#include "../OptiScaler/shaders/dlssnr/DlssNr_SkinMask.h"
#include "../external/peripheral_warp/SpatialWarp.h"
#include "../OptiScaler/shaders/dlssnr/precompile/dlssnr_controlmask_Shader.h"
#ifdef REGION_LOOK_OLD_BLOB
#define dlssnr_controlmask_cso old_controlmask_cso
#include REGION_LOOK_OLD_BLOB
#undef dlssnr_controlmask_cso
#endif

using Microsoft::WRL::ComPtr;
using namespace DlssNrRegionLook;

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
    ComPtr<ID3D12PipelineState> psoOld; // the kernel before the packed mapping (only with REGION_LOOK_OLD_BLOB)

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
    pd.CS = { dlssnr_controlmask_cso, sizeof(dlssnr_controlmask_cso) };
    if (FAILED(g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso))))
        return false;
#ifdef REGION_LOOK_OLD_BLOB
    pd.CS = { old_controlmask_cso, sizeof(old_controlmask_cso) };
    if (FAILED(g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.psoOld))))
        return false;
#endif
    return true;
}

// Runs the pass the way the renderer does (DlssNr_RegionLook.inl, DispatchControlMask) and reads the texture back.
// mask = null: no held mask (the 1x1 stand-in sits at t3). packed = the layout of Compress screen edges (the texture is
// then the packed picture), null for the plain case. oldKernel runs the kernel from before the packed mapping.
std::vector<uint8_t> Run(Gpu& g, UINT w, UINT h, const Ratios& r, const std::vector<float>* mask, UINT mw, UINT mh,
                         const pw::Layout* packed = nullptr, bool oldKernel = false)
{
    auto out = Tex(g, DXGI_FORMAT_R8G8B8A8_UNORM, w, h, UAV);
    auto dummy = Tex(g, DXGI_FORMAT_R32_FLOAT, 1, 1, UAV);
    ComPtr<ID3D12Resource> held;
    if (mask != nullptr)
    {
        held = Tex(g, DXGI_FORMAT_R32_FLOAT, mw, mh, SRV);
        Upload(g, held.Get(), mask->data(), mw, mh, 4, SRV);
    }
    Barrier(g, dummy.Get(), UAV, SRV);

    Constants c {};
    c.Width = w;
    c.Height = h;
    if (mask != nullptr)
    {
        c.HasMask = 1;
        c.MaskW = mw;
        c.MaskH = mh;
    }
    c.ToneRest = r.toneRest;
    c.ToneSkin = r.toneSkin;
    c.StructureRest = r.structureRest;
    c.StructureSkin = r.structureSkin;
    if (packed != nullptr)
        DlssNrSkinMask::SetWarp(c, pw::MakeShaderConstants(*packed));

    auto cb = Buf(g, sizeof(Constants), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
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

    // the renderer's views: t0 a null buffer view, t1..t4 the stand-in except t3 = the held mask (or the stand-in)
    D3D12_SHADER_RESOURCE_VIEW_DESC buffer {};
    buffer.Format = DXGI_FORMAT_R32_FLOAT;
    buffer.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    buffer.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    buffer.Buffer.NumElements = 1;
    g.device->CreateShaderResourceView(nullptr, &buffer, cpu(0));
    for (UINT i = 0; i < 4; ++i)
    {
        ID3D12Resource* res = i == 2 && held != nullptr ? held.Get() : dummy.Get();
        D3D12_SHADER_RESOURCE_VIEW_DESC sv {};
        sv.Format = DXGI_FORMAT_R32_FLOAT;
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sv.Texture2D.MipLevels = 1;
        g.device->CreateShaderResourceView(res, &sv, cpu(1 + i));
    }
    for (UINT i = 0; i < 2; ++i)
        g.device->CreateUnorderedAccessView(out.Get(), nullptr, nullptr, cpu(5 + i));
    D3D12_CONSTANT_BUFFER_VIEW_DESC cv {};
    cv.BufferLocation = cb->GetGPUVirtualAddress();
    cv.SizeInBytes = 256;
    g.device->CreateConstantBufferView(&cv, cpu(7));

    ID3D12DescriptorHeap* heaps[] = { heap.Get() };
    g.list->SetDescriptorHeaps(1, heaps);
    g.list->SetComputeRootSignature(g.root.Get());
    g.list->SetPipelineState(oldKernel && g.psoOld != nullptr ? g.psoOld.Get() : g.pso.Get());
    g.list->SetComputeRootDescriptorTable(0, heap->GetGPUDescriptorHandleForHeapStart());
    g.list->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
    Barrier(g, out.Get(), UAV, SRV);
    g.Submit();
    return ReadBytes(g, out.Get(), w, h);
}

// CPU version: bilinear of the mask at the texel centre, clamp addressing; not-a-number reads as 0
float CpuMaskUv(const std::vector<float>& m, UINT mw, UINT mh, float u, float v0)
{
    const float px = u * mw - 0.5f, py = v0 * mh - 0.5f;
    const int x0 = (int) std::floor(px), y0 = (int) std::floor(py);
    const float fx = px - x0, fy = py - y0;
    const auto at = [&](int ix, int iy)
    {
        return m[(size_t) std::clamp(iy, 0, (int) mh - 1) * mw + (size_t) std::clamp(ix, 0, (int) mw - 1)];
    };
    const float a = at(x0, y0), b = at(x0 + 1, y0), c = at(x0, y0 + 1), d = at(x0 + 1, y0 + 1);
    const float v = (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
    return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
}
float CpuMask(const std::vector<float>& m, UINT mw, UINT mh, UINT x, UINT y, UINT w, UINT h)
{
    return CpuMaskUv(m, mw, mh, (x + 0.5f) / w, (y + 0.5f) / h);
}

// The packed texel (x, y) of a layout: the native uv the mask is read at (pw::Unpack of the texel centre)
void NativeUv(const pw::Layout& l, UINT x, UINT y, float& u, float& v)
{
    u = std::clamp(pw::Unpack(x + 0.5f, l.x) / l.x.nativeExtent, 0.0f, 1.0f);
    v = std::clamp(pw::Unpack(y + 0.5f, l.y) / l.y.nativeExtent, 0.0f, 1.0f);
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

    // The user's sliders: tone 1.4, structure 1.0; skin takes half the tone and a quarter of the structure, the rest all
    const Ratios r = MakeRatios(1.4f, 1.0f, 0.5f, 0.25f, 1.0f, 1.0f, kCap);

    // 1. No held mask: flat at the Rest values
    {
        const UINT w = 33, h = 21;
        const auto px = Run(g, w, h, r, nullptr, 0, 0);
        bool ok = true;
        for (UINT i = 0; i < w * h; ++i)
            ok = ok && px[i * 4] == 255 && px[i * 4 + 3] == 255 && Within1(px[i * 4 + 1], Quantize(r.toneRest)) &&
                 Within1(px[i * 4 + 2], Quantize(r.structureRest));
        Check(ok, "no held mask: every texel is R=A=255 with G / B at the Rest values");
        // the user's slider survives the trip: stored G times the cap is the slider within one 8-bit step
        Check(std::fabs(Effective(px[1]) - 1.4f) <= 0.0125f && std::fabs(Effective(px[2]) - 1.0f) <= 0.0125f,
              "the stored values give the sliders back (tone 1.4, structure 1.0) within one 8-bit step");
    }

    // 2. A held mask of another size: left third 0, right third 1, a ramp between
    {
        const UINT w = 40, h = 24, mw = 16, mh = 12;
        std::vector<float> m((size_t) mw * mh);
        for (UINT y = 0; y < mh; ++y)
            for (UINT x = 0; x < mw; ++x)
                m[(size_t) y * mw + x] = std::clamp(((float) x - 5.0f) / 6.0f, 0.0f, 1.0f);
        const auto px = Run(g, w, h, r, &m, mw, mh);
        int worst = 0;
        for (UINT y = 0; y < h; ++y)
            for (UINT x = 0; x < w; ++x)
            {
                const Texel t = TexelFor(r, CpuMask(m, mw, mh, x, y, w, h));
                const size_t i = ((size_t) y * w + x) * 4;
                worst = std::max({ worst, std::abs((int) px[i + 1] - (int) Quantize(t.g)),
                                   std::abs((int) px[i + 2] - (int) Quantize(t.b)) });
                if (px[i] != 255 || px[i + 3] != 255)
                    worst = 99;
            }
        Check(worst <= 1, "held mask 16x12 onto 40x24: G / B match the CPU lerp within one step (worst " +
                              std::to_string(worst) + ")");
        // left edge is the rest, right edge the skin
        const size_t left = 1, right = ((size_t) 5 * w + (w - 1)) * 4;
        Check(Within1(px[left * 4 + 1], Quantize(r.toneRest)) && Within1(px[right + 1], Quantize(r.toneSkin)) &&
                  Within1(px[right + 2], Quantize(r.structureSkin)),
              "far left takes the Rest values, far right the Skin values");
    }

    // 3. Not-a-number and out-of-range values in the held mask
    {
        const UINT w = 8, h = 8, mw = 4, mh = 4;
        std::vector<float> m((size_t) mw * mh, 0.0f);
        m[0] = std::numeric_limits<float>::quiet_NaN();
        m[5] = 7.0f;
        m[10] = -3.0f;
        const auto px = Run(g, w, h, r, &m, mw, mh);
        bool inRange = true;
        for (UINT i = 0; i < w * h; ++i)
            inRange = inRange && px[i * 4 + 1] >= std::min(Quantize(r.toneSkin), Quantize(r.toneRest)) &&
                      px[i * 4 + 1] <= std::max(Quantize(r.toneSkin), Quantize(r.toneRest));
        Check(inRange, "bad mask values never push G outside the rest..skin range");
    }

    // 3b. The unpacked cases are bit for bit what the kernel gave before the packed mapping existed
#ifdef REGION_LOOK_OLD_BLOB
    {
        const UINT w = 40, h = 24, mw = 16, mh = 12;
        std::vector<float> m((size_t) mw * mh);
        for (UINT y = 0; y < mh; ++y)
            for (UINT x = 0; x < mw; ++x)
                m[(size_t) y * mw + x] = std::clamp(((float) x - 5.0f) / 6.0f, 0.0f, 1.0f);
        Check(Run(g, w, h, r, &m, mw, mh) == Run(g, w, h, r, &m, mw, mh, nullptr, true),
              "unpacked, held mask: identical to the kernel before the packed mapping");
        Check(Run(g, 33, 21, r, nullptr, 0, 0) == Run(g, 33, 21, r, nullptr, 0, 0, nullptr, true),
              "unpacked, no held mask: identical to the kernel before the packed mapping");
        m[0] = std::numeric_limits<float>::quiet_NaN();
        m[5] = 7.0f;
        Check(Run(g, w, h, r, &m, mw, mh) == Run(g, w, h, r, &m, mw, mh, nullptr, true),
              "unpacked, bad mask values: identical to the kernel before the packed mapping");
    }
#else
    std::printf("skip  bit-identity with the old kernel (build with /DREGION_LOOK_OLD_BLOB)\n");
#endif

    // 3c. Compress screen edges. A 96 x 64 native frame, the model's picture 64 x 40 (packed). The held mask is native: a soft
    // disc of skin in the compressed periphery (centre (84, 32), radius 11, a 2 pixel soft edge), made at the mask's own size.
    {
        const UINT W = 96, H = 64;
        const auto disc = [&](UINT mw, UINT mh)
        {
            std::vector<float> m((size_t) mw * mh);
            for (UINT y = 0; y < mh; ++y)
                for (UINT x = 0; x < mw; ++x)
                {
                    const float nx = (x + 0.5f) / mw * W - 84.0f, ny = (y + 0.5f) / mh * H - 32.0f;
                    m[(size_t) y * mw + x] = std::clamp(1.0f - (std::sqrt(nx * nx + ny * ny) - 11.0f) / 2.0f, 0.0f, 1.0f);
                }
            return m;
        };
        struct Case
        {
            const char* name;
            pw::Layout layout;
            UINT mw, mh;
        };
        const auto make = [&](uint32_t curve, float offX, float offY, float shiftX)
        {
            pw::Layout l;
            l.x = pw::BuildAxis(W, 64, 64, 0.5f, offX, shiftX, curve);
            l.y = pw::BuildAxis(H, 40, 40, 0.5f, offY, 0.0f, curve);
            return l;
        };
        const Case cases[] = {
            { "rational curve, centred, mask 24x16", make(2u, 0.0f, 0.0f, 0.0f), 24, 16 },
            { "smooth curve, centred, mask 24x16", make(3u, 0.0f, 0.0f, 0.0f), 24, 16 },
            { "rational curve, off centre (0.18, -0.12, shifted), mask 24x16", make(2u, 0.18f, -0.12f, 0.05f), 24, 16 },
            { "smooth curve, off centre (-0.2, 0.15, shifted), mask 24x16", make(3u, -0.2f, 0.15f, -0.06f), 24, 16 },
            { "smooth curve, centred, mask of the frame's own size 96x64", make(3u, 0.0f, 0.0f, 0.0f), 96, 64 },
            { "rational curve, centred, a small mask 7x5", make(2u, 0.0f, 0.0f, 0.0f), 7, 5 },
        };
        for (const Case& cs : cases)
        {
            const UINT tw = 64, th = 40;
            const auto m = disc(cs.mw, cs.mh);
            const auto px = Run(g, tw, th, r, &m, cs.mw, cs.mh, &cs.layout);
            const auto flat = Run(g, tw, th, r, &m, cs.mw, cs.mh); // the same mask read without the mapping
            int worst = 0, differs = 0;
            UINT skinInside = 0, insideTotal = 0;
            for (UINT y = 0; y < th; ++y)
                for (UINT x = 0; x < tw; ++x)
                {
                    float u, v;
                    NativeUv(cs.layout, x, y, u, v);
                    const Texel t = TexelFor(r, CpuMaskUv(m, cs.mw, cs.mh, u, v));
                    const size_t i = ((size_t) y * tw + x) * 4;
                    worst = std::max({ worst, std::abs((int) px[i + 1] - (int) Quantize(t.g)),
                                       std::abs((int) px[i + 2] - (int) Quantize(t.b)) });
                    if (px[i] != 255 || px[i + 3] != 255)
                        worst = 99;
                    differs += flat[i + 1] != px[i + 1];
                    // a texel whose native position is inside the disc's core is nearer the Skin values than the Rest ones (the
                    // core is smaller for a coarse mask, which blurs the disc)
                    const float nx = u * W - 84.0f, ny = v * H - 32.0f;
                    if (std::sqrt(nx * nx + ny * ny) < (cs.mw >= 24 ? 6.0f : 2.0f))
                    {
                        ++insideTotal;
                        skinInside += std::abs((int) px[i + 1] - (int) Quantize(r.toneSkin)) <
                                      std::abs((int) px[i + 1] - (int) Quantize(r.toneRest));
                    }
                }
            // 2 steps: the GPU's rsqrt on the smooth curve is not the CPU's sqrt
            Check(worst <= 2, std::string("packed, ") + cs.name + ": G / B match the CPU unpack + lerp (worst " +
                                  std::to_string(worst) + ")");
            Check(insideTotal >= 1 && skinInside == insideTotal,
                  std::string("packed, ") + cs.name + ": texels inside the native disc core take the Skin side (" +
                      std::to_string(skinInside) + "/" + std::to_string(insideTotal) + ")");
            Check(differs > 50, std::string("packed, ") + cs.name + ": differs from reading the mask unmapped (" +
                                    std::to_string(differs) + " texels)");
        }
    }

    // 4. The debug layer saw nothing wrong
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

    std::printf(g_failures == 0 ? "nr_region_look_gpu: all checks passed\n" : "nr_region_look_gpu: %d FAILED\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
