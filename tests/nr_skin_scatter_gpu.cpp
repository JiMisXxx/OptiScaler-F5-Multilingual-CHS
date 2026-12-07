// WARP Direct3D 12 test of the skin softening kernel (precompile/dlssnr_skinscatter.hlsl, as committed in
// dlssnr_skinscatter_Shader.h), run the way the renderer runs it (DlssNr_SkinScatter.inl) on the skin mask pass's root
// signature:
//   - a mask of 0 leaves every pixel bit for bit as it was, and so does strength 0 (the setting off never runs the pass at
//     all: the renderer's own off path is covered by the smoke test's decision rules),
//   - on a smooth picture with noise the output matches the CPU maths of DlssNr_SkinScatter.h (Combine, with the same
//     bilinear fetches) within a small tolerance, for the encoded and for the linear HDR case,
//   - a hard edge inside the mask keeps its step (the edge stop), a noisy flat patch gets quieter,
//   - taps over unmasked pixels do not pull their colour into the skin,
//   - with the debug layer on (when installed) the runtime reports no error or warning.
//
// Build (vcvars64, from the repo root):
//   cl /nologo /std:c++20 /EHsc /W3 /I. /IOptiScaler tests\nr_skin_scatter_gpu.cpp /link d3d12.lib dxgi.lib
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
#include <random>
#include <string>
#include <vector>

#include "../OptiScaler/shaders/dlssnr/DlssNr_SkinScatter.h"
#include "../OptiScaler/shaders/dlssnr/precompile/dlssnr_skinscatter_Shader.h"

using Microsoft::WRL::ComPtr;
using namespace DlssNrSkinScatter;

namespace
{
int g_failures = 0;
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
std::vector<uint8_t> ReadBytesUnused(Gpu& g, ID3D12Resource* tex, UINT w, UINT h)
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
    pd.CS = { dlssnr_skinscatter_cso, sizeof(dlssnr_skinscatter_cso) };
    return SUCCEEDED(g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso)));
}


// The float texture back as floats (left in the shader-resource state)
std::vector<float> ReadFloats(Gpu& g, ID3D12Resource* tex, UINT w, UINT h, UINT channels, D3D12_RESOURCE_STATES now)
{
    const UINT pitch = (w * channels * 4 + 255) & ~255u;
    auto rb = Buf(g, (UINT64) pitch * h, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    Barrier(g, tex, now, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst {}, src {};
    dst.pResource = rb.Get(); dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Footprint = { tex->GetDesc().Format, w, h, 1, pitch };
    src.pResource = tex; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Barrier(g, tex, D3D12_RESOURCE_STATE_COPY_SOURCE, now);
    g.Submit();
    std::vector<float> out((size_t) w * h * channels);
    uint8_t* p = nullptr;
    rb->Map(0, nullptr, (void**) &p);
    for (UINT y = 0; y < h; ++y)
        std::memcpy(&out[(size_t) y * w * channels], p + (size_t) y * pitch, (size_t) w * channels * 4);
    rb->Unmap(0, nullptr);
    return out;
}

// What the renderer's DispatchSkinScatter does: picture (t0) and mask (t1) in the shader-resource state, the output in the
// unordered-access state; returns the output as RGBA floats
std::vector<float> Run(Gpu& g, UINT w, UINT h, const std::vector<float>& rgba, const std::vector<float>& mask,
                       const Constants& c)
{
    auto picture = Tex(g, DXGI_FORMAT_R32G32B32A32_FLOAT, w, h, SRV);
    Upload(g, picture.Get(), rgba.data(), w, h, 16, SRV);
    auto maskTex = Tex(g, DXGI_FORMAT_R32_FLOAT, w, h, SRV);
    Upload(g, maskTex.Get(), mask.data(), w, h, 4, SRV);
    auto out = Tex(g, DXGI_FORMAT_R32G32B32A32_FLOAT, w, h, D3D12_RESOURCE_STATE_COMMON);
    Barrier(g, out.Get(), D3D12_RESOURCE_STATE_COMMON, UAV);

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

    ID3D12Resource* const srvs[5] = { picture.Get(), maskTex.Get(), picture.Get(), picture.Get(), picture.Get() };
    for (UINT i = 0; i < 5; ++i)
        g.device->CreateShaderResourceView(srvs[i], nullptr, cpu(i));
    g.device->CreateUnorderedAccessView(out.Get(), nullptr, nullptr, cpu(5));
    g.device->CreateUnorderedAccessView(out.Get(), nullptr, nullptr, cpu(6));
    D3D12_CONSTANT_BUFFER_VIEW_DESC cv {};
    cv.BufferLocation = cb->GetGPUVirtualAddress();
    cv.SizeInBytes = 256;
    g.device->CreateConstantBufferView(&cv, cpu(7));

    ID3D12DescriptorHeap* heaps[] = { heap.Get() };
    g.list->SetDescriptorHeaps(1, heaps);
    g.list->SetComputeRootSignature(g.root.Get());
    g.list->SetPipelineState(g.pso.Get());
    g.list->SetComputeRootDescriptorTable(0, heap->GetGPUDescriptorHandleForHeapStart());
    g.list->Dispatch((c.Width + 7) / 8, (c.Height + 7) / 8, 1);
    return ReadFloats(g, out.Get(), w, h, 4, UAV);
}

// ---- the CPU reference: the shader's fetches (bilinear, clamped to the active rectangle) and DlssNrSkinScatter::Combine
struct Image
{
    UINT w, h;
    const std::vector<float>* rgba;
    const std::vector<float>* mask;
};

float Texel(const Image& im, int x, int y, int c)
{
    x = std::clamp(x, 0, (int) im.w - 1);
    y = std::clamp(y, 0, (int) im.h - 1);
    return (*im.rgba)[((size_t) y * im.w + x) * 4 + c];
}
float MaskTexel(const Image& im, int x, int y)
{
    x = std::clamp(x, 0, (int) im.w - 1);
    y = std::clamp(y, 0, (int) im.h - 1);
    return (*im.mask)[(size_t) y * im.w + x];
}
// Bilinear at a pixel-centre coordinate, clamped to the active rectangle like the shader
template <class F> float Bilinear(const Image& im, float px, float py, F texel)
{
    px = std::clamp(px, 0.5f, (float) im.w - 0.5f) - 0.5f;
    py = std::clamp(py, 0.5f, (float) im.h - 0.5f) - 0.5f;
    const int x0 = (int) std::floor(px), y0 = (int) std::floor(py);
    const float fx = px - x0, fy = py - y0;
    return (texel(x0, y0) * (1 - fx) + texel(x0 + 1, y0) * fx) * (1 - fy) +
           (texel(x0, y0 + 1) * (1 - fx) + texel(x0 + 1, y0 + 1) * fx) * fy;
}
Rgb Enc(Rgb v, float whiteInv)
{
    v = { std::max(v.r, 0.0f), std::max(v.g, 0.0f), std::max(v.b, 0.0f) };
    if (whiteInv > 0.0f)
        v = { std::sqrt(v.r * whiteInv), std::sqrt(v.g * whiteInv), std::sqrt(v.b * whiteInv) };
    return v;
}
Rgb Fetch(const Image& im, float px, float py, float whiteInv)
{
    return Enc({ Bilinear(im, px, py, [&](int x, int y) { return Texel(im, x, y, 0); }),
                 Bilinear(im, px, py, [&](int x, int y) { return Texel(im, x, y, 1); }),
                 Bilinear(im, px, py, [&](int x, int y) { return Texel(im, x, y, 2); }) },
               whiteInv);
}
float MaskAt(const Image& im, float px, float py)
{
    return Bilinear(im, px, py, [&](int x, int y) { return MaskTexel(im, x, y); });
}

std::vector<float> Reference(const Image& im, const Constants& c)
{
    std::vector<float> out((size_t) im.w * im.h * 4);
    for (UINT y = 0; y < im.h; ++y)
        for (UINT x = 0; x < im.w; ++x)
        {
            float* o = &out[((size_t) y * im.w + x) * 4];
            const float cx = x + 0.5f, cy = y + 0.5f;
            const Rgb source { Texel(im, x, y, 0), Texel(im, x, y, 1), Texel(im, x, y, 2) };
            const float here = MaskAt(im, cx, cy);
            const float k = std::clamp(here * c.Strength, 0.0f, 1.0f);
            o[3] = Texel(im, x, y, 3);
            if (here < c.MaskFloor || k <= 0.0f)
            {
                o[0] = source.r; o[1] = source.g; o[2] = source.b;
                continue;
            }
            const Rgb pixel = Enc(source, c.WhiteInv);
            const float offs[3] = { -1.5f, 0.0f, 1.5f }, wts[3] = { 0.4f, 0.2f, 0.4f };
            Rgb low { 0, 0, 0 };
            float lowWeight = 0.0f;
            const float pixelL = Lightness(pixel), pixelCr = pixel.r - pixelL;
            for (int j = 0; j < 3; ++j)
                for (int i = 0; i < 3; ++i)
                {
                    const Rgb s = Fetch(im, cx + offs[i], cy + offs[j], c.WhiteInv);
                    const float sl = Lightness(s);
                    const float dl = (sl - pixelL) / (kEdgeLightness * pixelL + kEdgeLightnessFloor);
                    const float dc = ((s.r - sl) - pixelCr) / kEdgeRed;
                    const float w = wts[i] * wts[j] * std::exp(-(dl * dl + dc * dc));
                    low = { low.r + s.r * w, low.g + s.g * w, low.b + s.b * w };
                    lowWeight += w;
                }
            low = { low.r / lowWeight, low.g / lowWeight, low.b / lowWeight };
            Rgb taps[kTaps];
            float tapMask[kTaps], tapRadius[kTaps];
            for (int i = 0; i < kTaps; ++i)
            {
                const float r = c.Radius * std::sqrt((i + 0.5f) / kTaps);
                const float t = i * kGoldenAngle;
                taps[i] = Fetch(im, cx + r * std::cos(t), cy + r * std::sin(t), c.WhiteInv);
                tapMask[i] = MaskAt(im, cx + r * std::cos(t), cy + r * std::sin(t));
                tapRadius[i] = r;
            }
            Rgb res = Combine(pixel, low, taps, tapMask, tapRadius, here, c.Strength, c.Detail, c.Red, c.Radius);
            if (c.WhiteInv > 0.0f)
                res = { res.r * res.r / c.WhiteInv, res.g * res.g / c.WhiteInv, res.b * res.b / c.WhiteInv };
            o[0] = res.r; o[1] = res.g; o[2] = res.b;
        }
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

    constexpr UINT W = 64, H = 48;
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.0f, 0.03f);
    // Smooth warm skin with noise; alpha 1 except a marker pattern to check it is carried
    std::vector<float> skin((size_t) W * H * 4);
    for (UINT y = 0; y < H; ++y)
        for (UINT x = 0; x < W; ++x)
        {
            float* p = &skin[((size_t) y * W + x) * 4];
            const float n = noise(rng);
            p[0] = 0.60f + 0.002f * x + n;
            p[1] = 0.44f + 0.001f * y + n * 0.8f;
            p[2] = 0.37f + n * 0.6f;
            p[3] = 0.25f + 0.01f * (x % 7);
        }
    const std::vector<float> ones((size_t) W * H, 1.0f), zeros((size_t) W * H, 0.0f);

    Constants c {};
    c.Width = W; c.Height = H;
    c.TexelW = 1.0f / W; c.TexelH = 1.0f / H;
    c.Radius = 6.0f;
    c.Strength = 1.0f; c.Detail = 0.5f; c.Red = 1.0f;
    c.WhiteInv = 0.0f;
    c.MaskFloor = kMaskFloor;
    c.MaskW = W; c.MaskH = H;

    // mask 0 and strength 0 leave the picture alone, bit for bit
    {
        auto out = Run(g, W, H, skin, zeros, c);
        Check(std::memcmp(out.data(), skin.data(), skin.size() * 4) == 0, "mask 0: the output is the input, bit for bit");
        Constants off = c;
        off.Strength = 0.0f;
        out = Run(g, W, H, skin, ones, off);
        Check(std::memcmp(out.data(), skin.data(), skin.size() * 4) == 0, "strength 0: the output is the input, bit for bit");
    }

    // against the CPU maths, encoded picture
    {
        const Image im { W, H, &skin, &ones };
        const auto out = Run(g, W, H, skin, ones, c);
        const auto ref = Reference(im, c);
        double worst = 0.0;
        for (size_t i = 0; i < out.size(); ++i)
            worst = std::max(worst, (double) std::fabs(out[i] - ref[i]));
        std::printf("      worst difference to the CPU reference (encoded): %.6f\n", worst);
        Check(worst < 0.004, "encoded picture: matches the CPU reference");
        bool alpha = true;
        for (size_t i = 3; i < out.size(); i += 4)
            alpha = alpha && out[i] == skin[i];
        Check(alpha, "alpha is carried through");

        // noise gets quieter in the interior (3x3 neighbourhood contrast of the red channel)
        auto roughness = [&](const std::vector<float>& v)
        {
            double sum = 0.0; int n = 0;
            for (UINT y = 12; y < H - 12; ++y)
                for (UINT x = 12; x < W - 12; ++x)
                {
                    const float centre = v[((size_t) y * W + x) * 4];
                    const float mean = 0.25f * (v[((size_t) y * W + x + 1) * 4] + v[((size_t) y * W + x - 1) * 4] +
                                                v[((size_t) (y + 1) * W + x) * 4] + v[((size_t) (y - 1) * W + x) * 4]);
                    sum += std::fabs(centre - mean); ++n;
                }
            return sum / n;
        };
        const double before = roughness(skin), after = roughness(out);
        std::printf("      interior roughness %.4f -> %.4f\n", before, after);
        Check(after < before * 0.8, "skin noise is quieter after (detail kept 0.5)");
    }

    // against the CPU maths, linear HDR with a white point of 4
    {
        std::vector<float> hdr = skin;
        for (UINT i = 0; i < W * H; ++i)
            for (int k = 0; k < 3; ++k)
                hdr[(size_t) i * 4 + k] *= 3.0f;
        Constants lin = c;
        lin.WhiteInv = 0.25f;
        const Image im { W, H, &hdr, &ones };
        const auto out = Run(g, W, H, hdr, ones, lin);
        const auto ref = Reference(im, lin);
        double worst = 0.0;
        for (size_t i = 0; i < out.size(); ++i)
            worst = std::max(worst, (double) std::fabs(out[i] - ref[i]));
        std::printf("      worst difference to the CPU reference (linear HDR): %.6f\n", worst);
        Check(worst < 0.02, "linear HDR picture: matches the CPU reference");
    }

    // a hard edge inside the mask keeps its step
    {
        std::vector<float> edge((size_t) W * H * 4);
        for (UINT y = 0; y < H; ++y)
            for (UINT x = 0; x < W; ++x)
            {
                float* p = &edge[((size_t) y * W + x) * 4];
                const bool bright = x < W / 2;
                p[0] = bright ? 0.80f : 0.20f; p[1] = bright ? 0.60f : 0.10f; p[2] = bright ? 0.50f : 0.10f; p[3] = 1.0f;
            }
        Constants wide = c;
        wide.Radius = 10.0f;
        wide.Detail = 0.6f;
        const auto out = Run(g, W, H, edge, ones, wide);
        // The low band (a 5 x 5 box) is part of the method, so the two columns beside the step may move a little; further
        // out nothing on one side may feel the other side
        double nearMax = 0.0, farMax = 0.0;
        for (UINT y = 4; y < H - 4; ++y)
            for (UINT x = 4; x < W - 4; ++x)
            {
                const int dist = /* columns from the step, 0 = beside it */ x < W / 2 ? (int) W / 2 - 1 - (int) x : (int) x - (int) W / 2;
                double change = 0.0;
                for (int k = 0; k < 3; ++k)
                    change = std::max(change, (double) std::fabs(out[((size_t) y * W + x) * 4 + k] - edge[((size_t) y * W + x) * 4 + k]));
                if (dist <= 1)
                    nearMax = std::max(nearMax, change);
                else if (dist <= 8)
                    farMax = std::max(farMax, change);
            }
        std::printf("      largest change beside the step (0.6 high): %.4f, 2..8 columns from it: %.4f\n", nearMax, farMax);
        Check(nearMax < 0.1, "a hard edge keeps its step beside it (the edge stop)");
        Check(farMax < 0.01, "nothing on one side feels the other side");
    }

    // taps over unmasked pixels do not pull their colour in: skin on the left, a red-orange jersey on the right
    {
        std::vector<float> two((size_t) W * H * 4), mask((size_t) W * H);
        for (UINT y = 0; y < H; ++y)
            for (UINT x = 0; x < W; ++x)
            {
                float* p = &two[((size_t) y * W + x) * 4];
                const bool isSkin = x < W / 2;
                // the jersey has the same lightness as skin so only the mask can keep it out
                p[0] = isSkin ? 0.60f : 0.75f; p[1] = isSkin ? 0.44f : 0.30f; p[2] = isSkin ? 0.37f : 0.30f; p[3] = 1.0f;
                mask[(size_t) y * W + x] = isSkin ? 1.0f : 0.0f;
            }
        Constants wide = c;
        wide.Radius = 10.0f;
        wide.Detail = 0.0f;
        const auto out = Run(g, W, H, two, mask, wide);
        double worst = 0.0;
        for (UINT y = 4; y < H - 4; ++y)
            for (UINT x = W / 2 - 14; x < W / 2 - 3; ++x)
                worst = std::max(worst, (double) std::fabs(out[((size_t) y * W + x) * 4] - 0.60f));
        std::printf("      largest change in the skin near unmasked jersey: %.4f\n", worst);
        Check(worst < 0.05, "unmasked neighbours do not pull their colour into the skin");
        bool jerseyKept = true;
        for (UINT y = 0; y < H; ++y)
            for (UINT x = W / 2 + 2; x < W; ++x)
                jerseyKept = jerseyKept && out[((size_t) y * W + x) * 4] == two[((size_t) y * W + x) * 4];
        Check(jerseyKept, "the unmasked side is bit for bit unchanged");
    }

    if (g.info != nullptr)
    {
        const UINT64 messages = g.info->GetNumStoredMessages();
        Check(messages == 0, "the debug layer reported nothing (" + std::to_string(messages) + ")");
    }

    std::printf(g_failures ? "FAILED: %d\n" : "all passed\n", g_failures);
    return g_failures ? 1 : 0;
}
