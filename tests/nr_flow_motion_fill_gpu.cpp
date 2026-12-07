// GPU test for the flow's motion fill (OpticalFlowDx12::Settings::validityFill and offscreenModel, [DlssNr]
// NativeMotionFill), no game: synthetic pictures with known motion.
//   - a fast pan: the strip that came into the picture this frame takes the camera model's vector and is marked
//     next-frame-only (NextFrameOnly()); nothing inside the picture is marked; a still HUD at the leading edge stays
//     still and is not marked (its still age says it is not new content);
//   - a textured disc moving over a slowly panning background, without depth: the forward-backward check distrusts
//     vectors round the disc's outline and the fill replaces them; the uncovered strip gets better, the outline band
//     may cost up to 0.05 px of mean error (it costs about 0.04); with depth the check and fill do not run (only the
//     off-screen part does);
//   - "dump=<file>": the flow of every frame of every scene, with the fill off, written raw. Built against an older tree
//     with /DFLOW_FILL_REFERENCE (the test then touches no new setting), the two files must be the same bytes: off is
//     bit-identical to the flow before the fill existed;
//   - "debug": the D3D12 debug layer on, the fill switched on and off, the backward match moved to another level and
//     the size changed between frames (the textures made on first use and released on a size change), and depth
//     coming and going from frame to frame (the same textures throughout); no error.
//
//   vcvars64, then from the repo root:
//   cl /std:c++20 /EHsc /O2 tests\nr_flow_motion_fill_gpu.cpp OptiScaler\motion\OpticalFlow_Dx12.cpp
//   OptiScaler\motion\SceneCut_Dx12.cpp d3d12.lib dxgi.lib d3dcompiler.lib
//
// Runs on the first hardware adapter, or on WARP when there is none ("warp" forces WARP). On WARP the flow's first
// matched frame crashed in the runtime when this test was written, with or without the fill (the flow before it too),
// so the results above come from a hardware adapter.

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../OptiScaler/motion/OpticalFlow_Dx12.h"

using Microsoft::WRL::ComPtr;

namespace
{

uint32_t gWidth = 960;
uint32_t gHeight = 540;
constexpr int kFrames = 6; // the last pair is scored

float Hash(int x, int y, int seed)
{
    uint32_t h = (uint32_t) x * 374761393u + (uint32_t) y * 668265263u + (uint32_t) seed * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (h & 0xFFFFFF) / 16777215.0f;
}

float ValueNoise(float x, float y, float scale, int seed)
{
    const float fx = x / scale, fy = y / scale;
    const int ix = (int) std::floor(fx), iy = (int) std::floor(fy);
    const float tx = fx - ix, ty = fy - iy;
    const float sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
    const float a = Hash(ix, iy, seed), b = Hash(ix + 1, iy, seed), c = Hash(ix, iy + 1, seed),
                d = Hash(ix + 1, iy + 1, seed);
    return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy;
}

float Texture(float x, float y, int channel, int seed)
{
    return 0.45f * ValueNoise(x, y, 64, seed + channel) + 0.25f * ValueNoise(x, y, 24, seed + 20 + channel) +
           0.18f * ValueNoise(x, y, 9, seed + 40 + channel) + 0.12f * ValueNoise(x, y, 4, seed + 60 + channel);
}

float Half(uint16_t h)
{
    const uint32_t sign = (h >> 15) & 1, exponent = (h >> 10) & 31, mantissa = h & 1023;
    float v = exponent == 0    ? std::ldexp((float) mantissa, -24)
              : exponent == 31 ? INFINITY
                               : std::ldexp((float) (mantissa | 1024), (int) exponent - 25);
    return sign ? -v : v;
}

// A scene: the background's content moves by (backX, backY) a frame; with discRadius > 0 a disc of another texture
// moves by (discX, discY) over it. The flow's truth is minus the content's motion (where it was).
struct Scene
{
    const char* name;
    float backX, backY;
    float discRadius = 0.0f, discX = 0.0f, discY = 0.0f;
    bool depth = false;
    // A still HUD panel at the left edge (x < 64, y 200..328), textured in screen space, over the panning picture
    bool hud = false;
    int frames = kFrames; // the last pair is scored; a HUD needs the still age to count past stillFrames first

    static bool InHud(float x, float y) { return x < 64.0f && y >= 200.0f && y < 328.0f; }
    // Its inside, away from its border (where the flow blends it with the picture)
    static bool InHudInside(float x, float y) { return x >= 4.0f && x < 60.0f && y >= 208.0f && y < 320.0f; }

    float DiscCentreX(int frame) const { return 0.35f * gWidth + discX * frame; }
    float DiscCentreY(int frame) const { return 0.5f * gHeight + discY * frame; }
    bool InDisc(float x, float y, int frame) const
    {
        return discRadius > 0.0f && std::hypot(x - DiscCentreX(frame), y - DiscCentreY(frame)) < discRadius;
    }
};

struct Gpu
{
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE event = nullptr;
    UINT64 fenceValue = 0;
    std::vector<ComPtr<ID3D12Resource>> keep; // uploads, alive until the next Submit

    bool Init(bool warp)
    {
        ComPtr<IDXGIFactory4> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
            return false;

        ComPtr<IDXGIAdapter1> adapter;
        for (UINT i = 0; !warp && factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i)
        {
            DXGI_ADAPTER_DESC1 desc;
            adapter->GetDesc1(&desc);
            if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 &&
                SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
            {
                wprintf(L"adapter: %s\n", desc.Description);
                break;
            }
        }

        if (!device)
        {
            ComPtr<IDXGIAdapter> warpAdapter;
            if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warpAdapter))) ||
                FAILED(D3D12CreateDevice(warpAdapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
                return false;
            printf("adapter: WARP\n");
        }

        D3D12_COMMAND_QUEUE_DESC qd {};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))) ||
            FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) ||
            FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                             IID_PPV_ARGS(&list))) ||
            FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
            return false;

        event = CreateEvent(nullptr, FALSE, FALSE, nullptr);
        return true;
    }

    void Submit()
    {
        list->Close();
        ID3D12CommandList* lists[] = { list.Get() };
        queue->ExecuteCommandLists(1, lists);
        queue->Signal(fence.Get(), ++fenceValue);
        fence->SetEventOnCompletion(fenceValue, event);
        WaitForSingleObject(event, INFINITE);
        allocator->Reset();
        list->Reset(allocator.Get(), nullptr);
        keep.clear();
    }

    ComPtr<ID3D12Resource> Buffer(UINT64 size, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state)
    {
        D3D12_HEAP_PROPERTIES heap {};
        heap.Type = type;
        D3D12_RESOURCE_DESC desc {};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = size;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> r;
        device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&r));
        return r;
    }

    void Barrier(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
    {
        D3D12_RESOURCE_BARRIER b {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = r;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = before;
        b.Transition.StateAfter = after;
        list->ResourceBarrier(1, &b);
    }

    // A texture of the given format filled row by row by fill(x, y, texel bytes), left NON_PIXEL_SHADER_RESOURCE.
    template <class Fill> ComPtr<ID3D12Resource> Upload(DXGI_FORMAT format, uint32_t texel, Fill&& fill)
    {
        D3D12_HEAP_PROPERTIES heap {};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc {};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = gWidth;
        desc.Height = gHeight;
        desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.Format = format;
        desc.SampleDesc.Count = 1;
        ComPtr<ID3D12Resource> tex;
        device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                        IID_PPV_ARGS(&tex));

        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp {};
        UINT64 total = 0;
        device->GetCopyableFootprints(&desc, 0, 1, 0, &fp, nullptr, nullptr, &total);
        auto upload = Buffer(total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);

        uint8_t* data = nullptr;
        upload->Map(0, nullptr, (void**) &data);
        for (uint32_t y = 0; y < gHeight; ++y)
            for (uint32_t x = 0; x < gWidth; ++x)
                fill(x, y, data + (size_t) y * fp.Footprint.RowPitch + (size_t) x * texel);
        upload->Unmap(0, nullptr);

        D3D12_TEXTURE_COPY_LOCATION dst {}, src {};
        dst.pResource = tex.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.pResource = upload.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = fp;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        Barrier(tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        keep.push_back(upload);
        return tex;
    }

    ComPtr<ID3D12Resource> Picture(const Scene& s, int frame)
    {
        return Upload(DXGI_FORMAT_R8G8B8A8_UNORM, 4,
                      [&](uint32_t x, uint32_t y, uint8_t* px)
                      {
                          const float fx = x + 0.5f, fy = y + 0.5f;
                          const bool disc = s.InDisc(fx, fy, frame);
                          const bool hud = s.hud && Scene::InHud(fx, fy);
                          for (int c = 0; c < 3; ++c)
                          {
                              const float v = hud    ? 0.2f + 0.6f * Texture(fx, fy, c, 77)
                                              : disc ? 0.15f + 0.8f * Texture(fx - s.DiscCentreX(frame) + 5000.0f,
                                                                            fy - s.DiscCentreY(frame) + 5000.0f, c, 300)
                                                   : Texture(fx - s.backX * frame, fy - s.backY * frame, c, 11);
                              px[c] = (uint8_t) std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f);
                          }
                          px[3] = 255;
                      });
    }

    // Reversed depth: the disc near (0.9), the background far (0.1).
    ComPtr<ID3D12Resource> Depth(const Scene& s, int frame)
    {
        return Upload(DXGI_FORMAT_R32_FLOAT, 4,
                      [&](uint32_t x, uint32_t y, uint8_t* px)
                      {
                          const float d = s.InDisc(x + 0.5f, y + 0.5f, frame) ? 0.9f : 0.1f;
                          memcpy(px, &d, 4);
                      });
    }

    // A texture's bytes, rows packed (texel bytes per texel), read back from its resting state (restored after).
    std::vector<uint8_t> Read(ID3D12Resource* tex, D3D12_RESOURCE_STATES rest, uint32_t texel)
    {
        const D3D12_RESOURCE_DESC desc = tex->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp {};
        UINT64 total = 0;
        device->GetCopyableFootprints(&desc, 0, 1, 0, &fp, nullptr, nullptr, &total);
        auto readback = Buffer(total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

        Barrier(tex, rest, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION dst {}, src {};
        dst.pResource = readback.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = fp;
        src.pResource = tex;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        Barrier(tex, D3D12_RESOURCE_STATE_COPY_SOURCE, rest);
        Submit();

        std::vector<uint8_t> out((size_t) desc.Width * desc.Height * texel);
        uint8_t* data = nullptr;
        readback->Map(0, nullptr, (void**) &data);
        for (uint32_t y = 0; y < desc.Height; ++y)
            memcpy(out.data() + (size_t) y * desc.Width * texel, data + (size_t) y * fp.Footprint.RowPitch,
                   (size_t) desc.Width * texel);
        readback->Unmap(0, nullptr);
        return out;
    }
};

constexpr D3D12_RESOURCE_STATES kFlowRest =
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

bool gOk = true;

void Check(const char* what, bool ok)
{
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    gOk &= ok;
}

#ifndef FLOW_FILL_REFERENCE
void SetFill(OpticalFlowDx12& flow, bool on)
{
    flow.Tuning().validityFill = on;
    flow.Tuning().offscreenModel = on;
}
#endif

// Runs the scene's frames; after each Dispatch `each(frame)` (the list is submitted before it).
template <class Each> bool Run(Gpu& gpu, OpticalFlowDx12& flow, const Scene& s, Each&& each)
{
    flow.Reset();
    for (int frame = 0; frame < s.frames; ++frame)
    {
        auto picture = gpu.Picture(s, frame);
        auto depth = s.depth ? gpu.Depth(s, frame) : ComPtr<ID3D12Resource>();
        if (!flow.Dispatch(gpu.list.Get(), picture.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, depth.Get(),
                           s.depth ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_UNKNOWN, true))
        {
            printf("Dispatch failed: %s\n", flow.Error().c_str());
            return false;
        }
        gpu.Submit();
        each(frame);
    }
    return true;
}

// The last frame's flow as x, y pairs per texel.
std::vector<float> FlowXY(Gpu& gpu, OpticalFlowDx12& flow)
{
    const auto raw = gpu.Read(flow.Flow(), kFlowRest, 8);
    std::vector<float> out(raw.size() / 4);
    for (size_t i = 0; i < out.size() / 2; ++i)
    {
        uint16_t h[2];
        memcpy(h, raw.data() + i * 8, 4);
        out[i * 2] = Half(h[0]);
        out[i * 2 + 1] = Half(h[1]);
    }
    return out;
}

const Scene kScenes[] = {
    { "pan", 24.0f, 0.0f },
    { "pan_diagonal", -18.0f, 10.0f },
    { "disc", 3.0f, 0.0f, 90.0f, 14.0f, 0.0f },
    { "disc_depth", 3.0f, 0.0f, 90.0f, 14.0f, 0.0f, true },
};

// The pan with a still HUD at its leading edge: the HUD stays still and is not marked (its still age says so).
const Scene kHudPan { "pan_hud", 24.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, true, 14 };

int Dump(Gpu& gpu, OpticalFlowDx12& flow, const char* path)
{
#ifndef FLOW_FILL_REFERENCE
    SetFill(flow, false);
#endif
    FILE* f = nullptr;
    if (fopen_s(&f, path, "wb") != 0 || f == nullptr)
    {
        printf("cannot write %s\n", path);
        return 1;
    }

    size_t bytes = 0;
    for (const Scene& s : kScenes)
        if (!Run(gpu, flow, s,
                 [&](int)
                 {
                     if (!flow.FlowValid())
                         return;
                     const auto raw = gpu.Read(flow.Flow(), kFlowRest, 8);
                     const auto model = gpu.Read(flow.CameraModel(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 8);
                     fwrite(raw.data(), 1, raw.size(), f);
                     fwrite(model.data(), 1, model.size(), f);
                     bytes += raw.size() + model.size();
                 }))
        {
            fclose(f);
            return 1;
        }

    fclose(f);
    printf("wrote %zu bytes of flow (fill off) to %s\n", bytes, path);
    return 0;
}

#ifndef FLOW_FILL_REFERENCE
// The strip that came into the picture takes the camera's vector and is marked; nothing else is marked.
void PanChecks(Gpu& gpu, OpticalFlowDx12& flow, const Scene& s)
{
    printf("%s (content moves %.0f, %.0f a frame)\n", s.name, s.backX, s.backY);

    // The texel's picture position comes from outside the last frame (with a pixel of margin either way).
    auto entered = [&](uint32_t i, uint32_t j, float margin)
    {
        const float x = 2.0f * i + 1.0f - s.backX, y = 2.0f * j + 1.0f - s.backY;
        return x < -margin || y < -margin || x > gWidth + margin || y > gHeight + margin;
    };

    size_t hudCount[2] = {}, hudStill[2] = {}, hudMarked[2] = {};
    double hudError[2] = {};

    for (int on = 0; on <= 1; ++on)
    {
        SetFill(flow, on != 0);
        std::vector<float> xy;
        std::vector<uint8_t> mark;
        Run(gpu, flow, s,
            [&](int frame)
            {
                if (frame != s.frames - 1)
                    return;
                xy = FlowXY(gpu, flow);
                if (flow.NextFrameOnly() != nullptr)
                    mark = gpu.Read(flow.NextFrameOnly(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 1);
            });
        const uint32_t fw = flow.FlowWidth(), fh = flow.FlowHeight(); // sized by the first Dispatch

        size_t strip = 0, stripGood = 0, stripMarked = 0, inside = 0, insideMarked = 0;
        double stripError = 0.0;
        for (uint32_t j = 0; j < fh; ++j)
            for (uint32_t i = 0; i < fw; ++i)
            {
                const size_t t = (size_t) j * fw + i;
                const float px = 2.0f * i + 1.0f, py = 2.0f * j + 1.0f;
                if (s.hud && (Scene::InHud(px - 8.0f, py) || Scene::InHud(px, py - 8.0f) || Scene::InHud(px, py + 8.0f)))
                {
                    // The HUD and a band round it: scored on their own below
                    if (Scene::InHudInside(px, py))
                    {
                        const float e = std::hypot(xy[t * 2], xy[t * 2 + 1]);
                        ++hudCount[on];
                        hudStill[on] += e <= 1.0f;
                        hudError[on] += e;
                        hudMarked[on] += !mark.empty() && mark[t] != 0;
                    }
                }
                else if (entered(i, j, 2.0f))
                {
                    const float e = std::hypot(xy[t * 2] + s.backX, xy[t * 2 + 1] + s.backY);
                    ++strip;
                    stripGood += e <= 1.0f;
                    stripError += e;
                    stripMarked += !mark.empty() && mark[t] != 0;
                }
                else if (!entered(i, j, -2.0f))
                {
                    ++inside;
                    insideMarked += !mark.empty() && mark[t] != 0;
                }
            }

        const double good = strip ? (double) stripGood / strip : 0.0;
        printf("  fill %s: strip of %zu texels, %.1f%% within 1 px of the camera, mean error %.2f px, %zu marked; "
               "%zu of %zu inside marked\n",
               on ? "on " : "off", strip, 100.0 * good, strip ? stripError / strip : 0.0, stripMarked, insideMarked,
               inside);

        if (on)
        {
            Check("on: the next-frame-only mark is there", !mark.empty());
            Check("on: 95% of the strip within 1 px of the camera's motion", good >= 0.95);
            Check("on: 95% of the strip marked next-frame-only", strip && stripMarked >= 0.95 * strip);
            Check("on: nothing inside the picture marked", insideMarked == 0);
        }
        else
            Check("off: no mark", flow.NextFrameOnly() == nullptr && flow.ValidityError() == nullptr);
    }

    if (s.hud)
    {
        for (int on = 0; on <= 1; ++on)
            printf("  fill %s: HUD inside %zu texels, %.1f%% within 1 px of still, mean |v| %.2f px, %zu marked\n",
                   on ? "on " : "off", hudCount[on], 100.0 * hudStill[on] / std::max<size_t>(hudCount[on], 1),
                   hudError[on] / std::max<size_t>(hudCount[on], 1), hudMarked[on]);
        const double still0 = (double) hudStill[0] / std::max<size_t>(hudCount[0], 1),
                     still1 = (double) hudStill[1] / std::max<size_t>(hudCount[1], 1);
        Check("on: the still HUD stays still (within 0.5 points of off)", hudCount[1] > 0 && still1 >= still0 - 0.005);
        Check("on: no HUD texel marked next-frame-only", hudMarked[1] == 0);
    }
}

// Round the disc's outline the check distrusts vectors and the fill replaces them.
void DiscChecks(Gpu& gpu, OpticalFlowDx12& flow, const Scene& s)
{
    printf("%s (disc moves %.0f, background %.0f a frame, %s)\n", s.name, s.discX, s.backX,
           s.depth ? "depth" : "no depth");
    const int last = kFrames - 1;

    // The true flow at a texel, and whether it is within `band` pixels of the disc's outline now.
    auto truth = [&](uint32_t i, uint32_t j, float& tx, float& ty)
    {
        const bool in = s.InDisc(2.0f * i + 1.0f, 2.0f * j + 1.0f, last);
        tx = in ? -s.discX : -s.backX;
        ty = in ? -s.discY : -s.backY;
    };
    auto nearOutline = [&](uint32_t i, uint32_t j, float band)
    {
        const float r = std::hypot(2.0f * i + 1.0f - s.DiscCentreX(last), 2.0f * j + 1.0f - s.DiscCentreY(last));
        return std::fabs(r - s.discRadius) <= band;
    };
    // Uncovered: what is here now was under the disc a frame ago.
    auto revealed = [&](uint32_t i, uint32_t j)
    {
        const float x = 2.0f * i + 1.0f, y = 2.0f * j + 1.0f;
        return !s.InDisc(x, y, last) && s.InDisc(x - s.backX, y - s.backY, last - 1);
    };

    double bandError[2] = {}, revealError[2] = {};
    size_t bandCount = 0, revealCount = 0, distrusted = 0, distrustedNear = 0;

    for (int on = 0; on <= 1; ++on)
    {
        SetFill(flow, on != 0);
        std::vector<float> xy;
        std::vector<uint8_t> error;
        Run(gpu, flow, s,
            [&](int frame)
            {
                if (frame != last)
                    return;
                xy = FlowXY(gpu, flow);
                if (flow.ValidityError() != nullptr)
                    error = gpu.Read(flow.ValidityError(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 2);
            });
        const uint32_t fw = flow.FlowWidth(), fh = flow.FlowHeight();

        bandCount = revealCount = 0;
        for (uint32_t j = 0; j < fh; ++j)
            for (uint32_t i = 0; i < fw; ++i)
            {
                const size_t t = (size_t) j * fw + i;
                float tx, ty;
                truth(i, j, tx, ty);
                const float e = std::hypot(xy[t * 2] - tx, xy[t * 2 + 1] - ty);
                if (nearOutline(i, j, 8.0f))
                {
                    bandError[on] += e;
                    ++bandCount;
                }
                if (revealed(i, j))
                {
                    revealError[on] += e;
                    ++revealCount;
                }
                if (on && !error.empty())
                {
                    uint16_t h;
                    memcpy(&h, error.data() + t * 2, 2);
                    if (Half(h) > 1.0f)
                    {
                        ++distrusted;
                        distrustedNear += nearOutline(i, j, 24.0f);
                    }
                }
            }

        if (on && s.depth)
            Check("on, with depth: the check and fill do not run", error.empty());
        else if (on)
            Check("on: the round-trip error is there", !error.empty());
        else
            Check("off: no round-trip error", flow.ValidityError() == nullptr);
    }

    const double band0 = bandError[0] / std::max<size_t>(bandCount, 1),
                 band1 = bandError[1] / std::max<size_t>(bandCount, 1);
    const double reveal0 = revealError[0] / std::max<size_t>(revealCount, 1),
                 reveal1 = revealError[1] / std::max<size_t>(revealCount, 1);
    printf("  distrusted %zu texels, %zu of them within 24 px of the outline\n", distrusted, distrustedNear);
    printf("  outline band (8 px, %zu texels) mean error: off %.3f px, on %.3f px\n", bandCount, band0, band1);
    printf("  uncovered (%zu texels) mean error: off %.3f px, on %.3f px\n", revealCount, reveal0, reveal1);
    if (!s.depth)
    {
        Check("on: some vectors distrusted", distrusted > 0);
        Check("on: most distrusted vectors lie round the outline", distrusted && distrustedNear >= 0.6 * distrusted);
    }
    Check("on: the outline band no worse than off (0.05 px allowed)", band1 <= band0 + 0.05);
    Check("on: the uncovered strip no worse than off (0.05 px allowed)", reveal1 <= reveal0 + 0.05);
}

// The debug layer run: the fill on and off, the backward match on another level, a size change.
void LifetimeRun(Gpu& gpu, OpticalFlowDx12& flow)
{
    printf("lifetime (fill on/off, backward level 1/0, size change)\n");
    const Scene& s = kScenes[2];
    const struct
    {
        bool fill;
        int level;
        uint32_t width, height;
    } steps[] = { { true, 1, 960, 540 }, { false, 1, 960, 540 }, { true, 0, 960, 540 },
                  { true, 1, 640, 360 }, { false, 0, 640, 360 }, { true, 1, 640, 360 } };

    for (const auto& step : steps)
    {
        gWidth = step.width;
        gHeight = step.height;
        SetFill(flow, step.fill);
        flow.Tuning().validityLevel = step.level;
        bool ran = false, made = true;
        Run(gpu, flow, s,
            [&](int frame)
            {
                if (frame < 1)
                    return;
                ran = true;
                made &= (flow.ValidityError() != nullptr) == step.fill && (flow.NextFrameOnly() != nullptr) == step.fill;
            });
        char what[160];
        snprintf(what, sizeof(what), "%ux%u fill %s level %d: ran, its textures there exactly when on", step.width,
                 step.height, step.fill ? "on" : "off", step.level);
        Check(what, ran && made);
    }

    flow.Tuning().validityLevel = OpticalFlowDx12::Settings {}.validityLevel;
    gWidth = 960;
    gHeight = 540;

    // Depth coming and going from frame to frame (a game whose depth drops out): the check and fill run exactly on
    // the frames without it, the off-screen mark on every frame, and the check's textures are the same ones throughout
    // (never freed or made again while a list may read them).
    printf("lifetime (depth on/off/on from frame to frame)\n");
    SetFill(flow, true);
    flow.Reset();
    const bool depthOn[] = { false, false, true, true, false, true, false, false, true };
    ID3D12Resource* checkTexture = nullptr;
    ID3D12Resource* markTexture = nullptr;
    bool same = true, exact = true;
    int withDepth = 0, withoutDepth = 0;

    for (int frame = 0; frame < (int) std::size(depthOn); ++frame)
    {
        auto picture = gpu.Picture(s, frame);
        auto depth = depthOn[frame] ? gpu.Depth(s, frame) : ComPtr<ID3D12Resource>();
        flow.Dispatch(gpu.list.Get(), picture.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, depth.Get(),
                      depthOn[frame] ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_UNKNOWN, true);
        gpu.Submit();

        if (frame == 0)
            continue;

        ID3D12Resource* check = flow.ValidityError();
        ID3D12Resource* mark = flow.NextFrameOnly();
        exact &= (check != nullptr) == !depthOn[frame] && mark != nullptr && flow.UsedDepth() == depthOn[frame];
        (depthOn[frame] ? withDepth : withoutDepth)++;

        if (check != nullptr)
        {
            same &= checkTexture == nullptr || checkTexture == check;
            checkTexture = check;
        }
        same &= markTexture == nullptr || markTexture == mark;
        markTexture = mark;
    }

    Check("the check and fill ran exactly on the frames without depth, the mark on every frame",
          exact && withDepth > 0 && withoutDepth > 0);
    Check("the same check and mark textures throughout", same && checkTexture != nullptr);
}
#endif

} // namespace

int main(int argc, char** argv)
{
    bool debug = false, warp = false;
    const char* dump = nullptr;

    for (int a = 1; a < argc; ++a)
    {
        const std::string arg = argv[a];
        if (arg == "debug")
            debug = true;
        else if (arg == "warp")
            warp = true;
        else if (arg.rfind("dump=", 0) == 0)
            dump = argv[a] + 5;
        else
        {
            printf("unknown argument %s\n", arg.c_str());
            return 2;
        }
    }

    if (debug)
    {
        ComPtr<ID3D12Debug> layer;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&layer))))
        {
            layer->EnableDebugLayer();
            printf("D3D12 debug layer on\n");
        }
        else
        {
            printf("no D3D12 debug layer on this machine\n");
            return 2;
        }
    }

    Gpu gpu;
    if (!gpu.Init(warp))
    {
        printf("no D3D12 device\n");
        return 2;
    }

    OpticalFlowDx12 flow;
    if (!flow.Init(gpu.device.Get()))
    {
        printf("init failed: %s\n", flow.Error().c_str());
        return 1;
    }

    if (dump != nullptr)
        return Dump(gpu, flow, dump);

#ifdef FLOW_FILL_REFERENCE
    printf("the reference build only dumps (dump=<file>)\n");
    return 2;
#else
    const OpticalFlowDx12::Settings defaults;
    Check("the fill is on by default", defaults.validityFill && defaults.offscreenModel);
    Check("the backward match on level 1 and a fill reach of 4 by default",
          defaults.validityLevel == 1 && defaults.fillReach == 4);

    if (debug)
        LifetimeRun(gpu, flow);
    else
    {
        PanChecks(gpu, flow, kScenes[0]);
        PanChecks(gpu, flow, kScenes[1]);
        PanChecks(gpu, flow, kHudPan);
        DiscChecks(gpu, flow, kScenes[2]);
        DiscChecks(gpu, flow, kScenes[3]);
    }

    // With the debug layer: any error it stored (a barrier from the wrong state, a view of the wrong format) fails.
    if (ComPtr<ID3D12InfoQueue> info; debug && SUCCEEDED(gpu.device.As(&info)))
    {
        UINT64 errors = 0;
        for (UINT64 i = 0, n = info->GetNumStoredMessages(); i < n; ++i)
        {
            SIZE_T size = 0;
            info->GetMessage(i, nullptr, &size);
            std::vector<char> bytes(size);
            auto* message = reinterpret_cast<D3D12_MESSAGE*>(bytes.data());
            if (SUCCEEDED(info->GetMessage(i, message, &size)) &&
                (message->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
                 message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION))
            {
                if (errors < 10)
                    printf("  debug layer: %s\n", message->pDescription);
                ++errors;
            }
        }
        printf("  debug layer: %llu messages stored, %llu errors\n", (unsigned long long) info->GetNumStoredMessages(),
               (unsigned long long) errors);
        Check("the debug layer stored no error", errors == 0);
    }

    printf(gOk ? "all passed\n" : "FAILED\n");
    return gOk ? 0 : 1;
#endif
}
