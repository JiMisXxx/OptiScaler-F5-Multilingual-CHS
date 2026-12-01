// WARP test for shaders/dlssnr/DlssNr_FinishedDx11.inl, the D3D12 half of Finished Picture on a Direct3D 11 game, no game:
// guides resting in COMMON (as the D3D11 cache's shared textures are) are captured into the ring on one queue and taken
// at the "present" on the same queue.
//   - the copy holds the game's values in the region the upscaler reads (low-resolution motion: the render subrect),
//     the frame data and hasDepth are carried, and the copies rest in COMMON,
//   - a typeless motion buffer gets a typed copy (the game's typed format is kept, no conversion),
//   - the newest capture is the one taken; a picture's capture is taken once; a capture too old or a capture for
//     another queue is not taken,
//   - a capture without depth hands no depth (no stale depth of an earlier frame),
//   - a new guide size makes the copies again,
//   - with the debug layer installed, the runtime reports no error for any of it.
//
//   vcvars64, then from the repo root:
//   cl /std:c++20 /EHsc /O2 /IOptiScaler tests\nr_finished_dx11_capture_gpu.cpp d3d12.lib dxgi.lib

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "../OptiScaler/dlssnr/DlssNr_FinishedDx11Rules.h"
#include "../OptiScaler/dlssnr/DlssNr_FinishedGameFrame.h"
#include "../OptiScaler/shaders/dlssnr/DlssNr_FinishedCopy.h"

using Microsoft::WRL::ComPtr;

#define LOG_WARN(...) std::printf("warn  (log line)\n")

namespace
{
int g_failures = 0;

void Check(bool ok, const char* what)
{
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    g_failures += ok ? 0 : 1;
}
} // namespace

// The stand-ins for what DlssNr_Dx12.cpp gives the .inl (the same code as there)
namespace DlssNr
{
struct FinishedDx11Guides
{
    ID3D12Resource* depth = nullptr;
    ID3D12Resource* motion = nullptr;
    FinishedGameFrame frame;
    double ageMs = 0.0;
};

std::string g_note;
void FinishedPictureNote(const char* message) { g_note = message; }

DXGI_FORMAT TypedGuideFormat(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R32_TYPELESS:
        return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R16G16_TYPELESS:
        return DXGI_FORMAT_R16G16_FLOAT;
    default:
        return f;
    }
}

ID3D12Resource* CreateGuideClone(ID3D12Device* device, ID3D12Resource* source, bool topLevelOnly = false)
{
    D3D12_RESOURCE_DESC desc = source->GetDesc();
    desc.Format = TypedGuideFormat(desc.Format);
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    if (topLevelOnly)
    {
        desc.MipLevels = 1;
        desc.DepthOrArraySize = 1;
        desc.Alignment = 0;
    }
    D3D12_HEAP_PROPERTIES heap {};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    ID3D12Resource* res = nullptr;
    device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                    IID_PPV_ARGS(&res));
    return res;
}

void Barrier(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* res, D3D12_RESOURCE_STATES from,
             D3D12_RESOURCE_STATES to)
{
    if (from == to)
        return;
    D3D12_RESOURCE_BARRIER b {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = from;
    b.Transition.StateAfter = to;
    cmdList->ResourceBarrier(1, &b);
}

#include "../OptiScaler/shaders/dlssnr/DlssNr_FinishedDx11.inl"
} // namespace DlssNr

namespace
{
struct Gpu
{
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandQueue> otherQueue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    UINT64 value = 0;
    HANDLE event = nullptr;
    ComPtr<ID3D12InfoQueue> info;

    void Submit()
    {
        list->Close();
        ID3D12CommandList* lists[] = { list.Get() };
        queue->ExecuteCommandLists(1, lists);
        Wait();
        allocator->Reset();
        list->Reset(allocator.Get(), nullptr);
    }

    void Wait()
    {
        queue->Signal(fence.Get(), ++value);
        fence->SetEventOnCompletion(value, event);
        WaitForSingleObject(event, 10000);
    }
};

bool MakeGpu(Gpu& gpu)
{
    ComPtr<ID3D12Debug> debug;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
        debug->EnableDebugLayer();

    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter> warp;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))) ||
        FAILED(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&gpu.device))))
        return false;

    gpu.device.As(&gpu.info);

    D3D12_COMMAND_QUEUE_DESC q {};
    q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    gpu.device->CreateCommandQueue(&q, IID_PPV_ARGS(&gpu.queue));
    gpu.device->CreateCommandQueue(&q, IID_PPV_ARGS(&gpu.otherQueue));
    gpu.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&gpu.allocator));
    gpu.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, gpu.allocator.Get(), nullptr,
                                  IID_PPV_ARGS(&gpu.list));
    gpu.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gpu.fence));
    gpu.event = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    return gpu.queue && gpu.list && gpu.fence;
}

ComPtr<ID3D12Resource> Buffer(Gpu& gpu, D3D12_HEAP_TYPE type, UINT64 size)
{
    D3D12_HEAP_PROPERTIES heap {};
    heap.Type = type;
    D3D12_RESOURCE_DESC desc {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> res;
    gpu.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                        type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ
                                                                       : D3D12_RESOURCE_STATE_COPY_DEST,
                                        nullptr, IID_PPV_ARGS(&res));
    return res;
}

// A 4-byte-per-texel texture of `format`, filled with `value(x, y)`, left in COMMON (as the shared cache textures rest)
ComPtr<ID3D12Resource> Texture(Gpu& gpu, DXGI_FORMAT format, UINT w, UINT h, uint32_t (*value)(UINT, UINT, uint32_t),
                               uint32_t seed)
{
    D3D12_HEAP_PROPERTIES heap {};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = w;
    desc.Height = h;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    ComPtr<ID3D12Resource> tex;
    gpu.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                        IID_PPV_ARGS(&tex));

    const UINT pitch = (w * 4 + 255) & ~255u;
    auto upload = Buffer(gpu, D3D12_HEAP_TYPE_UPLOAD, (UINT64) pitch * h);
    uint8_t* mapped = nullptr;
    upload->Map(0, nullptr, (void**) &mapped);
    for (UINT y = 0; y < h; ++y)
        for (UINT x = 0; x < w; ++x)
        {
            const uint32_t v = value(x, y, seed);
            std::memcpy(mapped + (size_t) y * pitch + x * 4, &v, 4);
        }
    upload->Unmap(0, nullptr);

    D3D12_TEXTURE_COPY_LOCATION dst { tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {} };
    D3D12_TEXTURE_COPY_LOCATION src { upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {} };
    src.PlacedFootprint.Footprint = { format, w, h, 1, pitch };
    gpu.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    DlssNr::Barrier(gpu.list.Get(), tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
    gpu.Submit();
    return tex;
}

// The texture's texels (it rests in COMMON and is left there)
std::vector<uint32_t> Read(Gpu& gpu, ID3D12Resource* tex)
{
    const auto desc = tex->GetDesc();
    const UINT w = (UINT) desc.Width, h = desc.Height;
    const UINT pitch = (w * 4 + 255) & ~255u;
    auto readback = Buffer(gpu, D3D12_HEAP_TYPE_READBACK, (UINT64) pitch * h);
    DlssNr::Barrier(gpu.list.Get(), tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION src { tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {} };
    D3D12_TEXTURE_COPY_LOCATION dst { readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {} };
    dst.PlacedFootprint.Footprint = { desc.Format, w, h, 1, pitch };
    gpu.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    DlssNr::Barrier(gpu.list.Get(), tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    gpu.Submit();

    std::vector<uint32_t> out((size_t) w * h);
    uint8_t* mapped = nullptr;
    readback->Map(0, nullptr, (void**) &mapped);
    for (UINT y = 0; y < h; ++y)
        std::memcpy(out.data() + (size_t) y * w, mapped + (size_t) y * pitch, (size_t) w * 4);
    readback->Unmap(0, nullptr);
    return out;
}

uint32_t Pattern(UINT x, UINT y, uint32_t seed) { return seed * 1000003u + y * 4096u + x; }

DlssNr::FinishedGameFrame Frame(uint64_t epoch, uint32_t renderW, uint32_t renderH)
{
    DlssNr::FinishedGameFrame f;
    f.captureEpoch = epoch;
    f.mvLowRes = true;
    f.depthInverted = true;
    f.renderWidth = renderW;
    f.renderHeight = renderH;
    f.outputWidth = 128;
    f.outputHeight = 64;
    f.mvScaleX = 2.0f;
    return f;
}

bool RegionMatches(const std::vector<uint32_t>& got, UINT w, UINT rw, UINT rh, uint32_t seed)
{
    for (UINT y = 0; y < rh; ++y)
        for (UINT x = 0; x < rw; ++x)
            if (got[(size_t) y * w + x] != Pattern(x, y, seed))
                return false;
    return true;
}

UINT64 ErrorCount(Gpu& gpu)
{
    if (!gpu.info)
        return 0;
    UINT64 errors = 0;
    for (UINT64 i = 0; i < gpu.info->GetNumStoredMessages(); ++i)
    {
        SIZE_T size = 0;
        gpu.info->GetMessage(i, nullptr, &size);
        std::vector<char> bytes(size);
        auto* message = (D3D12_MESSAGE*) bytes.data();
        gpu.info->GetMessage(i, message, &size);
        if (message->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
        {
            std::printf("      debug layer: %s\n", message->pDescription);
            ++errors;
        }
    }
    return errors;
}
} // namespace

int main()
{
    Gpu gpu;
    if (!MakeGpu(gpu))
    {
        std::printf("FAIL  no WARP device\n");
        return 1;
    }

    // Low-resolution motion and depth, render subrect 32x16 of a 64x32 allocation
    auto motion = Texture(gpu, DXGI_FORMAT_R16G16_FLOAT, 64, 32, Pattern, 1);
    auto depth = Texture(gpu, DXGI_FORMAT_R32_FLOAT, 64, 32, Pattern, 2);

    DlssNr::FinishedDx11Guides taken;
    Check(!DlssNr::TakeFinishedDx11(gpu.queue.Get(), 10, taken), "nothing to take before a capture");
    Check(!DlssNr::FinishedDx11Recent(10), "not wanted before a capture");

    Check(DlssNr::CaptureFinishedDx11(gpu.queue.Get(), depth.Get(), motion.Get(), Frame(10, 32, 16)), "first capture");
    Check(DlssNr::FinishedDx11Recent(10), "wanted after a capture");
    Check(!DlssNr::TakeFinishedDx11(gpu.otherQueue.Get(), 10, taken), "not taken on another queue");
    Check(DlssNr::TakeFinishedDx11(gpu.queue.Get(), 10, taken), "taken at the picture's present");
    Check(taken.motion != nullptr && taken.depth != nullptr && taken.frame.hasDepth, "motion and depth handed over");
    Check(taken.frame.depthInverted && taken.frame.mvLowRes && taken.frame.mvScaleX == 2.0f &&
              taken.frame.outputWidth == 128 && taken.frame.captureEpoch == 10,
          "the call's frame data carried");
    Check(taken.motion != nullptr && taken.motion->GetDesc().Format == DXGI_FORMAT_R16G16_FLOAT,
          "the game's typed motion format kept");
    if (taken.motion != nullptr && taken.depth != nullptr)
    {
        Check(RegionMatches(Read(gpu, taken.motion), 64, 32, 16, 1), "motion copied in the render subrect");
        Check(RegionMatches(Read(gpu, taken.depth), 64, 32, 16, 2), "depth copied in the render subrect");
    }
    DlssNr::FinishedDx11Used(gpu.queue.Get());
    Check(!DlssNr::TakeFinishedDx11(gpu.queue.Get(), 10, taken), "a picture's capture is taken once");

    // Several captures before a present: the newest is taken
    for (uint32_t i = 0; i < 3; ++i)
    {
        auto m = Texture(gpu, DXGI_FORMAT_R16G16_FLOAT, 64, 32, Pattern, 10 + i);
        Check(DlssNr::CaptureFinishedDx11(gpu.queue.Get(), depth.Get(), m.Get(), Frame(11 + i, 32, 16)),
              "capture into the ring");
        gpu.Wait(); // the source texture goes away at the end of the loop body
    }
    Check(DlssNr::TakeFinishedDx11(gpu.queue.Get(), 13, taken) && taken.frame.captureEpoch == 13,
          "the newest capture is taken");
    if (taken.motion != nullptr)
        Check(RegionMatches(Read(gpu, taken.motion), 64, 32, 16, 12), "the newest capture's motion");
    DlssNr::FinishedDx11Used(gpu.queue.Get());
    gpu.Wait();

    // Too old a capture is not used
    Check(DlssNr::CaptureFinishedDx11(gpu.queue.Get(), depth.Get(), motion.Get(), Frame(20, 32, 16)), "capture");
    Check(!DlssNr::TakeFinishedDx11(gpu.queue.Get(), 20 + DlssNr::FinishedDx11Rules::kMaxAge + 1, taken),
          "a capture too old for the picture is not taken");
    gpu.Wait();

    // Without depth: none handed over, also after a capture that had one
    Check(DlssNr::CaptureFinishedDx11(gpu.queue.Get(), nullptr, motion.Get(), Frame(30, 32, 16)), "capture, no depth");
    Check(DlssNr::TakeFinishedDx11(gpu.queue.Get(), 30, taken) && taken.depth == nullptr && !taken.frame.hasDepth,
          "no depth handed over");
    DlssNr::FinishedDx11Used(gpu.queue.Get());
    gpu.Wait();

    // A typeless motion buffer of a new size: typed copies, made again at the new size (full allocation, no subrect)
    auto typeless = Texture(gpu, DXGI_FORMAT_R16G16_TYPELESS, 96, 48, Pattern, 5);
    Check(DlssNr::CaptureFinishedDx11(gpu.queue.Get(), depth.Get(), typeless.Get(), Frame(40, 0, 0)),
          "capture of a typeless motion buffer");
    Check(DlssNr::TakeFinishedDx11(gpu.queue.Get(), 40, taken), "taken");
    if (taken.motion != nullptr)
    {
        const auto d = taken.motion->GetDesc();
        Check(d.Format == DXGI_FORMAT_R16G16_FLOAT && d.Width == 96 && d.Height == 48,
              "typed copy at the new size");
        Check(RegionMatches(Read(gpu, taken.motion), 96, 96, 48, 5), "the whole allocation copied");
    }
    DlssNr::FinishedDx11Used(gpu.queue.Get());
    gpu.Wait();

    Check(ErrorCount(gpu) == 0, "no debug layer errors");

    std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
