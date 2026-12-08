// engine_life: GPU tests of nr_engine_nvfp4.dll through its exports only (no host source linked).
//   life     N rounds of: create, 16 frames (a fresh allocator + list each frame, up to 3 in flight, Reuse every second
//   evaluation),
//            release behind a fence, nr_engine_release_device. D3D12 debug layer on: reports the number of ERROR /
//            CORRUPTION messages. Reports the video memory this process holds before the first round and after each.
//   formats  one picture through the engine with each supported colour / output format; compares with RGBA16F in and
//   out.
//   run      one picture (--in a DX10 .dds, or synthetic) through one feature for --frames frames: GPU time per
//            evaluation, the last output (--out raw RGB floats) and its CRC32 (run it in several processes to see that
//            the output does not change). --kind 0|1|2 tells a plugin NVFP4 / INT8 / FP8 (nr_engine_set_kind).
//   multi    --plugins "dll|pack|kind|set;..." several plugin DLLs (one copy each) alive in one process.
//   sets     --os <OptiScaler folder> --sets "NVFP4 (RTX 50)=Original;INT8 (RTX 30+)=2xPass" the set folders of a
//   package through
//            the loader's own rules (folder state, the files the weights need, plugin kind and host release); one set
//            runs like run, several stay alive together like multi. Prints the status line the page would show.
// build (from the repo root, vcvars64 on): cl /O2 /MD /EHsc /std:c++20 /utf-8 /IOptiScaler\dlssnr /Iexternal\nvapi
//   OptiScaler\dlssnr\engine_nvfp4\tests\life.cpp d3d12.lib dxgi.lib dxguid.lib
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "DlssNr_EngineRules.h"

using Microsoft::WRL::ComPtr;
#define CHECK(x)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        HRESULT _h = (x);                                                                                              \
        if (FAILED(_h))                                                                                                \
        {                                                                                                              \
            fprintf(stderr, "FAILED 0x%08X at line %d: %s\n", (unsigned) _h, __LINE__, #x);                            \
            exit(2);                                                                                                   \
        }                                                                                                              \
    } while (0)

namespace Eng
{
using Create = void*(__cdecl*) (const wchar_t*, const wchar_t*, ID3D12Device*, ID3D12GraphicsCommandList*, void*,
                                unsigned, unsigned, int, float, int, float, float, float, int, int);
using Evaluate = int(__cdecl*)(ID3D12GraphicsCommandList*, void*, void*, ID3D12Resource*, ID3D12Resource*,
                               ID3D12Resource*, ID3D12Resource*, unsigned, unsigned, unsigned, unsigned, unsigned,
                               unsigned, unsigned, unsigned, unsigned, unsigned, int, int, float, int, float, float,
                               float, int, float, float);
Create create;
Evaluate eval;
void(__cdecl* release)(void*);
const char*(__cdecl* error)();
int(__cdecl* configure)(const wchar_t*, int);
void(__cdecl* setReuse)(int);
void(__cdecl* releaseDevice)(ID3D12Device*);
const char*(__cdecl* status)();
int(__cdecl* owns)(void*);
int(__cdecl* counters)(void*, unsigned long long*, unsigned long long*, unsigned long long*);
void(__cdecl* setLog)(void (*)(const char*));
int(__cdecl* setKind)(int);
unsigned long long(__cdecl* retireIdle)(ID3D12Device*, unsigned, unsigned);
void(__cdecl* freeRetired)(ID3D12Device*, unsigned long long);
bool Load(const wchar_t* path)
{
    HMODULE m = LoadLibraryExW(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!m)
    {
        fprintf(stderr, "cannot load the engine (%lu)\n", GetLastError());
        return false;
    }
    auto P = [&](const char* n) { return GetProcAddress(m, n); };
    create = (Create) P("dlssnr_call_create");
    eval = (Evaluate) P("dlssnr_call_evaluate_v2");
    release = (decltype(release)) P("dlssnr_call_release");
    error = (decltype(error)) P("dlssnr_call_error");
    configure = (decltype(configure)) P("nr_engine_configure");
    setReuse = (decltype(setReuse)) P("nr_engine_set_reuse");
    releaseDevice = (decltype(releaseDevice)) P("nr_engine_release_device");
    status = (decltype(status)) P("nr_engine_status");
    owns = (decltype(owns)) P("nr_engine_owns");
    counters = (decltype(counters)) P("nr_engine_reuse_counters");
    setLog = (decltype(setLog)) P("nr_engine_set_log");
    retireIdle = (decltype(retireIdle)) P("nr_engine_retire_idle");
    freeRetired = (decltype(freeRetired)) P("nr_engine_free_retired");
    setKind = (decltype(setKind)) P("nr_engine_set_kind");
    return create && eval && release && error && configure && setReuse && releaseDevice && status && owns && counters &&
           setLog;
}
} // namespace Eng

static std::string gArena;
static bool gVerbose = false;
static void LogLine(const char* l)
{
    if (gVerbose)
        printf("   [engine] %s\n", l);
    if (strstr(l, "arena"))
        gArena = l;
}

struct Gpu
{
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> q;
    ComPtr<ID3D12Fence> fence;
    HANDLE ev = nullptr;
    UINT64 fv = 0;
    ComPtr<IDXGIAdapter3> adapter;
    ComPtr<ID3D12InfoQueue> iq;
    void Init(bool debug)
    {
        if (debug)
        {
            ComPtr<ID3D12Debug> d;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&d))))
                d->EnableDebugLayer();
        }
        ComPtr<IDXGIFactory6> f;
        CHECK(CreateDXGIFactory2(debug ? DXGI_CREATE_FACTORY_DEBUG : 0, IID_PPV_ARGS(&f)));
        ComPtr<IDXGIAdapter1> a;
        for (UINT i = 0;
             f->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)) == S_OK; ++i)
        {
            DXGI_ADAPTER_DESC1 d;
            a->GetDesc1(&d);
            if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && d.VendorId == 0x10DE)
                break;
            a.Reset();
        }
        if (!a)
        {
            fprintf(stderr, "no NVIDIA adapter\n");
            exit(2);
        }
        a.As(&adapter);
        CHECK(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
        D3D12_COMMAND_QUEUE_DESC qd {};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        CHECK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
        CHECK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
        ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (debug)
            dev.As(&iq);
    }
    UINT64 Signal()
    {
        q->Signal(fence.Get(), ++fv);
        return fv;
    }
    void WaitFor(UINT64 v)
    {
        if (fence->GetCompletedValue() < v)
        {
            fence->SetEventOnCompletion(v, ev);
            WaitForSingleObject(ev, 60000);
        }
    }
    UINT64 Memory()
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO m {};
        adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m);
        return m.CurrentUsage;
    }
    // number of ERROR / CORRUPTION messages stored so far; prints the first few
    UINT64 Errors(bool print)
    {
        if (!iq)
            return 0;
        UINT64 n = iq->GetNumStoredMessages(), bad = 0;
        for (UINT64 i = 0; i < n; ++i)
        {
            SIZE_T sz = 0;
            iq->GetMessage(i, nullptr, &sz);
            std::vector<char> b(sz);
            auto* m = (D3D12_MESSAGE*) b.data();
            iq->GetMessage(i, m, &sz);
            if (m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
            {
                ++bad;
                if (print && bad <= 5)
                    printf("   D3D12 %s: %s\n",
                           m->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION ? "CORRUPTION" : "ERROR", m->pDescription);
            }
        }
        return bad;
    }
};

static uint16_t ToHalf(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000;
    int e = (int) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (e <= 0)
        return (uint16_t) s;
    if (e >= 31)
        return (uint16_t) (s | 0x7c00);
    uint32_t h = s | (e << 10) | (m >> 13);
    if (m & 0x1000)
        ++h;
    return (uint16_t) h;
}
static float FromHalf(uint16_t h)
{
    uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 0x3ff;
    uint32_t x;
    if (e == 0)
    {
        if (!m)
            x = s;
        else
        {
            float f = std::ldexp((float) m, -24);
            memcpy(&x, &f, 4);
            x |= s;
        }
    }
    else if (e == 31)
        x = s | 0x7f800000 | (m << 13);
    else
        x = s | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static ComPtr<ID3D12Resource> Tex(Gpu& g, UINT w, UINT h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl,
                                  D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = f;
    d.SampleDesc.Count = 1;
    d.Flags = fl;
    ComPtr<ID3D12Resource> r;
    CHECK(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r)));
    return r;
}
static ComPtr<ID3D12Resource> Buf(Gpu& g, UINT64 n, D3D12_HEAP_TYPE t, D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp {};
    hp.Type = t;
    D3D12_RESOURCE_DESC d {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = n;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> r;
    CHECK(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r)));
    return r;
}
static void Barrier(ID3D12GraphicsCommandList* l, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b)
{
    D3D12_RESOURCE_BARRIER x {};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    x.Transition.pResource = r;
    x.Transition.StateBefore = a;
    x.Transition.StateAfter = b;
    x.Transition.Subresource = 0;
    l->ResourceBarrier(1, &x);
}

// bytes per texel of the formats used here
static UINT Bpp(DXGI_FORMAT f)
{
    return f == DXGI_FORMAT_R16G16B16A16_FLOAT ? 8 : f == DXGI_FORMAT_R16G16_FLOAT ? 4 : 4;
}

// CPU upload of pixel data (already in the texture's format) into `t`, ending in `after`
static void Upload(Gpu& g, ID3D12Resource* t, const std::vector<uint8_t>& px, D3D12_RESOURCE_STATES from,
                   D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_DESC d = t->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 rowBytes, total;
    g.dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, &rows, &rowBytes, &total);
    auto up = Buf(g, total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* p;
    up->Map(0, nullptr, (void**) &p);
    for (UINT y = 0; y < rows; ++y)
        memcpy(p + fp.Footprint.RowPitch * y, px.data() + rowBytes * y, rowBytes);
    up->Unmap(0, nullptr);
    ComPtr<ID3D12CommandAllocator> a;
    ComPtr<ID3D12GraphicsCommandList> l;
    CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)));
    CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a.Get(), nullptr, IID_PPV_ARGS(&l)));
    if (from != D3D12_RESOURCE_STATE_COPY_DEST)
        Barrier(l.Get(), t, from, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dst {}, src {};
    dst.pResource = t;
    dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.pResource = up.Get();
    src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    src.PlacedFootprint = fp;
    l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Barrier(l.Get(), t, D3D12_RESOURCE_STATE_COPY_DEST, after);
    l->Close();
    ID3D12CommandList* c[] = { l.Get() };
    g.q->ExecuteCommandLists(1, c);
    g.WaitFor(g.Signal());
}

// a picture with smooth areas, edges and fine detail, 0..1, RGB
static void Picture(UINT w, UINT h, std::vector<float>& rgb)
{
    rgb.resize((size_t) w * h * 3);
    for (UINT y = 0; y < h; ++y)
        for (UINT x = 0; x < w; ++x)
        {
            float u = (float) x / w, v = (float) y / h, r = std::sqrt((u - .5f) * (u - .5f) + (v - .5f) * (v - .5f));
            float chk = (((x / 16) + (y / 16)) & 1) ? .15f : 0.f, ring = .5f + .5f * std::sin(r * 90.f);
            uint32_t hsh = x * 73856093u ^ y * 19349663u;
            hsh ^= hsh >> 13;
            hsh *= 0x5bd1e995u;
            float n = ((hsh >> 8) & 255) / 255.f * .06f;
            float* p = &rgb[((size_t) y * w + x) * 3];
            p[0] = std::clamp(.2f + .6f * u + chk + n, 0.f, 1.f);
            p[1] = std::clamp(.15f + .5f * ring * (1 - r) + .3f * v + n, 0.f, 1.f);
            p[2] = std::clamp(.7f - .5f * u + .25f * ring * r + n, 0.f, 1.f);
        }
}
static std::vector<uint8_t> Pack(const std::vector<float>& rgb, UINT w, UINT h, DXGI_FORMAT f)
{
    std::vector<uint8_t> o((size_t) w * h * Bpp(f));
    for (size_t i = 0; i < (size_t) w * h; ++i)
    {
        const float* p = &rgb[i * 3];
        if (f == DXGI_FORMAT_R16G16B16A16_FLOAT)
        {
            uint16_t* d = (uint16_t*) &o[i * 8];
            d[0] = ToHalf(p[0]);
            d[1] = ToHalf(p[1]);
            d[2] = ToHalf(p[2]);
            d[3] = ToHalf(1.f);
        }
        else if (f == DXGI_FORMAT_R8G8B8A8_UNORM)
        {
            for (int k = 0; k < 3; ++k)
                o[i * 4 + k] = (uint8_t) std::lround(p[k] * 255.f);
            o[i * 4 + 3] = 255;
        }
        else if (f == DXGI_FORMAT_R10G10B10A2_UNORM)
        {
            uint32_t r = (uint32_t) std::lround(p[0] * 1023.f), g = (uint32_t) std::lround(p[1] * 1023.f),
                     b = (uint32_t) std::lround(p[2] * 1023.f);
            uint32_t v = r | (g << 10) | (b << 20) | (3u << 30);
            memcpy(&o[i * 4], &v, 4);
        }
    }
    return o;
}
static void Unpack(const uint8_t* px, size_t i, DXGI_FORMAT f, float* rgb)
{
    if (f == DXGI_FORMAT_R16G16B16A16_FLOAT)
    {
        const uint16_t* d = (const uint16_t*) &px[i * 8];
        for (int k = 0; k < 3; ++k)
            rgb[k] = FromHalf(d[k]);
    }
    else if (f == DXGI_FORMAT_R8G8B8A8_UNORM)
    {
        for (int k = 0; k < 3; ++k)
            rgb[k] = px[i * 4 + k] / 255.f;
    }
    else if (f == DXGI_FORMAT_R10G10B10A2_UNORM)
    {
        uint32_t v;
        memcpy(&v, &px[i * 4], 4);
        rgb[0] = (v & 1023) / 1023.f;
        rgb[1] = ((v >> 10) & 1023) / 1023.f;
        rgb[2] = ((v >> 20) & 1023) / 1023.f;
    }
}

struct Frame
{
    ComPtr<ID3D12CommandAllocator> a;
    ComPtr<ID3D12GraphicsCommandList> l;
    UINT64 fence;
};

// one evaluation on a fresh list; returns the engine's result
static int EvalOnce(Gpu& g, void* feature, ID3D12Resource* colour, ID3D12Resource* motion, ID3D12Resource* output,
                    UINT w, UINT h, UINT mw, UINT mh, bool reset, int reuse, std::deque<Frame>& flight)
{
    while (flight.size() >= 3)
    {
        g.WaitFor(flight.front().fence);
        flight.pop_front();
    }
    Frame f;
    CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.a)));
    CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, f.a.Get(), nullptr, IID_PPV_ARGS(&f.l)));
    Eng::setReuse(reuse);
    int rc = Eng::eval(f.l.Get(), feature, nullptr, colour, nullptr, motion, output, w, h, w, h, mw, mh, 0, 0, 0, 0, 0,
                       reset ? 1 : 0, 1.f, 0, 1.f, 0.f, -1.f, 1, 1.f, 1.f);
    f.l->Close();
    ID3D12CommandList* c[] = { f.l.Get() };
    g.q->ExecuteCommandLists(1, c);
    f.fence = g.Signal();
    flight.push_back(std::move(f));
    return rc;
}

static int ModeLife(Gpu& g, const wchar_t* pack, int set, UINT w, UINT h, int rounds, int frames, int reuseEvery)
{
    std::vector<float> pic;
    Picture(w, h, pic);
    auto colour =
        Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, colour.Get(), Pack(pic, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto motion = Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, motion.Get(), std::vector<uint8_t>((size_t) w * h * 4, 0), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto output = Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!Eng::configure(pack, set))
    {
        printf("configure failed: %s\n", Eng::error());
        return 1;
    }
    const UINT64 base = g.Memory();
    printf("video memory held before the first round: %.1f MB\n", base / 1048576.0);
    int fails = 0;
    double worst = 0, once = 0;
    UINT64 warm = 0;
    for (int r = 1; r <= rounds; ++r)
    {
        std::deque<Frame> flight;
        gArena.clear();
        void* feat =
            Eng::create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
        if (!feat)
        {
            printf("round %d: create failed: %s\n", r, Eng::error());
            return 1;
        }
        if (!Eng::owns(feat))
        {
            printf("round %d: owns() is 0\n", r);
            ++fails;
        }
        for (int f = 1; f <= frames; ++f)
        {
            int mode = reuseEvery ? (f > 1 && f % reuseEvery == 0 ? 1 : 2) : 0;
            if (!EvalOnce(g, feat, colour.Get(), motion.Get(), output.Get(), w, h, w, h, f == 1, mode, flight))
            {
                printf("round %d frame %d failed: %s\n", r, f, Eng::error());
                ++fails;
                break;
            }
        }
        unsigned long long sv = 0, rs = 0, dr = 0;
        Eng::counters(feat, &sv, &rs, &dr);
        g.WaitFor(g.Signal());
        flight.clear(); // the fence the pipeline would park behind
        const double alive = ((double) g.Memory() - (double) base) / 1048576.0;
        if (r == 1)
            printf("round 1: video memory held while the feature is alive: %+.1f MB vs before the first create\n",
                   alive);
        Eng::release(feat);
        if (Eng::owns(feat))
        {
            printf("round %d: owns() still 1 after release\n", r);
            ++fails;
        }
        Eng::releaseDevice(g.dev.Get());
        const UINT64 mem = g.Memory();
        const double over = ((double) mem - (double) base) / 1048576.0;
        if (r == 1)
        {
            warm = mem;
            once = over;
        }
        worst = std::max(worst, ((double) mem - (double) warm) / 1048576.0);
        printf(
            "round %2d: saved %llu restored %llu dropped %llu | memory %+.1f MB vs before | %s | errors so far %llu\n",
            r, sv, rs, dr, over, gArena.c_str(), g.Errors(false));
    }
    const UINT64 bad = g.Errors(true);
    // The first round also warms the driver's per-device CUDA context, which stays until the device goes (a 16-byte
    // copy kernel alone holds 15.6 MB there): that one-time cost is reported, and the limit applies to growth after it.
    printf("RESULT life: rounds %d; one-time cost of the first round %.1f MB (kept by the device); growth in rounds "
           "2..%d at most %.1f MB (limit 16); D3D12 debug-layer errors %llu; failures %d => %s\n",
           rounds, once, rounds, worst, bad, fails, (!fails && !bad && worst <= 16.0) ? "PASS" : "FAIL");
    return (!fails && !bad && worst <= 16.0) ? 0 : 1;
}

#include "DlssNrVitCopyKernel.h"
#include <nvapi.h>
static int ModeCtx(Gpu& g)
{
    using Q = void*(__cdecl*) (unsigned);
    HMODULE m = LoadLibraryExW(L"nvapi64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    Q q = (Q) GetProcAddress(m, "nvapi_QueryInterface");
    auto init = (decltype(&NvAPI_Initialize)) q(0x0150e828);
    auto cm = (decltype(&NvAPI_D3D12_CreateCuModule)) q(0xad1a677d);
    auto cf = (decltype(&NvAPI_D3D12_CreateCuFunction)) q(0xe2436e22);
    auto dm = (decltype(&NvAPI_D3D12_DestroyCuModule)) q(0x41c65285);
    auto df = (decltype(&NvAPI_D3D12_DestroyCuFunction)) q(0xdf295ea6);
    init();
    const UINT64 m0 = g.Memory();
    printf("video memory before: %.1f MB\n", m0 / 1048576.0);
    NVDX_ObjectHandle mod = nullptr, fn = nullptr;
    int a = cm(g.dev.Get(), DlssNrVitCopyKernel::fatbin, (NvU32) sizeof DlssNrVitCopyKernel::fatbin, &mod);
    int b = cf(g.dev.Get(), mod, "nr_vit_copy16", &fn);
    const UINT64 m1 = g.Memory();
    printf("after creating a 16-byte-copy kernel (status %d %d): %+.1f MB\n", a, b, ((double) m1 - m0) / 1048576.0);
    df(g.dev.Get(), fn);
    dm(g.dev.Get(), mod);
    const UINT64 m2 = g.Memory();
    printf("after destroying it: %+.1f MB\n", ((double) m2 - m0) / 1048576.0);
    return 0;
}

static int ModeFormats(Gpu& g, const wchar_t* pack, int set, UINT w, UINT h, int frames)
{
    std::vector<float> pic;
    Picture(w, h, pic);
    if (!Eng::configure(pack, set))
    {
        printf("configure failed: %s\n", Eng::error());
        return 1;
    }
    const DXGI_FORMAT fm[] = { DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
                               DXGI_FORMAT_R10G10B10A2_UNORM,  DXGI_FORMAT_R8G8B8A8_TYPELESS,
                               DXGI_FORMAT_B8G8R8A8_UNORM,     DXGI_FORMAT_R11G11B10_FLOAT };
    const char* nm[] = { "RGBA16F", "RGBA8_UNORM", "R10G10B10A2", "RGBA8_TYPELESS", "BGRA8_UNORM", "R11G11B10F" };
    std::vector<float> ref; // RGBA16F in, RGBA16F out
    for (int ci = 0; ci < 6; ++ci)
        for (int oi = 0; oi < 6; ++oi)
        {
            if (!(ci == 0 || oi == 0))
                continue; // colour formats with RGBA16F out, and output formats with RGBA16F in
            if (ci == 0 && oi == 0 && !ref.empty())
                continue;
            const DXGI_FORMAT cf = fm[ci], of = fm[oi];
            const bool packable = (cf == DXGI_FORMAT_R16G16B16A16_FLOAT || cf == DXGI_FORMAT_R8G8B8A8_UNORM ||
                                   cf == DXGI_FORMAT_R10G10B10A2_UNORM);
            std::vector<uint8_t> px = packable ? Pack(pic, w, h, cf) : std::vector<uint8_t>((size_t) w * h * 4, 128);
            auto colour = Tex(g, w, h, cf, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            Upload(g, colour.Get(), px, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            auto motion =
                Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            Upload(g, motion.Get(), std::vector<uint8_t>((size_t) w * h * 4, 0), D3D12_RESOURCE_STATE_COPY_DEST,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            auto output =
                Tex(g, w, h, of, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            void* feat =
                Eng::create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
            if (!feat)
            {
                printf("create failed: %s\n", Eng::error());
                return 1;
            }
            std::deque<Frame> flight;
            int rc = 1;
            for (int f = 1; f <= frames && rc; ++f)
                rc = EvalOnce(g, feat, colour.Get(), motion.Get(), output.Get(), w, h, w, h, f == 1, 0, flight);
            if (!rc)
            {
                printf("colour %-14s output %-14s: refused: %s\n", nm[ci], nm[oi], Eng::error());
                g.WaitFor(g.Signal());
                flight.clear();
                Eng::release(feat);
                continue;
            }
            // read the output back
            D3D12_RESOURCE_DESC d = output->GetDesc();
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
            UINT rows;
            UINT64 rowBytes, total;
            g.dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, &rows, &rowBytes, &total);
            auto rb = Buf(g, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            ComPtr<ID3D12CommandAllocator> a;
            ComPtr<ID3D12GraphicsCommandList> l;
            CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)));
            CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a.Get(), nullptr, IID_PPV_ARGS(&l)));
            Barrier(l.Get(), output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION dst {}, src {};
            dst.pResource = rb.Get();
            dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dst.PlacedFootprint = fp;
            src.pResource = output.Get();
            src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            l->Close();
            ID3D12CommandList* c[] = { l.Get() };
            g.q->ExecuteCommandLists(1, c);
            g.WaitFor(g.Signal());
            flight.clear();
            uint8_t* p;
            rb->Map(0, nullptr, (void**) &p);
            std::vector<float> out((size_t) w * h * 3);
            const bool readable = (of == DXGI_FORMAT_R16G16B16A16_FLOAT || of == DXGI_FORMAT_R8G8B8A8_UNORM ||
                                   of == DXGI_FORMAT_R10G10B10A2_UNORM);
            for (UINT y = 0; y < h && readable; ++y)
                for (UINT x = 0; x < w; ++x)
                    Unpack(p + (size_t) fp.Footprint.RowPitch * y, x, of, &out[((size_t) y * w + x) * 3]);
            rb->Unmap(0, nullptr);
            if (ci == 0 && oi == 0)
            {
                ref = out;
                printf("colour %-14s output %-14s: reference\n", nm[ci], nm[oi]);
            }
            else if (readable)
            {
                // the reference run computed on RGBA16F data; the colour variants hold the same picture quantized to
                // their format
                double mad = 0, mx = 0, sq = 0;
                size_t n = out.size();
                for (size_t i = 0; i < n; ++i)
                {
                    double dd = std::fabs(out[i] - ref[i]);
                    mad += dd;
                    mx = std::max(mx, dd);
                    sq += dd * dd;
                }
                printf("colour %-14s output %-14s: mean abs diff %.5f  max %.4f  (%.1f dB) against RGBA16F in/out\n",
                       nm[ci], nm[oi], mad / n, mx, -10 * std::log10(std::max(sq / n, 1e-12)));
            }
            else
                printf("colour %-14s output %-14s: ran, output not readable here\n", nm[ci], nm[oi]);
            g.WaitFor(g.Signal());
            Eng::release(feat);
        }
    Eng::releaseDevice(g.dev.Get());
    printf("D3D12 debug-layer errors: %llu\n", g.Errors(true));
    return 0;
}

// router: the same plugin driven through the pipeline's router (DlssNr_EngineRouter.h) over N set switches (engine set,
// then Base, then engine ...). Each engine round creates a feature, runs `frames` evaluations with the Reuse bottleneck
// on every second frame, discards the recorded list of one frame (never executed, as a reset list) to check that its
// saved result is not restored, then releases behind a fence and gives the device back. The Base rounds use a stub
// forwarder.
#include "../../DlssNr_EngineRouter.h"

static void* __cdecl StubFwdCreate(const wchar_t*, const wchar_t*, ID3D12Device*, ID3D12GraphicsCommandList*, void*,
                                   unsigned, unsigned, int, float, int, float, float, float, int, int)
{
    static char token[8];
    return token;
}
static int __cdecl StubFwdEval(ID3D12GraphicsCommandList*, void*, void*, ID3D12Resource*, ID3D12Resource*,
                               ID3D12Resource*, ID3D12Resource*, unsigned, unsigned, unsigned, unsigned, unsigned,
                               unsigned, unsigned, unsigned, unsigned, unsigned, int, int, float, int, float, float,
                               float, int, float, float)
{
    return 1;
}
static void __cdecl StubFwdRelease(void*) {}

static std::shared_ptr<std::atomic<int>> gWatched;
static bool RouterWatcher(ID3D12GraphicsCommandList*, const std::shared_ptr<std::atomic<int>>& state)
{
    gWatched = state;
    return true;
}
static void RouterAddRef(ID3D12Device*) {}

static int ModeRouter(Gpu& g, const wchar_t* pack, int set, UINT w, UINT h, int switches, int frames)
{
    using namespace DlssNr::EngineRouter;
    std::vector<float> pic;
    Picture(w, h, pic);
    auto colour =
        Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, colour.Get(), Pack(pic, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto motion = Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, motion.Get(), std::vector<uint8_t>((size_t) w * h * 4, 0), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto output = Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    Router router;
    router.SetForwarder({ StubFwdCreate, StubFwdEval, StubFwdRelease, nullptr });
    Plugin plugin;
    plugin.create = Eng::create;
    plugin.evaluate = Eng::eval;
    plugin.release = Eng::release;
    plugin.error = Eng::error;
    plugin.configure = Eng::configure;
    plugin.setReuse = Eng::setReuse;
    plugin.releaseDevice = Eng::releaseDevice;
    router.SetPlugin(plugin);
    router.SetWatcher(RouterWatcher, RouterAddRef);
    router.SetWeights(set);

    const UINT64 base = g.Memory();
    int fails = 0;
    double worst = 0;
    UINT64 warm = 0;
    for (int s = 1; s <= switches; ++s)
    {
        const bool engineRound = (s % 2) == 1;
        router.SetState(engineRound, engineRound, pack);
        std::deque<Frame> flight;
        void* feat =
            router.Create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
        if (!feat || router.Owns(feat) != engineRound)
        {
            printf("switch %d: create gave the wrong backend (%s)\n", s, router.LastError().c_str());
            ++fails;
            if (!feat)
                return 1;
        }
        const auto before = router.GetCounters();
        const int discardFrame = engineRound ? frames / 2 : -1;
        bool discardedSaveSeen = false;
        for (int f = 1; f <= frames; ++f)
        {
            while (flight.size() >= 3)
            {
                g.WaitFor(flight.front().fence);
                flight.pop_front();
            }
            Frame fr;
            CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&fr.a)));
            CHECK(
                g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, fr.a.Get(), nullptr, IID_PPV_ARGS(&fr.l)));
            router.SetHints({ 2, f, false });
            const int rc =
                router.Evaluate(fr.l.Get(), feat, nullptr, colour.Get(), nullptr, motion.Get(), output.Get(), w, h, w,
                                h, w, h, 0, 0, 0, 0, 0, f == 1 ? 1 : 0, 1.f, 0, 1.f, 0.f, -1.f, 1, 1.f, 1.f);
            if (rc != 1)
            {
                printf("switch %d frame %d failed: %s\n", s, f, router.LastError().c_str());
                ++fails;
                break;
            }
            fr.l->Close();
            if (f == discardFrame)
            {
                // this list is reset without being executed: its saved result must never be restored
                if (gWatched)
                    gWatched->store((int) DlssNr::EngineRules::SaveState::Discarded);
                discardedSaveSeen = true;
                fr.fence = g.fence->GetCompletedValue();
            }
            else
            {
                ID3D12CommandList* c[] = { fr.l.Get() };
                g.q->ExecuteCommandLists(1, c);
                fr.fence = g.Signal();
                if (gWatched && engineRound)
                    gWatched->store((int) DlssNr::EngineRules::SaveState::Done);
            }
            flight.push_back(std::move(fr));
        }
        const auto after = router.GetCounters();
        if (engineRound)
        {
            // Frame f is a reuse frame when f is odd and no save was discarded just before it; the discarded one costs
            // one reuse (it saves again instead)
            const unsigned reuses = after.reuses - before.reuses, saves = after.saves - before.saves;
            printf("switch %2d: engine, saves %u reuses %u%s\n", s, saves, reuses,
                   discardedSaveSeen ? " (one list discarded)" : "");
            if (reuses == 0 || saves == 0)
                ++fails;
        }
        else
            printf("switch %2d: Base (stub forwarder), engine evaluations %u\n", s,
                   after.engineEvaluates - before.engineEvaluates);
        g.WaitFor(g.Signal());
        flight.clear();
        router.Release(feat);
        if (router.EngineFeatures() != 0)
        {
            printf("switch %d: an engine feature is still held after release\n", s);
            ++fails;
        }
        // the device is given back once the last engine feature is gone and the GPU is done with it
        for (const auto& owned : router.TakeDevices())
            Eng::releaseDevice(owned.device);
        const UINT64 mem = g.Memory();
        if (s == 1)
            warm = mem;
        worst = std::max(worst, ((double) mem - (double) warm) / 1048576.0);
        printf("           memory %+.1f MB vs before | errors so far %llu\n",
               ((double) mem - (double) base) / 1048576.0, g.Errors(false));
    }
    const UINT64 bad = g.Errors(true);
    printf("RESULT router: %d switches; growth after the first at most %.1f MB (limit 16); D3D12 debug-layer errors "
           "%llu; failures %d => %s\n",
           switches, worst, bad, fails, (!fails && !bad && worst <= 16.0) ? "PASS" : "FAIL");
    return (!fails && !bad && worst <= 16.0) ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------------
// The modes below drive the same plugin through the router (Review Pass fixes): many model sizes with the retire path,
// a colour format the engine cannot read mapped to RGBA16F, a motion rectangle copied out of a bigger texture, a forced
// evaluate failure.
// ---------------------------------------------------------------------------------------------------------------------
#include "../../../shaders/dlssnr/DlssNr_MotionCrop.h"

static void SetupRouter(DlssNr::EngineRouter::Router& router, int set)
{
    using namespace DlssNr::EngineRouter;
    router.SetForwarder({ StubFwdCreate, StubFwdEval, StubFwdRelease, nullptr });
    Plugin plugin;
    plugin.create = Eng::create;
    plugin.evaluate = Eng::eval;
    plugin.release = Eng::release;
    plugin.error = Eng::error;
    plugin.configure = Eng::configure;
    plugin.setReuse = Eng::setReuse;
    plugin.releaseDevice = Eng::releaseDevice;
    plugin.retireIdle = Eng::retireIdle;
    plugin.freeRetired = Eng::freeRetired;
    router.SetPlugin(plugin);
    router.SetWatcher(RouterWatcher, RouterAddRef);
    router.SetWeights(set);
}

// weights: the Router's hold across a change of weights (Router::HoldCreate / DeviceReleased). A plugin that keeps each
// weights name on the GPU (INT8, FP8) must see the old weights leave before the new ones load, and nothing may grow:
// first..first+count-1, then the first again, a feature each. --set is the first weights number (INT8 1, FP8 5) and
// --rounds how many weights follow it (INT8 4, FP8 2).
static int ModeWeights(Gpu& g, const wchar_t* pack, int first0, int count, int kind, UINT w, UINT h, int frames)
{
    using namespace DlssNr::EngineRouter;
    std::vector<float> pic;
    Picture(w, h, pic);
    auto colour =
        Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, colour.Get(), Pack(pic, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto motion = Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, motion.Get(), std::vector<uint8_t>((size_t) w * h * 4, 0), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto output = Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    Router router;
    SetupRouter(router, first0);
    // INT8 and FP8 keep every weights name they used until the set's objects of the device are released
    Plugin plugin = router.GetPlugin();
    plugin.holdsWeights = kind == 1 || kind == 2;
    router.SetPlugin(plugin);
    router.SetState(true, true, pack);

    std::vector<int> order;
    for (int i = 0; i < count; ++i)
        order.push_back(first0 + i);
    order.push_back(first0);
    const UINT64 base = g.Memory();
    UINT64 warm = 0;
    double worst = 0;
    int fails = 0;
    bool first = true;
    for (size_t s = 0; s < order.size(); ++s)
    {
        router.SetWeights(order[s]);
        // right after a change the hold must be on (when the plugin holds weights and a device still carries others)
        const bool hold = router.HoldCreate(g.dev.Get(), 1);
        const bool expect = plugin.holdsWeights && !first;
        if (hold != expect)
        {
            printf("weights %d: HoldCreate returned %d, expected %d\n", order[s], (int) hold, (int) expect);
            ++fails;
        }
        if (hold)
        {
            // what the pipeline does a few frames later: the old feature is gone and the GPU is done with it
            for (const auto& owned : router.TakeDevices())
            {
                Eng::releaseDevice(owned.device);
                router.DeviceReleased(owned);
            }
            if (router.HoldCreate(g.dev.Get(), 1))
            {
                printf("weights %d: the hold stays after the device was released\n", order[s]);
                ++fails;
            }
        }
        first = false;
        std::deque<Frame> flight;
        void* feat =
            router.Create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
        if (!feat || !router.Owns(feat))
        {
            printf("weights %d: create failed (%s)\n", order[s], router.LastError().c_str());
            return 1;
        }
        for (int f = 1; f <= frames; ++f)
        {
            while (flight.size() >= 3)
            {
                g.WaitFor(flight.front().fence);
                flight.pop_front();
            }
            Frame fr;
            CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&fr.a)));
            CHECK(
                g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, fr.a.Get(), nullptr, IID_PPV_ARGS(&fr.l)));
            router.SetHints({ 2, f, false });
            const int rc =
                router.Evaluate(fr.l.Get(), feat, nullptr, colour.Get(), nullptr, motion.Get(), output.Get(), w, h, w,
                                h, w, h, 0, 0, 0, 0, 0, f == 1 ? 1 : 0, 1.f, 0, 1.f, 0.f, -1.f, 1, 1.f, 1.f);
            if (rc != 1)
            {
                printf("weights %d frame %d failed: %s\n", order[s], f, router.LastError().c_str());
                ++fails;
                break;
            }
            fr.l->Close();
            ID3D12CommandList* c[] = { fr.l.Get() };
            g.q->ExecuteCommandLists(1, c);
            fr.fence = g.Signal();
            if (gWatched)
                gWatched->store((int) DlssNr::EngineRules::SaveState::Done);
            flight.push_back(std::move(fr));
        }
        g.WaitFor(g.Signal());
        flight.clear();
        router.Release(feat);
        // the device stays noted until the pipeline hands it back: the next create must wait (checked at the top)
        const UINT64 mem = g.Memory();
        if (s == 0)
            warm = mem;
        worst = std::max(worst, ((double) mem - (double) warm) / 1048576.0);
        printf("weights %d: ok | memory %+.1f MB vs before | errors so far %llu\n", order[s],
               ((double) mem - (double) base) / 1048576.0, g.Errors(false));
    }
    for (const auto& owned : router.TakeDevices())
    {
        Eng::releaseDevice(owned.device);
        router.DeviceReleased(owned);
    }
    // a hold that is never released gives up after its limit and says so
    {
        // the device carries the first weights: a create of the next ones has to wait
        router.SetWeights(first0 + 1);
        void* f2 =
            router.Create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
        router.SetWeights(first0);
        const auto t0 = std::chrono::steady_clock::now();
        const bool held = router.HoldCreate(g.dev.Get(), 1, t0);
        const bool late = router.HoldCreate(g.dev.Get(), 1, t0 + std::chrono::milliseconds(4000));
        if (f2 && plugin.holdsWeights && (!held || late || router.HoldsGivenUp() != 1))
        {
            printf("hold limit: held %d late %d gaveUp %u\n", (int) held, (int) late, router.HoldsGivenUp());
            ++fails;
        }
        if (f2)
        {
            g.WaitFor(g.Signal());
            router.Release(f2);
        }
        for (const auto& owned : router.TakeDevices())
            Eng::releaseDevice(owned.device);
    }
    const UINT64 bad = g.Errors(true);
    printf("RESULT weights: %zu changes; growth after the first at most %.1f MB (limit 16); D3D12 debug-layer errors "
           "%llu; failures %d => %s\n",
           order.size(), worst, bad, fails, (!fails && !bad && worst <= 16.0) ? "PASS" : "FAIL");
    return (!fails && !bad && worst <= 16.0) ? 0 : 1;
}

// Reads a texture back as raw bytes (the texture is left in `state`)
static std::vector<uint8_t> ReadTexture(Gpu& g, ID3D12Resource* tex, D3D12_RESOURCE_STATES state)
{
    D3D12_RESOURCE_DESC d = tex->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 rowBytes, total;
    g.dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, &rows, &rowBytes, &total);
    auto rb = Buf(g, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    ComPtr<ID3D12CommandAllocator> a;
    ComPtr<ID3D12GraphicsCommandList> l;
    CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)));
    CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a.Get(), nullptr, IID_PPV_ARGS(&l)));
    Barrier(l.Get(), tex, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst {}, src {};
    dst.pResource = rb.Get();
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint = fp;
    src.pResource = tex;
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Barrier(l.Get(), tex, D3D12_RESOURCE_STATE_COPY_SOURCE, state);
    l->Close();
    ID3D12CommandList* c[] = { l.Get() };
    g.q->ExecuteCommandLists(1, c);
    g.WaitFor(g.Signal());
    uint8_t* p;
    rb->Map(0, nullptr, (void**) &p);
    std::vector<uint8_t> out((size_t) d.Width * d.Height * 8);
    const size_t row = (size_t) d.Width * 8;
    for (UINT y = 0; y < d.Height; ++y)
        memcpy(out.data() + y * row, p + (size_t) fp.Footprint.RowPitch * y, row);
    rb->Unmap(0, nullptr);
    return out;
}

static uint64_t Fnv(const std::vector<uint8_t>& v)
{
    uint64_t h = 1469598103934665603ull;
    for (uint8_t c : v)
    {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

// sizes: N different model sizes in one session, one feature each (4 frames), released, with the buffers the engine set
// aside freed behind a fence (Plugin::retireIdle / freeRetired, as the pipeline does)
static int ModeSizes(Gpu& g, const wchar_t* pack, int set, int count, int frames)
{
    using namespace DlssNr::EngineRouter;
    Router router;
    SetupRouter(router, set);
    router.SetState(true, true, pack);
    const UINT sizes[][2] = { { 960, 540 },   { 1024, 576 },  { 1152, 648 },  { 1280, 720 },  { 1408, 792 },
                              { 1536, 864 },  { 1664, 936 },  { 1792, 1008 }, { 1920, 1080 }, { 2048, 1152 },
                              { 2304, 1296 }, { 2560, 1440 }, { 1600, 900 },  { 1344, 756 } };
    const int n = std::min<int>(count, (int) (sizeof(sizes) / sizeof(sizes[0])));
    const UINT64 base = g.Memory();
    int fails = 0;
    UINT64 afterEight = 0, last = 0;
    for (int i = 0; i < n; ++i)
    {
        const UINT w = sizes[i][0], h = sizes[i][1];
        std::vector<float> pic;
        Picture(w, h, pic);
        auto colour =
            Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        Upload(g, colour.Get(), Pack(pic, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        auto motion = Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        Upload(g, motion.Get(), std::vector<uint8_t>((size_t) w * h * 4, 0), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        auto output = Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        std::deque<Frame> flight;
        void* feat =
            router.Create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
        if (!feat || !router.Owns(feat))
        {
            printf("size %2d %ux%u: create failed or went to Base: %s\n", i + 1, w, h, router.LastError().c_str());
            ++fails;
            continue;
        }
        for (int f = 1; f <= frames; ++f)
        {
            while (flight.size() >= 3)
            {
                g.WaitFor(flight.front().fence);
                flight.pop_front();
            }
            Frame fr;
            CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&fr.a)));
            CHECK(
                g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, fr.a.Get(), nullptr, IID_PPV_ARGS(&fr.l)));
            router.SetHints({ 2, f, false });
            const int rc =
                router.Evaluate(fr.l.Get(), feat, nullptr, colour.Get(), nullptr, motion.Get(), output.Get(), w, h, w,
                                h, w, h, 0, 0, 0, 0, 0, f == 1 ? 1 : 0, 1.f, 0, 1.f, 0.f, -1.f, 1, 1.f, 1.f);
            if (rc != 1)
            {
                printf("size %2d %ux%u frame %d failed: %s\n", i + 1, w, h, f, router.LastError().c_str());
                ++fails;
                break;
            }
            fr.l->Close();
            ID3D12CommandList* c[] = { fr.l.Get() };
            g.q->ExecuteCommandLists(1, c);
            fr.fence = g.Signal();
            if (gWatched)
                gWatched->store((int) DlssNr::EngineRules::SaveState::Done);
            flight.push_back(std::move(fr));
        }
        g.WaitFor(g.Signal());
        flight.clear();
        router.Release(feat);
        // what the engine set aside is freed once the GPU is done with every list recorded before: here, now
        g.WaitFor(g.Signal());
        for (const auto& r : router.TakeRetired())
            if (Eng::freeRetired)
                Eng::freeRetired(r.device, r.ticket); // (this harness's reference function does nothing)
        for (const auto& owned : router.TakeDevices())
            Eng::releaseDevice(owned.device);
        last = g.Memory();
        if (i == 7)
            afterEight = last;
        printf("size %2d %4ux%-4u: ok, memory %+.1f MB vs start | errors so far %llu\n", i + 1, w, h,
               ((double) last - (double) base) / 1048576.0, g.Errors(false));
    }
    const UINT64 bad = g.Errors(true);
    const double growth = afterEight ? ((double) last - (double) afterEight) / 1048576.0 : 0.0;
    printf(
        "RESULT sizes: %d sizes; memory growth after the 8th size %.1f MB (limit 64); D3D12 debug-layer errors %llu; "
        "failures %d => %s\n",
        n, growth, bad, fails, (!fails && !bad && growth <= 64.0 && n >= 9) ? "PASS" : "FAIL");
    return (!fails && !bad && growth <= 64.0 && n >= 9) ? 0 : 1;
}

// R11G11B10F game: the engine takes RGBA16F, so the pipeline makes its colour and output surfaces RGBA16F. A picture
// quantised to R11G11B10F precision goes in as RGBA16F and runs; the format itself is refused with a clear message
static float QuantR11(float v)
{
    // 6-bit mantissa floats (11-bit channel: 5 exponent, 6 mantissa) for 0..1
    if (v <= 0.f)
        return 0.f;
    int e;
    const float m = std::frexp(v, &e);
    return std::ldexp(std::round(m * 128.f) / 128.f, e);
}
static int ModeMapped(Gpu& g, const wchar_t* pack, int set, UINT w, UINT h, int frames)
{
    using namespace DlssNr::EngineRouter;
    std::vector<float> pic;
    Picture(w, h, pic);
    std::vector<float> q = pic;
    for (auto& v : q)
        v = QuantR11(v);
    Router router;
    SetupRouter(router, set);
    router.SetState(true, true, pack);
    auto run = [&](const std::vector<float>& src, DXGI_FORMAT colourFormat, std::vector<uint8_t>& out) -> bool
    {
        std::vector<uint8_t> px = colourFormat == DXGI_FORMAT_R16G16B16A16_FLOAT
                                      ? Pack(src, w, h, colourFormat)
                                      : std::vector<uint8_t>((size_t) w * h * 4, 128);
        auto colour = Tex(g, w, h, colourFormat, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        Upload(g, colour.Get(), px, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        auto motion = Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        Upload(g, motion.Get(), std::vector<uint8_t>((size_t) w * h * 4, 0), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        auto output = Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        void* feat =
            router.Create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
        if (!feat || !router.Owns(feat))
        {
            printf("create failed: %s\n", router.LastError().c_str());
            return false;
        }
        std::deque<Frame> flight;
        bool ok = true;
        for (int f = 1; f <= frames && ok; ++f)
        {
            while (flight.size() >= 3)
            {
                g.WaitFor(flight.front().fence);
                flight.pop_front();
            }
            Frame fr;
            CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&fr.a)));
            CHECK(
                g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, fr.a.Get(), nullptr, IID_PPV_ARGS(&fr.l)));
            router.SetHints({ 2, f, false });
            ok = router.Evaluate(fr.l.Get(), feat, nullptr, colour.Get(), nullptr, motion.Get(), output.Get(), w, h, w,
                                 h, w, h, 0, 0, 0, 0, 0, f == 1 ? 1 : 0, 1.f, 0, 1.f, 0.f, -1.f, 1, 1.f, 1.f) == 1;
            fr.l->Close();
            ID3D12CommandList* c[] = { fr.l.Get() };
            g.q->ExecuteCommandLists(1, c);
            fr.fence = g.Signal();
            flight.push_back(std::move(fr));
        }
        g.WaitFor(g.Signal());
        flight.clear();
        if (ok)
            out = ReadTexture(g, output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        else
            printf("   evaluate refused: %s\n", router.LastError().c_str());
        router.Release(feat);
        g.WaitFor(g.Signal());
        for (const auto& owned : router.TakeDevices())
            Eng::releaseDevice(owned.device);
        return ok;
    };
    std::vector<uint8_t> ref, mapped, direct;
    int fails = 0;
    if (!run(pic, DXGI_FORMAT_R16G16B16A16_FLOAT, ref))
        ++fails;
    if (!run(q, DXGI_FORMAT_R16G16B16A16_FLOAT, mapped))
        ++fails;
    // the format itself: refused with a message, never a crash
    const bool directRuns = run(q, DXGI_FORMAT_R11G11B10_FLOAT, direct);
    printf("R11G11B10F colour passed directly: %s\n", directRuns ? "ran (unexpected)" : "refused (as intended)");
    if (directRuns)
        ++fails;
    double sq = 0;
    size_t n = 0;
    if (!ref.empty() && ref.size() == mapped.size())
    {
        const uint16_t* a = (const uint16_t*) ref.data();
        const uint16_t* b = (const uint16_t*) mapped.data();
        for (size_t i = 0; i < ref.size() / 2; i += 4)
            for (int k = 0; k < 3; ++k)
            {
                const double d = FromHalf(a[i + k]) - FromHalf(b[i + k]);
                sq += d * d;
                ++n;
            }
    }
    const double db = n ? -10 * std::log10(std::max(sq / n, 1e-12)) : 0;
    const UINT64 bad = g.Errors(true);
    printf("RESULT mapped: the R11G11B10F-precision picture on RGBA16F surfaces runs; %.1f dB against the unquantised "
           "RGBA16F picture; debug-layer errors %llu; failures %d => %s\n",
           db, bad, fails, (!fails && !bad && db > 30.0) ? "PASS" : "FAIL");
    return (!fails && !bad && db > 30.0) ? 0 : 1;
}

// crop: the same motion in a full texture and in a rectangle of a bigger one (copied out with
// DlssNr::CopyMotionRegion, the commands the pipeline records): the engine's picture must be bit-identical
static int ModeCrop(Gpu& g, const wchar_t* pack, int set, UINT w, UINT h, int frames)
{
    using namespace DlssNr::EngineRouter;
    std::vector<float> pic;
    Picture(w, h, pic);
    const UINT bx = 96, by = 40, bw = w + 256, bh = h + 128;
    // a motion that varies over the picture (RG16F bytes)
    auto motionAt = [&](UINT x, UINT y, uint16_t* rg)
    {
        rg[0] = ToHalf(3.f * std::sin(x * 0.013f) + 1.5f);
        rg[1] = ToHalf(2.f * std::cos(y * 0.011f) - 0.5f);
    };
    std::vector<uint8_t> full((size_t) w * h * 4), big((size_t) bw * bh * 4);
    for (UINT y = 0; y < h; ++y)
        for (UINT x = 0; x < w; ++x)
            motionAt(x, y, (uint16_t*) &full[((size_t) y * w + x) * 4]);
    for (UINT y = 0; y < bh; ++y)
        for (UINT x = 0; x < bw; ++x)
        {
            uint16_t* rg = (uint16_t*) &big[((size_t) y * bw + x) * 4];
            if (x >= bx && x < bx + w && y >= by && y < by + h)
                motionAt(x - bx, y - by, rg);
            else
            {
                rg[0] = ToHalf(40.f); // outside the rectangle: a value that would ruin the picture if it leaked in
                rg[1] = ToHalf(-40.f);
            }
        }
    Router router;
    SetupRouter(router, set);
    router.SetState(true, true, pack);
    auto colour =
        Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, colour.Get(), Pack(pic, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto fullTex = Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, fullTex.Get(), full, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bigTex = Tex(g, bw, bh, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, bigTex.Get(), big, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto cropped = Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    {
        // born in UAV state; it lives where the engine reads it
        ComPtr<ID3D12CommandAllocator> a;
        ComPtr<ID3D12GraphicsCommandList> l;
        CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)));
        CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a.Get(), nullptr, IID_PPV_ARGS(&l)));
        Barrier(l.Get(), cropped.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        l->Close();
        ID3D12CommandList* c[] = { l.Get() };
        g.q->ExecuteCommandLists(1, c);
        g.WaitFor(g.Signal());
    }
    auto run = [&](bool useCrop) -> std::vector<uint8_t>
    {
        auto output = Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        void* feat =
            router.Create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
        if (!feat)
            return {};
        std::deque<Frame> flight;
        for (int f = 1; f <= frames; ++f)
        {
            while (flight.size() >= 3)
            {
                g.WaitFor(flight.front().fence);
                flight.pop_front();
            }
            Frame fr;
            CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&fr.a)));
            CHECK(
                g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, fr.a.Get(), nullptr, IID_PPV_ARGS(&fr.l)));
            ID3D12Resource* m = fullTex.Get();
            if (useCrop)
            {
                DlssNr::CopyMotionRegion(fr.l.Get(), bigTex.Get(), cropped.Get(), bx, by, w, h);
                m = cropped.Get();
            }
            router.SetHints({ 2, f, false });
            router.Evaluate(fr.l.Get(), feat, nullptr, colour.Get(), nullptr, m, output.Get(), w, h, w, h, w, h, 0, 0,
                            0, 0, 0, f == 1 ? 1 : 0, 1.f, 0, 1.f, 0.f, -1.f, 1, 1.f, 1.f);
            fr.l->Close();
            ID3D12CommandList* c[] = { fr.l.Get() };
            g.q->ExecuteCommandLists(1, c);
            fr.fence = g.Signal();
            flight.push_back(std::move(fr));
        }
        g.WaitFor(g.Signal());
        flight.clear();
        auto out = ReadTexture(g, output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        router.Release(feat);
        g.WaitFor(g.Signal());
        for (const auto& owned : router.TakeDevices())
            Eng::releaseDevice(owned.device);
        return out;
    };
    const auto a = run(false), b = run(true), c2 = run(false);
    const UINT64 bad = g.Errors(true);
    const bool deterministic = !a.empty() && Fnv(a) == Fnv(c2);
    const bool same = !a.empty() && Fnv(a) == Fnv(b);
    printf("full texture %016llx | crop of %ux%u at %u,%u %016llx | full again %016llx\n", (unsigned long long) Fnv(a),
           bw, bh, bx, by, (unsigned long long) Fnv(b), (unsigned long long) Fnv(c2));
    printf("RESULT crop: crop %s the full texture; full runs are %s; debug-layer errors %llu => %s\n",
           same ? "equals" : "DIFFERS from", deterministic ? "repeatable" : "NOT repeatable", bad,
           (same && deterministic && !bad) ? "PASS" : "FAIL");
    return (same && deterministic && !bad) ? 0 : 1;
}

// fail: a real engine evaluation refused (the evaluation's size differs from the feature's): that frame is reported as
// failed (the picture passes through), the router says so once and stops using the engine, the next create is Base
static int ModeFail(Gpu& g, const wchar_t* pack, int set, UINT w, UINT h)
{
    using namespace DlssNr::EngineRouter;
    std::vector<float> pic;
    Picture(w, h, pic);
    Router router;
    SetupRouter(router, set);
    router.SetState(true, true, pack);
    auto colour =
        Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, colour.Get(), Pack(pic, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto motion = Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, motion.Get(), std::vector<uint8_t>((size_t) w * h * 4, 0), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto output = Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    int fails = 0;
    auto check = [&](bool ok, const char* what)
    {
        printf("   %-70s %s\n", what, ok ? "ok" : "FAILED");
        if (!ok)
            ++fails;
    };
    void* feat = router.Create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
    check(feat && router.Owns(feat) && router.WouldRun(), "engine feature made, engine would run");
    std::deque<Frame> flight;
    auto frame = [&](UINT evalW, UINT evalH, bool reset) -> int
    {
        Frame fr;
        CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&fr.a)));
        CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, fr.a.Get(), nullptr, IID_PPV_ARGS(&fr.l)));
        router.SetHints({ 2, 1, false });
        const int rc =
            router.Evaluate(fr.l.Get(), feat, nullptr, colour.Get(), nullptr, motion.Get(), output.Get(), evalW, evalH,
                            evalW, evalH, w, h, 0, 0, 0, 0, 0, reset ? 1 : 0, 1.f, 0, 1.f, 0.f, -1.f, 1, 1.f, 1.f);
        fr.l->Close();
        ID3D12CommandList* c[] = { fr.l.Get() };
        g.q->ExecuteCommandLists(1, c);
        fr.fence = g.Signal();
        flight.push_back(std::move(fr));
        return rc;
    };
    router.ClearEvalFailure();
    check(frame(w, h, true) == 1, "a good frame evaluates");
    check(!router.TakeEvalFailure(), "no failure reported after a good frame");
    router.ClearEvalFailure();
    const int bad = frame(w - 16, h - 16, false); // refused by the engine
    check(bad == 0, "the forced bad frame returns failure (the picture is not touched)");
    check(router.TakeEvalFailure() && !router.TakeEvalFailure(), "the failure is reported exactly once");
    check(!router.WouldRun(), "the engine is not used any more");
    printf("   engine says: %s\n", router.LastError().c_str());
    g.WaitFor(g.Signal());
    flight.clear();
    router.Release(feat);
    g.WaitFor(g.Signal());
    for (const auto& owned : router.TakeDevices())
        Eng::releaseDevice(owned.device);
    void* next = router.Create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
    check(next && !router.Owns(next), "the next create is Base (the forwarder)");
    router.Release(next);
    const UINT64 errors = g.Errors(true);
    printf("RESULT fail: failures %d; D3D12 debug-layer errors %llu => %s\n", fails, errors,
           (!fails && !errors) ? "PASS" : "FAIL");
    return (!fails && !errors) ? 0 : 1;
}

// ---- engine kinds: run (timing, output, repeatability) and multi (several plugin DLLs live at once)
// ---------------------------------------------------------------------------------------------------------------
static uint32_t Crc32(const uint8_t* p, size_t n, uint32_t crc = 0xFFFFFFFFu)
{
    static uint32_t table[256];
    static bool made = false;
    if (!made)
    {
        for (uint32_t i = 0; i < 256; ++i)
        {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        made = true;
    }
    for (size_t i = 0; i < n; ++i)
        crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    return crc;
}

// A picture from a DX10 .dds (R8G8B8A8_UNORM, what the earlier benches used) resized to w x h, or the synthetic one
static void LoadPicture(const std::wstring& dds, UINT w, UINT h, std::vector<float>& rgb)
{
    if (dds.empty())
    {
        Picture(w, h, rgb);
        return;
    }
    FILE* f = nullptr;
    _wfopen_s(&f, dds.c_str(), L"rb");
    if (!f)
    {
        fprintf(stderr, "cannot open %ls\n", dds.c_str());
        exit(2);
    }
    uint8_t head[148];
    fread(head, 1, sizeof head, f);
    uint32_t sh = 0, sw = 0;
    memcpy(&sh, head + 12, 4);
    memcpy(&sw, head + 16, 4);
    std::vector<uint8_t> px((size_t) sw * sh * 4);
    fread(px.data(), 1, px.size(), f);
    fclose(f);
    rgb.resize((size_t) w * h * 3);
    for (UINT y = 0; y < h; ++y)
        for (UINT x = 0; x < w; ++x)
        {
            const float fx = (x + .5f) * sw / w - .5f, fy = (y + .5f) * sh / h - .5f;
            const int x0 = std::clamp((int) std::floor(fx), 0, (int) sw - 1),
                      y0 = std::clamp((int) std::floor(fy), 0, (int) sh - 1);
            const int x1 = std::min(x0 + 1, (int) sw - 1), y1 = std::min(y0 + 1, (int) sh - 1);
            const float ax = std::clamp(fx - x0, 0.f, 1.f), ay = std::clamp(fy - y0, 0.f, 1.f);
            for (int k = 0; k < 3; ++k)
            {
                auto at = [&](int xx, int yy) { return px[((size_t) yy * sw + xx) * 4 + k] / 255.f; };
                rgb[((size_t) y * w + x) * 3 + k] = (at(x0, y0) * (1 - ax) + at(x1, y0) * ax) * (1 - ay) +
                                                    (at(x0, y1) * (1 - ax) + at(x1, y1) * ax) * ay;
            }
        }
}

// GPU time of each evaluation (timestamps around it on the direct queue)
struct Timer
{
    ComPtr<ID3D12QueryHeap> heap;
    ComPtr<ID3D12Resource> readback;
    UINT count = 0;
    void Init(Gpu& g, UINT frames)
    {
        count = frames * 2;
        D3D12_QUERY_HEAP_DESC qd {};
        qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qd.Count = count;
        CHECK(g.dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&heap)));
        readback = Buf(g, count * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    }
};

static int ModeRun(Gpu& g, const wchar_t* pack, int set, UINT w, UINT h, int frames, const std::wstring& dds,
                   const std::wstring& outFile, const std::wstring& csv)
{
    std::vector<float> pic;
    LoadPicture(dds, w, h, pic);
    auto colour =
        Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, colour.Get(), Pack(pic, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto motion = Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, motion.Get(), std::vector<uint8_t>((size_t) w * h * 4, 0), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto output = Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!Eng::configure(pack, set))
    {
        printf("configure failed: %s\n", Eng::error());
        return 1;
    }
    void* feat = Eng::create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f, -1.f, 1, 1);
    if (!feat)
    {
        printf("create failed: %s\n", Eng::error());
        return 1;
    }
    Timer t;
    t.Init(g, (UINT) frames);
    std::vector<ComPtr<ID3D12CommandAllocator>> keep;
    for (int f = 1; f <= frames; ++f)
    {
        ComPtr<ID3D12CommandAllocator> a;
        ComPtr<ID3D12GraphicsCommandList> l;
        CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)));
        CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a.Get(), nullptr, IID_PPV_ARGS(&l)));
        l->EndQuery(t.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT) (f - 1) * 2);
        Eng::setReuse(0); // every frame in full: what the kinds without Reuse do, and the fair figure for the others
        const int rc = Eng::eval(l.Get(), feat, nullptr, colour.Get(), nullptr, motion.Get(), output.Get(), w, h, w, h,
                                 w, h, 0, 0, 0, 0, 0, f == 1 ? 1 : 0, 1.f, 0, 1.f, 0.f, -1.f, 1, 1.f, 1.f);
        if (!rc)
        {
            printf("frame %d failed: %s\n", f, Eng::error());
            return 1;
        }
        l->EndQuery(t.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT) (f - 1) * 2 + 1);
        if (f == frames)
            l->ResolveQueryData(t.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, t.count, t.readback.Get(), 0);
        l->Close();
        ID3D12CommandList* c[] = { l.Get() };
        g.q->ExecuteCommandLists(1, c);
        g.WaitFor(g.Signal());
        keep.push_back(a);
    }
    // the last output back to the CPU
    D3D12_RESOURCE_DESC d = output->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 rowBytes, total;
    g.dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, &rows, &rowBytes, &total);
    auto rb = Buf(g, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    {
        ComPtr<ID3D12CommandAllocator> a;
        ComPtr<ID3D12GraphicsCommandList> l;
        CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)));
        CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a.Get(), nullptr, IID_PPV_ARGS(&l)));
        Barrier(l.Get(), output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION dst {}, src {};
        dst.pResource = rb.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = fp;
        src.pResource = output.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        l->Close();
        ID3D12CommandList* c[] = { l.Get() };
        g.q->ExecuteCommandLists(1, c);
        g.WaitFor(g.Signal());
    }
    uint8_t* p = nullptr;
    rb->Map(0, nullptr, (void**) &p);
    uint32_t crc = 0xFFFFFFFFu;
    std::vector<float> outRgb((size_t) w * h * 3);
    for (UINT y = 0; y < h; ++y)
    {
        crc = Crc32(p + (size_t) fp.Footprint.RowPitch * y, (size_t) w * 8, crc);
        for (UINT x = 0; x < w; ++x)
            Unpack(p + (size_t) fp.Footprint.RowPitch * y, x, DXGI_FORMAT_R16G16B16A16_FLOAT,
                   &outRgb[((size_t) y * w + x) * 3]);
    }
    rb->Unmap(0, nullptr);
    crc ^= 0xFFFFFFFFu;
    if (!outFile.empty())
    {
        FILE* f = nullptr;
        _wfopen_s(&f, outFile.c_str(), L"wb");
        fwrite(outRgb.data(), 4, outRgb.size(), f);
        fclose(f);
    }
    // times
    uint64_t* ts = nullptr;
    t.readback->Map(0, nullptr, (void**) &ts);
    UINT64 freq = 0;
    g.q->GetTimestampFrequency(&freq);
    std::vector<double> ms;
    for (int f = 0; f < frames; ++f)
        ms.push_back((double) (ts[f * 2 + 1] - ts[f * 2]) * 1000.0 / (double) freq);
    t.readback->Unmap(0, nullptr);
    std::vector<double> sorted(ms.begin() + std::min(3, frames - 1), ms.end());
    std::sort(sorted.begin(), sorted.end());
    const double med = sorted[sorted.size() / 2];
    if (!csv.empty())
    {
        FILE* f = nullptr;
        _wfopen_s(&f, csv.c_str(), L"ab");
        fprintf(f, "%u,%u,%d,%.4f,%08X\n", w, h, set, med, crc);
        fclose(f);
    }
    Eng::release(feat);
    Eng::releaseDevice(g.dev.Get());
    const UINT64 bad = g.Errors(true);
    printf("RESULT run: %ux%u set %d frames %d median GPU ms (frames 4..) %.3f min %.3f; output crc32 %08X; D3D12 "
           "debug-layer errors %llu\n",
           w, h, set, frames, med, sorted.front(), crc, bad);
    return bad ? 1 : 0;
}

// Several plugin DLLs in one process, each with its own copy and kind: features of all of them alive at the same time,
// released in a rotating order behind a fence, each DLL asked to release the device after its last feature.
struct Plug
{
    HMODULE m = nullptr;
    Eng::Create create = nullptr;
    Eng::Evaluate eval = nullptr;
    void(__cdecl* release)(void*) = nullptr;
    const char*(__cdecl* error)() = nullptr;
    int(__cdecl* configure)(const wchar_t*, int) = nullptr;
    int(__cdecl* setKind)(int) = nullptr;
    void(__cdecl* releaseDevice)(ID3D12Device*) = nullptr;
    std::wstring dll, pack;
    int kind = 0, set = 0;
};

static int ModeMulti(Gpu& g, const std::wstring& specs, UINT w, UINT h, int rounds, int frames)
{
    std::vector<Plug> plugs;
    size_t at = 0;
    while (at < specs.size())
    {
        size_t end = specs.find(L';', at);
        if (end == std::wstring::npos)
            end = specs.size();
        std::wstring item = specs.substr(at, end - at);
        at = end + 1;
        Plug p;
        std::vector<std::wstring> part;
        size_t s = 0;
        while (true)
        {
            size_t bar = item.find(L'|', s);
            part.push_back(item.substr(s, bar == std::wstring::npos ? bar : bar - s));
            if (bar == std::wstring::npos)
                break;
            s = bar + 1;
        }
        if (part.size() != 4)
        {
            printf("spec must be dll|pack|kind|set\n");
            return 1;
        }
        p.dll = part[0];
        p.pack = part[1];
        p.kind = _wtoi(part[2].c_str());
        p.set = _wtoi(part[3].c_str());
        p.m = LoadLibraryExW(p.dll.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!p.m)
        {
            printf("cannot load %ls\n", p.dll.c_str());
            return 1;
        }
        auto P = [&](const char* n) { return GetProcAddress(p.m, n); };
        p.create = (Eng::Create) P("dlssnr_call_create");
        p.eval = (Eng::Evaluate) P("dlssnr_call_evaluate_v2");
        p.release = (decltype(p.release)) P("dlssnr_call_release");
        p.error = (decltype(p.error)) P("dlssnr_call_error");
        p.configure = (decltype(p.configure)) P("nr_engine_configure");
        p.setKind = (decltype(p.setKind)) P("nr_engine_set_kind");
        p.releaseDevice = (decltype(p.releaseDevice)) P("nr_engine_release_device");
        if (p.setKind)
        {
            if (!p.setKind(p.kind))
            {
                printf("%ls refused kind %d: %s\n", p.dll.c_str(), p.kind, p.error ? p.error() : "");
                return 1;
            }
        }
        else if (p.kind != 0)
        {
            printf("%ls has no nr_engine_set_kind\n", p.dll.c_str());
            return 1;
        }
        plugs.push_back(p);
    }
    std::vector<float> pic;
    Picture(w, h, pic);
    auto colour =
        Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, colour.Get(), Pack(pic, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto motion = Tex(g, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    Upload(g, motion.Get(), std::vector<uint8_t>((size_t) w * h * 4, 0), D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto output = Tex(g, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const UINT64 base = g.Memory();
    int fails = 0;
    double worst = 0;
    UINT64 warm = 0;
    for (int r = 1; r <= rounds; ++r)
    {
        std::vector<void*> feats(plugs.size(), nullptr);
        // every plugin makes its feature: all alive together
        for (size_t i = 0; i < plugs.size(); ++i)
        {
            if (!plugs[i].configure(plugs[i].pack.c_str(), plugs[i].set) ||
                !(feats[i] = plugs[i].create(nullptr, nullptr, g.dev.Get(), nullptr, nullptr, w, h, 1, 1.f, 0, 1.f, 0.f,
                                             -1.f, 1, 1)))
            {
                printf("round %d: plugin %zu create failed: %s\n", r, i, plugs[i].error());
                return 1;
            }
        }
        std::deque<Frame> flight;
        for (int f = 1; f <= frames; ++f)
            for (size_t i = 0; i < plugs.size(); ++i)
            {
                while (flight.size() >= 3)
                {
                    g.WaitFor(flight.front().fence);
                    flight.pop_front();
                }
                Frame fr;
                CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&fr.a)));
                CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, fr.a.Get(), nullptr,
                                               IID_PPV_ARGS(&fr.l)));
                if (!plugs[i].eval(fr.l.Get(), feats[i], nullptr, colour.Get(), nullptr, motion.Get(), output.Get(), w,
                                   h, w, h, w, h, 0, 0, 0, 0, 0, f == 1 ? 1 : 0, 1.f, 0, 1.f, 0.f, -1.f, 1, 1.f, 1.f))
                {
                    printf("round %d plugin %zu frame %d failed: %s\n", r, i, f, plugs[i].error());
                    ++fails;
                }
                fr.l->Close();
                ID3D12CommandList* c[] = { fr.l.Get() };
                g.q->ExecuteCommandLists(1, c);
                fr.fence = g.Signal();
                flight.push_back(std::move(fr));
            }
        g.WaitFor(g.Signal());
        flight.clear();
        // released in a rotating order, each plugin's device objects after its own feature (here, the only one)
        for (size_t k = 0; k < plugs.size(); ++k)
        {
            const size_t i = (k + (size_t) r) % plugs.size();
            plugs[i].release(feats[i]);
            plugs[i].releaseDevice(g.dev.Get());
        }
        const UINT64 mem = g.Memory();
        if (r == 1)
            warm = mem;
        worst = std::max(worst, ((double) mem - (double) warm) / 1048576.0);
        printf("round %2d: memory %+.1f MB vs before | errors so far %llu\n", r,
               ((double) mem - (double) base) / 1048576.0, g.Errors(false));
    }
    const UINT64 bad = g.Errors(true);
    printf("RESULT multi: %zu plugins, rounds %d; growth after round 1 at most %.1f MB (limit 16); D3D12 debug-layer "
           "errors "
           "%llu; failures %d => %s\n",
           plugs.size(), rounds, worst, bad, fails, (!fails && !bad && worst <= 16.0) ? "PASS" : "FAIL");
    return (!fails && !bad && worst <= 16.0) ? 0 : 1;
}

// ---- sets: a packaged set folder through the same rules the loader uses (DlssNr_EngineRules.h): the manifest, the
// folder state, the files the weights name needs (size and CRC32), the plugin (kind and host release), the pack folder.
// The line it prints is the page's status line. One set: one picture through it (like run). Several: all their plugin
// copies alive together for --rounds rounds (like multi).
struct PreparedSet
{
    std::wstring dll, pack;
    int kind = 0, number = 0;
};

static bool PrepareSet(const std::filesystem::path& os, const std::string& name, const std::string& weights,
                       const std::string& gpuName, PreparedSet& out)
{
    using namespace DlssNr::EngineRules;
    const auto dir = os / L"nr_kernels" / std::filesystem::path(name);
    std::ifstream in(dir / L"set.txt", std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const Manifest m = ParseManifest(text);
    EngineInput st;
    st.name = m.name;
    st.kind = m.kind;
    st.dllName = m.dll.empty() ? st.dllName : m.dll;
    st.gpuName = gpuName;
    auto say = [&](const char* how)
    {
        const EngineStatus s = StatusFor(st);
        printf("sets: %-18s weights %-8s %s: %s\n", name.c_str(), weights.c_str(), how, s.text.c_str());
    };
    if (!m.valid)
    {
        st.manifestOk = false;
        st.manifestNewer = m.needsNewer;
        say("refused");
        return false;
    }
    st.gpuRefusal = GpuRefusal(gpuName, m.kind, 0x10DE);
    st.filesFrom = m.filesFrom;
    st.hostVersion = m.hostVersion;
    out.number = WeightsNumber(m, weights);
    out.kind = (int) m.kind;
    const auto probe = ProbeFilesFrom(os, m, out.number);
    st.filesRefusal = FilesFromLine(m, probe.state);
    const SetPaths paths = PathsFor(m, dir, os);
    out.dll = paths.dll.wstring();
    out.pack = paths.pack.wstring();
    if (!st.gpuRefusal.empty() || !st.filesRefusal.empty())
    {
        say("refused");
        return false;
    }
    const auto files = NeededFiles(m, out.number);
    std::atomic<bool> cancel { false };
    const auto t0 = GetTickCount64();
    unsigned long long bytes = 0;
    for (const File& f : files)
    {
        bytes += f.size;
        if (!CheckFile(paths.filesRoot / std::filesystem::path(f.path).make_preferred(), f, cancel))
        {
            st.damagedFile =
                f.path.substr(f.path.find_last_of('/') == std::string::npos ? 0 : f.path.find_last_of('/') + 1);
            say("refused");
            return false;
        }
    }
    printf("sets: %-18s %zu files, %.0f MB checked in %.1f s\n", name.c_str(), files.size(), bytes / 1048576.0,
           (GetTickCount64() - t0) / 1000.0);
    HMODULE dll = LoadLibraryExW(out.dll.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!dll)
    {
        st.dllFailed = true;
        say("refused");
        return false;
    }
    auto P = [&](const char* n) { return (void*) GetProcAddress(dll, n); };
    auto error = (const char* (*) ()) P("dlssnr_call_error");
    st.dllReason = CheckPluginKind(m.kind, (int (*)(int)) P("nr_engine_set_kind"), error, m.dll);
    if (st.dllReason.empty())
        st.dllReason = CheckHostVersion(m.hostVersion, (const char* (*) ()) P("nr_engine_host_version"), m.dll);
    st.dllFailed = !st.dllReason.empty();
    st.featureBuilt = st.engineRunning = true;
    say(st.dllFailed ? "refused" : "ready");
    return !st.dllFailed;
}

static int ModeSets(Gpu& g, const std::wstring& osFolder, const std::wstring& sets, UINT w, UINT h, int rounds,
                    int frames, const std::wstring& dds, const std::wstring& outFile, const std::wstring& csv)
{
    DXGI_ADAPTER_DESC1 d;
    ComPtr<IDXGIAdapter1> a;
    g.adapter.As(&a);
    a->GetDesc1(&d);
    std::string gpu;
    for (const wchar_t* c = d.Description; *c; ++c)
        gpu.push_back((char) *c);
    std::vector<PreparedSet> prepared;
    std::wstring spec;
    size_t at = 0;
    while (at < sets.size())
    {
        size_t end = sets.find(L';', at);
        if (end == std::wstring::npos)
            end = sets.size();
        std::wstring item = sets.substr(at, end - at);
        at = end + 1;
        const size_t eq = item.find(L'=');
        std::string name, weights;
        for (wchar_t c : item.substr(0, eq))
            name.push_back((char) c);
        if (eq != std::wstring::npos)
            for (wchar_t c : item.substr(eq + 1))
                weights.push_back((char) c);
        PreparedSet p;
        if (!PrepareSet(osFolder, name, weights, gpu, p))
            return 3;
        spec += (spec.empty() ? L"" : L";") + p.dll + L"|" + p.pack + L"|" + std::to_wstring(p.kind) + L"|" +
                std::to_wstring(p.number);
        prepared.push_back(p);
    }
    if (prepared.size() > 1)
        return ModeMulti(g, spec, w, h, rounds, frames);
    if (prepared.empty())
        return 1;
    if (!Eng::Load(prepared[0].dll.c_str()))
        return 3;
    Eng::setLog(LogLine);
    if (!Eng::setKind || !Eng::setKind(prepared[0].kind))
    {
        fprintf(stderr, "the plugin refused its kind: %s\n", Eng::error());
        return 3;
    }
    return ModeRun(g, prepared[0].pack.c_str(), prepared[0].number, w, h, frames, dds, outFile, csv);
}

int wmain(int argc, wchar_t** argv)
{
    std::wstring engine, pack, mode = L"life";
    int set = 0, rounds = 10, frames = 16, reuse = 2, kind = 0;
    std::wstring dds, outFile, csv, plugins, osFolder, sets;
    UINT w = 2560, h = 1440;
    bool debug = true;
    for (int i = 1; i < argc; ++i)
    {
        std::wstring a = argv[i];
        auto nx = [&]() -> std::wstring { return i + 1 < argc ? argv[++i] : L""; };
        if (a == L"--engine")
            engine = nx();
        else if (a == L"--pack")
            pack = nx();
        else if (a == L"--mode")
            mode = nx();
        else if (a == L"--set")
            set = _wtoi(nx().c_str());
        else if (a == L"--rounds")
            rounds = _wtoi(nx().c_str());
        else if (a == L"--frames")
            frames = _wtoi(nx().c_str());
        else if (a == L"--reuse")
            reuse = _wtoi(nx().c_str());
        else if (a == L"--size")
            swscanf_s(nx().c_str(), L"%ux%u", &w, &h);
        else if (a == L"--kind")
            kind = _wtoi(nx().c_str());
        else if (a == L"--in")
            dds = nx();
        else if (a == L"--out")
            outFile = nx();
        else if (a == L"--csv")
            csv = nx();
        else if (a == L"--plugins")
            plugins = nx();
        else if (a == L"--os")
            osFolder = nx();
        else if (a == L"--sets")
            sets = nx();
        else if (a == L"--nodebug")
            debug = false;
        else if (a == L"--verbose")
            gVerbose = true;
    }
    if ((engine.empty() || pack.empty()) && mode != L"multi" && mode != L"sets")
    {
        fprintf(
            stderr,
            "usage: life --engine <dll> --pack <dir> [--mode life|formats|run|...] [--kind 0|1|2] [--set 0]\n"
            "            [--rounds 10] [--frames 16] [--reuse 2] [--size WxH] [--in pic.dds] [--out f.rgbf] "
            "[--nodebug]\n"
            "       life --mode multi --plugins \"dll|pack|kind|set;dll|pack|kind|set\" [--size WxH] [--rounds 10]\n");
        return 1;
    }
    Gpu g;
    g.Init(debug);
    {
        DXGI_ADAPTER_DESC1 d;
        ComPtr<IDXGIAdapter1> a;
        g.adapter.As(&a);
        a->GetDesc1(&d);
        wprintf(L"adapter: %s, debug layer %s\n", d.Description, debug ? L"on" : L"off");
    }
    if (mode == L"sets")
    {
        const int rcSets = ModeSets(g, osFolder, sets, w, h, rounds, frames, dds, outFile, csv);
        fflush(stdout);
        ExitProcess(rcSets);
    }
    if (mode == L"multi")
    {
        const int rcMulti = ModeMulti(g, plugins, w, h, rounds, frames);
        fflush(stdout);
        ExitProcess(rcMulti);
    }
    if (!Eng::Load(engine.c_str()))
        return 3;
    Eng::setLog(LogLine);
    if (Eng::setKind)
    {
        // a plugin of another kind than NVFP4 is told which one it is, before anything else; a refusal ends the run
        if (!Eng::setKind(kind))
        {
            fprintf(stderr, "the plugin refused kind %d: %s\n", kind, Eng::error());
            return 3;
        }
    }
    else if (kind != 0)
    {
        fprintf(stderr, "this plugin has no nr_engine_set_kind\n");
        return 3;
    }
    int rc = mode == L"ctx"       ? ModeCtx(g)
             : mode == L"run"     ? ModeRun(g, pack.c_str(), set, w, h, frames, dds, outFile, csv)
             : mode == L"formats" ? ModeFormats(g, pack.c_str(), set, w, h, frames)
             : mode == L"router"  ? ModeRouter(g, pack.c_str(), set, w, h, rounds, frames)
             : mode == L"sizes"   ? ModeSizes(g, pack.c_str(), set, rounds, frames)
             : mode == L"mapped"  ? ModeMapped(g, pack.c_str(), set, w, h, frames)
             : mode == L"crop"    ? ModeCrop(g, pack.c_str(), set, w, h, frames)
             : mode == L"fail"    ? ModeFail(g, pack.c_str(), set, w, h)
             : mode == L"weights" ? ModeWeights(g, pack.c_str(), set, rounds, kind, w, h, frames)
                                  : ModeLife(g, pack.c_str(), set, w, h, rounds, frames, reuse);
    fflush(stdout);
    ExitProcess(rc);
}
