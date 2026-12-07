// GPU test for the model tap's glue (dlssnr/ModelTap.cpp, compiled as it is, with MODEL_TAP_TESTING for a few seams) on a real NVIDIA GPU
// through NvAPI's D3D12 CUDA interop. Not in CI (needs an NVIDIA GPU, nvapi64.dll and the D3D12 debug layer).
//
// What plays what. This program plays the part of DlssNrNative.cpp: it calls the same entry points in the same order (WrapCaptureUav,
// OnCreateFunction, OnBeginEvaluate, OnLaunch, OnDestroyModule) around the real NvAPI calls. The model's kernels are stand-ins of ours with
// the model's kernel names and parameter sizes (empty ones, and a slow writer); the tensor the writer would make is put there from the CPU
// (random fp8 values in the model's layout). The "model files" are fake nvngx_dlssnr.dll files built from this same source (-DFAKE_MODEL):
// they make the kernels from inside their own code, so the tap's call stack walk finds a frame of a model file, and they carry made-up weight
// records (the test hands the tap those records instead of the real ones). No NVIDIA model or kernel is involved.
//
// The tap runs the real glue: kernel recognition, buffer range capture through the patched CreateUnorderedAccessView, the evaluation tracker,
// our readout kernel and barrier launched through the real NvAPI on the real command list. Every case runs in its own process (the tap is a
// process-wide singleton), with the D3D12 debug layer on; the scores are compared with the CPU reference (ModelTapCore.h).
//
// Build (from the repository root, x64 Native Tools prompt):
//   cl /nologo /LD /O1 /GS- /DFAKE_MODEL /DFAKE_VARIANT=1 tests/model_tap_glue_gpu.cpp /Fo:build/fa.obj /Fe:build/modA/nvngx_dlssnr.dll /link /NOENTRY
//   cl /nologo /LD /O1 /GS- /DFAKE_MODEL /DFAKE_VARIANT=2 tests/model_tap_glue_gpu.cpp /Fo:build/fb.obj /Fe:build/modB/nvngx_dlssnr.dll /link /NOENTRY
//   cl /nologo /LD /O1 /GS- /DFAKE_MODEL /DFAKE_VARIANT=3 tests/model_tap_glue_gpu.cpp /Fo:build/fc.obj /Fe:build/modC/nvngx_dlssnr.dll /link /NOENTRY
//   cl /nologo /std:c++20 /EHsc /W3 /utf-8 /DMODEL_TAP_TESTING /Itests/model_tap_stub /IOptiScaler tests/model_tap_glue_gpu.cpp
//      OptiScaler/dlssnr/ModelTap.cpp /Fo:build/ /Fe:build/model_tap_glue_gpu.exe /link d3d12.lib dxguid.lib OptiScaler/library/detours/detours.lib
// (build/ holds the fake model folders modA, modB, modC next to the exe.)
// Run:   build/model_tap_glue_gpu.exe [case=<name>] [verbose=1]       (no case: every case, each in its own process)
//        exit code 0 = pass, 1 = fail, 3 = no NVIDIA GPU / NvAPI (not run)
#ifdef FAKE_MODEL
// ---------------------------------------------------------------------------------------------------------------------------------------
// A fake model file. Variants 1 and 2 carry the same made-up weight records (different bytes elsewhere), variant 3 carries other ones.
#include <cstddef>
namespace
{
constexpr size_t kBlock = 8192, kBlocks = 3;
struct Records
{
    unsigned char b[kBlock * kBlocks + 1024];
    constexpr Records() : b()
    {
        unsigned x = FAKE_VARIANT == 3 ? 777u : 1234u;
        for (size_t i = 0; i < kBlock * kBlocks; i++)
        {
            x = x * 1664525u + 1013904223u;
            b[i] = (unsigned char) (x >> 24);
        }
        for (size_t i = 0; i < 1024; i++)
            b[kBlock * kBlocks + i] = (unsigned char) (i * FAKE_VARIANT); // filler, so the last record is not at the very end
    }
};
} // namespace
extern "C" __declspec(dllexport) const Records NrFakeRecords = Records();
extern "C" __declspec(dllexport) const int NrFakeVariant = FAKE_VARIANT;
typedef int (*CreateCb)(void*, void*, const char*, void**);
#pragma optimize("", off)
// Makes a kernel from inside this file (not a tail call, so this frame is on the stack during the call)
extern "C" __declspec(dllexport) int FakeCreateFunction(CreateCb cb, void* dev, void* mod, const char* name, void** out)
{
    volatile int r = cb(dev, mod, name, out);
    return r + 0 * FAKE_VARIANT;
}
#pragma optimize("", on)

#else
// ---------------------------------------------------------------------------------------------------------------------------------------
#include "model_tap_stub/pch.h" // the same stand-in ModelTap.cpp gets: the log list and the option switch
#include <d3d12.h>
#include <detours/detours.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../OptiScaler/dlssnr/ModelTap.h"
#include "../OptiScaler/dlssnr/ModelTapCore.h"
#include "../OptiScaler/dlssnr/ModelTapData.h"
#include "../OptiScaler/dlssnr/ModelTapDataB.h"
#include "../OptiScaler/dlssnr/ModelTapRecKey.h"

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxguid.lib")

using namespace ModelTap;

struct NvDim3
{
    unsigned x, y, z;
};
struct NvLaunch
{
    void* fn;
    NvDim3 grid, block;
    unsigned smem;
    const void* params;
    unsigned paramSize;
};
struct NvUavInfo
{
    unsigned version, surfaceHandle;
    unsigned long long va, size, flags;
};

static const char BS = (char) 0x5c; // a backslash, for paths

// ---- checks ----
static int g_fails = 0;
static void Check(bool ok, const std::string& what)
{
    std::printf("  %s: %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok)
        ++g_fails;
}
static int LogCount(const char* text)
{
    std::lock_guard<std::mutex> g(TapTestStub::g_logMutex);
    int n = 0;
    for (auto& l : TapTestStub::g_log)
        if (l.find(text) != std::string::npos)
            ++n;
    return n;
}
static bool LogHas(const char* text) { return LogCount(text) > 0; }
static std::string LogLine(const char* text)
{
    std::lock_guard<std::mutex> g(TapTestStub::g_logMutex);
    for (auto& l : TapTestStub::g_log)
        if (l.find(text) != std::string::npos)
            return l;
    return "";
}
// "skipped:" lines are logged once per reason
static bool OnceEach()
{
    std::lock_guard<std::mutex> g(TapTestStub::g_logMutex);
    std::set<std::string> seen;
    for (auto& l : TapTestStub::g_log)
        if (l.find("skipped:") != std::string::npos && !seen.insert(l).second)
            return false;
    return true;
}

// ---- NvAPI and the D3D12 device ----
typedef void* (*QI)(unsigned);
typedef int (*FnCreateModule)(void*, const void*, unsigned, void**);
typedef int (*FnCreateFunction)(void*, void*, const char*, void**);
typedef int (*FnLaunch)(void*, const NvLaunch*, unsigned);
typedef int (*FnCapture)(void*, NvUavInfo*);
typedef int (*FnDestroyModule)(void*, void*);

static ID3D12Device* dev;
static ID3D12CommandQueue* q;
static ID3D12CommandAllocator* al;
static ID3D12GraphicsCommandList* cl;
static ID3D12Fence* fence;
static UINT64 fv;
static HANDLE ev;
static ID3D12InfoQueue* iq;
static FnCreateModule cmod;
static FnCreateFunction cfn;
static FnLaunch chain;
static FnCapture cap;     // what the model's wrapper holds after QueryInterface: the tap's hook
static FnCapture capOrig; // NvAPI's own
static FnDestroyModule dmod;
static NvApi g_nv;
static int RefuseModule(void*, const void*, unsigned, void**) { return -1; }
static std::string g_exeDir;

static D3D12_RESOURCE_DESC BufDesc(UINT64 n, D3D12_RESOURCE_FLAGS f)
{
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = n;
    d.Height = d.DepthOrArraySize = d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = f;
    return d;
}
static ID3D12Resource* MakeBuffer(UINT64 n, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS f, D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = heap;
    auto d = BufDesc(n, f);
    ID3D12Resource* r = nullptr;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r));
    return r;
}
static HRESULT Flush()
{
    cl->Close();
    ID3D12CommandList* l[] = { cl };
    q->ExecuteCommandLists(1, l);
    q->Signal(fence, ++fv);
    if (fence->GetCompletedValue() < fv)
    {
        fence->SetEventOnCompletion(fv, ev);
        WaitForSingleObject(ev, 30000);
    }
    al->Reset();
    cl->Reset(al, nullptr);
    return dev->GetDeviceRemovedReason();
}
static int DebugErrors()
{
    if (!iq)
        return 0;
    int n = 0;
    const UINT64 total = iq->GetNumStoredMessages();
    for (UINT64 i = 0; i < total; i++)
    {
        SIZE_T len = 0;
        iq->GetMessage(i, nullptr, &len);
        std::vector<char> buf(len);
        auto* m = (D3D12_MESSAGE*) buf.data();
        iq->GetMessage(i, m, &len);
        if (m->Severity == D3D12_MESSAGE_SEVERITY_ERROR || m->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION)
        {
            std::printf("    debug layer: %s\n", m->pDescription);
            ++n;
        }
    }
    iq->ClearStoredMessages();
    return n;
}

// ---- the model's buffer ("arena"): created and captured the way the model does it ----
struct Arena
{
    ID3D12Resource* res = nullptr;
    unsigned long long va = 0, size = 0;
    NvUavInfo info = {};
};
static ID3D12DescriptorHeap* g_cpuHeap;
static unsigned g_heapNext = 0;
static D3D12_CPU_DESCRIPTOR_HANDLE NextDescriptor()
{
    D3D12_CPU_DESCRIPTOR_HANDLE h = g_cpuHeap->GetCPUDescriptorHandleForHeapStart();
    h.ptr += (SIZE_T) (g_heapNext++ % 64) * dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    return h;
}
static Arena MakeArena(UINT64 size = 40ull << 20, bool capture = true)
{
    Arena a;
    a.size = size;
    a.res = MakeBuffer(size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    a.va = a.res->GetGPUVirtualAddress();
    a.info.version = (unsigned) sizeof a.info | (2u << 16);
    if (capture)
        cap(dev, &a.info); // the model asks for the range ...
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = DXGI_FORMAT_R32_TYPELESS;
    u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.NumElements = (UINT) (size / 4);
    u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    dev->CreateUnorderedAccessView(a.res, nullptr, &u, NextDescriptor()); // ... and makes its view, which fills the struct
    return a;
}

// ---- stand-in kernels ----
// Empty kernel with a parameter block of n bytes
static std::string EmptyPtx(const std::string& name, unsigned n)
{
    return std::string(R"PTX(.version 7.0
.target sm_75
.address_size 64
.visible .entry )PTX") + name + "(.param .align 8 .b8 p[" + std::to_string(n) + R"PTX(])
{
    ret;
}
)PTX";
}
// The writer stand-in: fills the tensor with 0x38 (fp8 1.0), the upper half only after `spin` clock ticks (parameters as the real writer's:
// pointer at 8, rows at 0x20, cols at 0x24; spin at 0x30). One thread per 16 bytes, 1024 per block.
static std::string SlowWriterPtx(const std::string& name)
{
    return std::string(R"PTX(.version 7.0
.target sm_75
.address_size 64
.visible .entry )PTX") + name + R"PTX((.param .align 8 .b8 p[88])
{
    .reg .pred %p, %q;
    .reg .b32 %t, %bx, %bd, %tx, %n, %half, %rows, %cols;
    .reg .b64 %dst, %a, %spin, %c0, %c1, %w, %t64;
    ld.param.u64 %dst, [p+8];
    ld.param.u32 %rows, [p+32];
    ld.param.u32 %cols, [p+36];
    ld.param.u64 %spin, [p+48];
    mul.lo.u32 %n, %rows, %cols;
    shl.b32 %n, %n, 4;
    mov.u32 %bx, %ctaid.x;
    mov.u32 %t, %ctaid.y;
    mov.u32 %bd, %nctaid.x;
    mad.lo.u32 %bx, %t, %bd, %bx;
    mov.u32 %bd, %ntid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %t, %bx, %bd, %tx;
    setp.ge.u32 %p, %t, %n;
    @%p bra done;
    shr.u32 %half, %n, 1;
    setp.lt.u32 %q, %t, %half;
    @%q bra write;
    mov.u64 %c0, %clock64;
wait:
    mov.u64 %c1, %clock64;
    sub.u64 %w, %c1, %c0;
    setp.lt.u64 %p, %w, %spin;
    @%p bra wait;
write:
    cvt.u64.u32 %t64, %t;
    shl.b64 %t64, %t64, 4;
    add.u64 %a, %dst, %t64;
    mov.u64 %w, 0x3838383838383838;
    st.global.u64 [%a], %w;
    st.global.u64 [%a+8], %w;
done:
    ret;
}
)PTX";
}

// ---- model files ----
typedef int (*CreateCb)(void*, void*, const char*, void**);
typedef int (*FakeCreateFn)(CreateCb, void*, void*, const char*, void**);
struct ModelDll
{
    HMODULE h = nullptr;
    FakeCreateFn fc = nullptr;
    std::string path;
    std::vector<RecEntry> records;
};
static ModelDll LoadModel(char variant)
{
    ModelDll m;
    m.path = g_exeDir + BS + "mod" + variant + BS + "nvngx_dlssnr.dll";
    m.h = LoadLibraryA(m.path.c_str());
    if (!m.h)
        return m;
    m.fc = (FakeCreateFn) GetProcAddress(m.h, "FakeCreateFunction");
    auto* rec = (const unsigned char*) GetProcAddress(m.h, "NrFakeRecords");
    if (rec)
        for (int i = 0; i < 3; i++)
            m.records.push_back(RecMake(rec + i * 8192, 8192));
    return m;
}

static int CreateCbImpl(void* d, void* mod, const char* name, void** out)
{
    const int rc = cfn(d, mod, name, out); // NvAPI_D3D12_CreateCuFunction
    if (rc == 0)
        ModelTap::OnCreateFunction(g_nv, d, mod, name, *out); // DlssNrNative::CreateFunction's call
    return rc;
}
// a "model instance": the kernels one model file made (or kernels made from outside any model file when dll == nullptr)
struct Inst
{
    ModelDll* dll = nullptr;
    std::map<std::string, void*> fns;
    std::map<std::string, void*> mods;
};
static void* Fn(Inst& in, const std::string& name, unsigned psize, bool slow = false)
{
    const std::string key = name + "/" + std::to_string(psize) + (slow ? "/slow" : "");
    auto it = in.fns.find(key);
    if (it != in.fns.end())
        return it->second;
    const std::string ptx = slow ? SlowWriterPtx(name) : EmptyPtx(name, psize ? psize : 8);
    void* mod = nullptr;
    if (cmod(dev, ptx.data(), (unsigned) ptx.size(), &mod) != 0)
    {
        std::printf("    stand-in module refused: %s\n", name.c_str());
        return nullptr;
    }
    void* h = nullptr;
    const int rc = (in.dll && in.dll->fc) ? in.dll->fc(&CreateCbImpl, dev, mod, name.c_str(), &h) : CreateCbImpl(dev, mod, name.c_str(), &h);
    if (rc != 0)
        return nullptr;
    in.fns[key] = h;
    in.mods[key] = mod;
    return h;
}

// ---- one made-up evaluation, as the model launches it ----
struct Shape
{
    unsigned rows = 72, cols = 128;
    int chained = 6, extra = 4;
    bool fp8 = true, goodFollower = true, post = true, unknownNames = false, slowWriter = false;
    unsigned writerParams = 88, followerParams = 16;
    unsigned long long tensorOffset = 1ull << 20; // from the arena's start
    unsigned long long spin = 400ull * 1000 * 1000;
    long long ptrDelta = 0;       // added to the pointer the writer's parameters carry (misaligned / outside cases)
    bool pair = false;            // the writer and its follower in ONE NvAPI call
    bool noCreateViaDll = false;  // (unused here; kernels are made per instance)
    unsigned ntok() const { return rows * cols; }
};
struct Step
{
    std::string name;
    std::vector<unsigned char> params;
    NvDim3 grid = { 1, 1, 1 }, block = { 1, 1, 1 };
    bool writer = false;
};
static std::vector<Step> Evaluation(const Shape& s, unsigned long long tensorVa)
{
    const std::string sfx = s.fp8 ? "_fp8" : "";
    std::vector<Step> v;
    if (s.unknownNames)
    {
        v.push_back({ "cc_cb_clear", std::vector<unsigned char>(16) });
        v.push_back({ "something_else", std::vector<unsigned char>(16) });
        v.push_back({ "cc_post_block_1h_32", std::vector<unsigned char>(32) });
        return v;
    }
    v.push_back({ "cc_cb_clear", std::vector<unsigned char>(16), { 4, 1, 1 }, { 256, 1, 1 } });
    v.push_back({ "cc_tinlayout_fused_pre_block_swin_1h_32_1_ds" + sfx, std::vector<unsigned char>(32), { 8, 8, 1 }, { 32, 1, 1 } });
    for (int i = 0; i < s.extra; i++) // (eight distinct kernels at most: a long evaluation does not need a long list of modules)
        v.push_back({ "cc_fused_swin_2h_64_" + std::to_string(i % 8) + "_main" + sfx, std::vector<unsigned char>(40), { 8, 8, 1 }, { 128, 1, 1 } });
    v.push_back({ "cc_fused_swin_8h_256_0_upsample" + sfx, std::vector<unsigned char>(40), { 8, 8, 1 }, { 128, 1, 1 } });
    for (int i = 0; i < s.chained; i++)
        v.push_back({ "cc_fused_swin_8h_256_" + std::to_string(i + 1) + "_chained" + sfx, std::vector<unsigned char>(40), { 8, 8, 1 }, { 128, 1, 1 } });
    Step w = { "cc_fused_swin_8h_256_8_outview_wait" + sfx, std::vector<unsigned char>(s.writerParams, 0) };
    const unsigned long long ptr = tensorVa + (unsigned long long) s.ptrDelta;
    const unsigned rows = s.rows, cols = s.cols;
    if (s.writerParams >= 0x28)
    {
        std::memcpy(&w.params[8], &ptr, 8);
        std::memcpy(&w.params[0x20], &rows, 4);
        std::memcpy(&w.params[0x24], &cols, 4);
    }
    if (s.writerParams >= 0x38)
        std::memcpy(&w.params[0x30], &s.spin, 8);
    w.grid = { (cols + 7) / 8, (rows + 7) / 8, 1 };
    w.block = { 1024, 1, 1 };
    w.writer = true;
    v.push_back(w);
    Step f = { "cc_fused_swin_4h_128_0_upsample" + sfx, std::vector<unsigned char>(s.followerParams, 0), { 8, 8, 1 }, { 128, 1, 1 } };
    const unsigned long long fp = s.goodFollower ? ptr : ptr + 4096;
    std::memcpy(&f.params[0], &fp, 8);
    v.push_back(f);
    if (s.post)
        v.push_back({ "cc_post_block_1h_32" + sfx, std::vector<unsigned char>(32), { 8, 8, 1 }, { 128, 1, 1 } });
    return v;
}
// the kernel set number the tap should come to for this shape
static unsigned long long ExpectedSet(const Shape& s)
{
    std::vector<unsigned long long> names;
    for (auto& st : Evaluation(s, 0))
    {
        const unsigned long long h = NameHash(st.name.c_str());
        if (std::find(names.begin(), names.end(), h) == names.end())
            names.push_back(h);
        if (st.name.find("4h_128_0_upsample") != std::string::npos)
            break;
    }
    return KernelSetHash(names.data(), (int) names.size(), false, s.writerParams, s.followerParams);
}

// one call of the wrapper around NvAPI's launch (what DlssNrNative's RealLaunch does)
static int LaunchWrapped(const NvLaunch* k, unsigned n)
{
    const int rc = chain(cl, k, n);
    if (rc == 0)
        ModelTap::OnLaunch(g_nv, (ID3D12GraphicsCommandList*) cl, k, n);
    return rc;
}
static int RunEvaluation(Inst& in, const Shape& s, unsigned long long tensorVa, const void* feature = nullptr, int pass = -1)
{
    if (feature)
        ModelTap::OnBeginEvaluate(feature, cl, pass);
    int bad = 0;
    auto steps = Evaluation(s, tensorVa);
    for (size_t i = 0; i < steps.size(); i++)
    {
        auto& st = steps[i];
        void* fn = Fn(in, st.name, (unsigned) st.params.size(), st.writer && s.slowWriter);
        if (!fn)
            return -1;
        NvLaunch k = { fn, st.grid, st.block, 0, st.params.data(), (unsigned) st.params.size() };
        if (s.pair && st.writer && i + 1 < steps.size())
        {
            auto& nx = steps[i + 1];
            void* fn2 = Fn(in, nx.name, (unsigned) nx.params.size());
            NvLaunch two[2] = { k, { fn2, nx.grid, nx.block, 0, nx.params.data(), (unsigned) nx.params.size() } };
            bad |= LaunchWrapped(two, 2);
            ++i;
            continue;
        }
        bad |= LaunchWrapped(&k, 1);
    }
    return bad;
}

// ---- tensors ----
static std::vector<unsigned char> RandomTensor(unsigned ntok, unsigned seed)
{
    std::vector<unsigned char> ten((size_t) ntok * 256);
    unsigned x = seed;
    for (auto& b : ten)
    {
        x = x * 1664525u + 1013904223u;
        b = (unsigned char) (x >> 24);
        if ((b & 0x78) == 0x78)
            b &= 0xBF; // not the fp8 NaN codes
    }
    return ten;
}
static ID3D12Resource* g_up;
static ID3D12Resource* g_rb;
static void PutTensor(Arena& a, unsigned long long offset, const std::vector<unsigned char>& ten, bool fill = false, unsigned char fillValue = 0)
{
    unsigned char* m = nullptr;
    g_up->Map(0, nullptr, (void**) &m);
    if (fill)
        std::memset(m, fillValue, ten.size());
    else
        std::memcpy(m, ten.data(), ten.size());
    g_up->Unmap(0, nullptr);
    D3D12_RESOURCE_BARRIER br = {};
    br.Transition.pResource = a.res;
    br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    br.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    br.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    static std::set<ID3D12Resource*> promoted;
    if (promoted.count(a.res))
        cl->ResourceBarrier(1, &br);
    cl->CopyBufferRegion(a.res, offset, g_up, 0, ten.size());
    if (!promoted.count(a.res))
        promoted.insert(a.res);
    br.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    br.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    cl->ResourceBarrier(1, &br);
    Flush();
}
static std::vector<float> Fetch(ID3D12Resource* res, unsigned ntok)
{
    cl->CopyBufferRegion(g_rb, 0, res, 0, (UINT64) ntok * 4);
    Flush();
    std::vector<float> out(ntok);
    void* m = nullptr;
    D3D12_RANGE rg = { 0, (SIZE_T) ntok * 4 };
    g_rb->Map(0, &rg, &m);
    std::memcpy(out.data(), m, (size_t) ntok * 4);
    D3D12_RANGE none = {};
    g_rb->Unmap(0, &none);
    return out;
}
// The readout the tap must use: Model A one set; Model B the earlier fit for the stock fp8 tensors and the joint fit for the plain fp16 ones
static const float* WBuffer(bool modelB = false, bool fp16 = false)
{
    static float w[2][2][256];
    static bool done = false;
    if (!done)
    {
        for (int net = 0; net < 2; net++)
            for (int e = 0; e < 2; e++)
                for (int k = 0; k < 256; k++)
                    w[net][e][k] = ReadoutFor(net, e + 1).weights[LogicalOf(k)];
        done = true;
    }
    return w[modelB ? 1 : 0][fp16 ? 1 : 0];
}
// max relative difference to the CPU reference; -1 if the tap has nothing for this pass
static double CompareScores(int pass, const std::vector<unsigned char>& ten, unsigned ntok, unsigned cols, unsigned rows, unsigned long long* evalOut = nullptr, bool modelB = false, bool fp16 = false)
{
    Output o;
    if (!GetOutput(o, pass))
        return -1;
    if (evalOut)
        *evalOut = o.evaluation;
    if (o.cols != cols || o.rows != rows)
        return 1e9;
    auto got = Fetch(o.scores, ntok);
    double mx = 0;
    for (unsigned t = 0; t < ntok; t++)
    {
        const Readout ro = ReadoutFor(modelB ? 1 : 0, fp16 ? 2 : 1);
        const double ref = fp16 ? ReferenceScore16(ten.data(), ntok, t, WBuffer(modelB, true), ro.bias, ro.gain)
                                : ReferenceScore(ten.data(), ntok, t, WBuffer(modelB, false), ro.bias, ro.gain);
        const double d = std::fabs(got[t] - ref) / (std::max)(1.0, std::fabs(ref));
        mx = (!(d == d)) ? 1e9 : (std::max)(mx, d);
    }
    return mx;
}

// fp16 values with moderate exponents (about 2^-7 .. 2^6), some subnormals, both signs; two bytes per value, 512 per token
static std::vector<unsigned char> RandomTensor16(unsigned ntok, unsigned seed)
{
    std::vector<unsigned char> ten((size_t) ntok * 512);
    unsigned x = seed;
    for (size_t i = 0; i + 1 < ten.size(); i += 2)
    {
        x = x * 1664525u + 1013904223u;
        unsigned h = ((x >> 16) & 0x8000u) | ((8u + ((x >> 8) % 14u)) << 10) | (x & 1023u);
        if (((x >> 20) & 15u) == 0)
            h = (h & 0x8000u) | (x & 1023u); // a subnormal or zero
        ten[i] = (unsigned char) h;
        ten[i + 1] = (unsigned char) (h >> 8);
    }
    return ten;
}

// ---- the environment of one case ----
static ModelDll g_modA, g_modB, g_modC;
static void Prepare(bool loadB = false, bool loadC = false)
{
    g_modA = LoadModel('A');
    if (loadB)
        g_modB = LoadModel('B');
    if (loadC)
        g_modC = LoadModel('C');
    // the tap names a model file by weight records: hand it the made-up ones of the fake files (variant C carries others)
    if (!g_modA.records.empty())
        ModelTap::Testing::SetRecords(g_modA.records.data(), (int) g_modA.records.size());
}
static void Allow(const Shape& s) { ModelTap::Testing::AllowKernelSet(ExpectedSet(s)); }

// Makes every kernel of the shape's evaluation, then waits for the model file check (it runs on a thread of its own, started when the first
// kernel is made), so the first evaluation already counts
static void Warm(Inst& in, const Shape& s)
{
    for (auto& st : Evaluation(s, 0))
        Fn(in, st.name, (unsigned) st.params.size(), st.writer && s.slowWriter);
    ModelTap::Testing::WaitWeights(5000);
}
// plays `n` evaluations of `s` in `in` (arena `a`, pass feature `feat`); the tensor must have been put already
static void Play(Inst& in, const Shape& s, const Arena& a, int n, const void* feat = nullptr)
{
    Warm(in, s);
    for (int i = 0; i < n; i++)
    {
        if (RunEvaluation(in, s, a.va + s.tensorOffset, feat) != 0)
            Check(false, "a launch call was refused by NvAPI");
        const HRESULT r = Flush();
        if (FAILED(r))
        {
            Check(false, "device removed");
            return;
        }
    }
}

// ---- cases ----
static bool Exact(unsigned rows, unsigned cols, const char* label)
{
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    s.rows = rows;
    s.cols = cols;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 12345);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 8);
    unsigned long long evals = 0;
    const double mx = CompareScores(0, ten, s.ntok(), s.cols, s.rows, &evals);
    Check(mx >= 0 && mx < 1e-4, std::string(label) + ": scores equal the CPU reference (max relative difference " + std::to_string(mx) + ")");
    Check(evals == 6, "reading starts at the third evaluation: 6 reads of 8 (" + std::to_string(evals) + ")");
    Check(ModelTap::Testing::LastKernelSet() == ExpectedSet(s), "the kernel set number the tap came to is the one computed from the names");
    Check(LogHas("model file") && LogHas("makes kernels (told by the call stack)"), "the model file was told by the call stack");
    Check(LogHas("evaluation shape learned") && LogHas("ready: our kernel"), "shape learned, kernel and buffers made");
    std::printf("    setup: %s\n", LogLine("ready: our kernel").c_str());
    Check(OnceEach() && !LogHas("switched off"), "nothing skipped twice, nothing switched off");
    Check(std::string(ModelTap::Status()) == "reading Model A (stock)", "status says reading Model A (stock): " + ModelTap::Status());
    {
        Output od;
        Check(GetOutput(od, 0, dev) && od.verified && od.net == 0 && od.elem == 1 && od.modelKey != 0, "the output says verified, Model A, fp8, and names the model");
        Check(GetOutput(od, 0, dev) && od.device == dev, "asked for our device: its read");
        Check(!GetOutput(od, 0, (ID3D12Device*) (uintptr_t) 0x10), "asked for another device: nothing");
    }
    return true;
}

static bool CaseExact128x72() { return Exact(72, 128, "128x72"); }
static bool CaseExact168x96() { return Exact(96, 168, "168x96"); }
static bool CaseExactRagged() { return Exact(8, 12, "12x8 tokens (96, not a multiple of 128)"); }

static bool CaseShapes()
{ // the full evaluation and the shorter one (bottleneck reused) alternate; both are learned, listed and read
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape a, b;
    b.extra = 0;
    Allow(a);
    Allow(b);
    Arena ar = MakeArena();
    auto ten = RandomTensor(a.ntok(), 99);
    PutTensor(ar, a.tensorOffset, ten);
    Warm(in, a);
    Warm(in, b);
    for (int i = 0; i < 12; i++)
    {
        RunEvaluation(in, i & 1 ? b : a, ar.va + a.tensorOffset);
        Flush();
    }
    unsigned long long e = 0;
    const double mx = CompareScores(0, ten, a.ntok(), a.cols, a.rows, &e);
    Check(mx >= 0 && mx < 1e-4 && e == 8, "both shapes read: 8 reads of 12, scores exact (" + std::to_string(e) + ", " + std::to_string(mx) + ")");
    Check(LogCount("evaluation shape learned") == 2, "two shapes, two learned lines");
    return true;
}

static bool CaseBarrier()
{ // the writer fills the second half of the tensor late; with the tap's barrier every score is complete
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    s.slowWriter = true;
    s.writerParams = 88;
    s.spin = 300ull * 1000 * 1000;
    Allow(s);
    Arena a = MakeArena();
    std::vector<unsigned char> zeros((size_t) s.ntok() * 256);
    PutTensor(a, s.tensorOffset, zeros, true, 0);
    Play(in, s, a, 5);
    Output o;
    const bool have = GetOutput(o, 0);
    Check(have, "scores exist");
    double want = ModelTapData::kBias;
    for (int k = 0; k < 256; k++)
        want += (double) WBuffer()[k] * 1.0;
    size_t torn = 0;
    if (have)
    {
        auto got = Fetch(o.scores, s.ntok());
        for (float f : got)
            torn += std::fabs(f - want) < 1e-3 ? 0 : 1;
    }
    Check(have && torn == 0, "every score complete behind the slow writer (torn " + std::to_string(torn) + " of " + std::to_string(s.ntok()) + ")");
    return true;
}

// ---- the view hook ----
static int g_preHookCalls = 0;
static void (STDMETHODCALLTYPE* g_preOrig)(ID3D12Device*, ID3D12Resource*, ID3D12Resource*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
static void STDMETHODCALLTYPE PreHook(ID3D12Device* d, ID3D12Resource* r, ID3D12Resource* c, const D3D12_UNORDERED_ACCESS_VIEW_DESC* v, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    ++g_preHookCalls;
    g_preOrig(d, r, c, v, h);
}
static bool ViewHook(bool prehook)
{
    if (prehook)
    { // another module has patched the slot before the tap does (as ResTrack does)
        void** vt = *(void***) dev;
        g_preOrig = (decltype(g_preOrig)) vt[19];
        DetourTransactionBegin();
        DetourUpdateThread(GetCurrentThread());
        DetourAttach(&(PVOID&) g_preOrig, (PVOID) &PreHook);
        Check(DetourTransactionCommit() == NO_ERROR, "a pre-existing detour on CreateUnorderedAccessView is in place");
    }
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 5);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 5);
    Output o;
    Check(GetOutput(o, 0), "the tap read with the chained hooks (it learned the buffer range through them)");
    if (prehook)
        Check(g_preHookCalls >= 1, "the earlier detour still sees every call (" + std::to_string(g_preHookCalls) + ")");
    // a view made after the hook is in place lands in its descriptor and works: clear a buffer through it
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 2;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ID3D12DescriptorHeap* sv = nullptr;
    dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&sv));
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    ID3D12DescriptorHeap* cpuH = nullptr;
    dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&cpuH));
    const UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    ID3D12Resource* buf = MakeBuffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    ID3D12Resource* counter = MakeBuffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = DXGI_FORMAT_R32_UINT;
    u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.NumElements = 1024;
    // with a pending capture on this thread, so the hook takes its slow path as well
    NvUavInfo info = {};
    info.version = (unsigned) sizeof info | (2u << 16);
    cap(dev, &info);
    auto c0 = sv->GetCPUDescriptorHandleForHeapStart();
    auto g0 = sv->GetGPUDescriptorHandleForHeapStart();
    auto c1 = cpuH->GetCPUDescriptorHandleForHeapStart();
    // slot 1 of the shader-visible heap gets a view with a counter resource (all five parameters in use), slot 0 the plain one
    dev->CreateUnorderedAccessView(buf, nullptr, &u, c0);
    D3D12_CPU_DESCRIPTOR_HANDLE c0b = c0;
    c0b.ptr += inc;
    D3D12_UNORDERED_ACCESS_VIEW_DESC uc = u;
    uc.Buffer.StructureByteStride = 4;
    uc.Format = DXGI_FORMAT_UNKNOWN;
    dev->CreateUnorderedAccessView(buf, counter, &uc, c0b);
    dev->CreateUnorderedAccessView(buf, nullptr, &u, c1);
    Check(info.va != 0, "the captured struct was filled by the next view (va 0x" + std::to_string(info.va) + ")");
    ID3D12DescriptorHeap* heaps[] = { sv };
    cl->SetDescriptorHeaps(1, heaps);
    const UINT vals[4] = { 0xA5A5A5A5u, 0, 0, 0 };
    cl->ClearUnorderedAccessViewUint(g0, c1, buf, vals, 0, nullptr);
    ID3D12Resource* rb = MakeBuffer(4096, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_RESOURCE_BARRIER br = {};
    br.Transition.pResource = buf;
    br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    br.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    br.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    cl->ResourceBarrier(1, &br);
    cl->CopyBufferRegion(rb, 0, buf, 0, 4096);
    Flush();
    unsigned* m = nullptr;
    rb->Map(0, nullptr, (void**) &m);
    bool allSet = true;
    for (int i = 0; i < 1024; i++)
        allSet &= m[i] == 0xA5A5A5A5u;
    rb->Unmap(0, nullptr);
    Check(allSet, "a view created after the hook is in the descriptor it was made for: clearing through it filled the buffer");
    Check(DebugErrors() == 0, "the debug layer reports no error");
    return true;
}
static bool CaseViewHookPlain() { return ViewHook(false); }
static bool CaseViewHookChained() { return ViewHook(true); }

// ---- the view hook never drops a call ----
using ViewFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, ID3D12Resource*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
static ViewFn g_cntOrig;
static std::atomic<int> g_cntCalls { 0 };
static std::atomic<int> g_reMax { 0 }, g_reDepth { 0 };
static bool g_reEnter = false;
static D3D12_CPU_DESCRIPTOR_HANDLE g_reInnerHandle;
static ID3D12Resource* g_reInnerBuf = nullptr;
static D3D12_UNORDERED_ACCESS_VIEW_DESC g_viewDesc;
static void STDMETHODCALLTYPE CountHook(ID3D12Device* d, ID3D12Resource* r, ID3D12Resource* c, const D3D12_UNORDERED_ACCESS_VIEW_DESC* v, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    ++g_cntCalls;
    g_cntOrig(d, r, c, v, h);
}
// a wrapper that calls the same slot again before it passes the call on (the inner call must reach the driver too)
static void STDMETHODCALLTYPE ReenterHook(ID3D12Device* d, ID3D12Resource* r, ID3D12Resource* c, const D3D12_UNORDERED_ACCESS_VIEW_DESC* v, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    const int depth = ++g_reDepth;
    int m = g_reMax.load();
    while (depth > m && !g_reMax.compare_exchange_weak(m, depth)) {}
    ++g_cntCalls;
    if (g_reEnter)
    {
        g_reEnter = false;
        d->CreateUnorderedAccessView(g_reInnerBuf, nullptr, &g_viewDesc, g_reInnerHandle); // through the slot, so through the tap
    }
    g_cntOrig(d, r, c, v, h);
    --g_reDepth;
}
static void HookBefore(ViewFn fn)
{
    void** vt = *(void***) dev;
    g_cntOrig = (ViewFn) vt[19];
    DetourTransactionBegin();
    DetourUpdateThread(GetCurrentThread());
    DetourAttach(&(PVOID&) g_cntOrig, (PVOID) fn);
    Check(DetourTransactionCommit() == NO_ERROR, "a wrapper on CreateUnorderedAccessView is in place before the tap");
}
struct ClearRig
{
    ID3D12DescriptorHeap* sv = nullptr;
    ID3D12DescriptorHeap* cpuH = nullptr;
    UINT inc = 0;
    ClearRig(UINT n)
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = n;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&sv));
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&cpuH));
        inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    D3D12_CPU_DESCRIPTOR_HANDLE Sv(UINT i) const { auto h = sv->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T) i * inc; return h; }
    D3D12_CPU_DESCRIPTOR_HANDLE Cpu(UINT i) const { auto h = cpuH->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T) i * inc; return h; }
    // clear `buf` through the descriptor in shader-visible slot i (its twin goes into the non-visible heap) and read it back
    bool WorksThrough(UINT i, ID3D12Resource* buf)
    {
        dev->CreateUnorderedAccessView(buf, nullptr, &g_viewDesc, Cpu(i));
        auto g = sv->GetGPUDescriptorHandleForHeapStart();
        g.ptr += (UINT64) i * inc;
        ID3D12DescriptorHeap* heaps[] = { sv };
        cl->SetDescriptorHeaps(1, heaps);
        const UINT vals[4] = { 0xA5A5A5A5u, 0, 0, 0 };
        cl->ClearUnorderedAccessViewUint(g, Cpu(i), buf, vals, 0, nullptr);
        ID3D12Resource* rb = MakeBuffer(4096, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_RESOURCE_BARRIER br = {};
        br.Transition.pResource = buf;
        br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        br.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        br.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        cl->ResourceBarrier(1, &br);
        cl->CopyBufferRegion(rb, 0, buf, 0, 4096);
        Flush();
        unsigned* m = nullptr;
        rb->Map(0, nullptr, (void**) &m);
        bool all = true;
        for (int k = 0; k < 1024; k++)
            all &= m[k] == 0xA5A5A5A5u;
        rb->Unmap(0, nullptr);
        return all;
    }
};
static ID3D12Resource* UavBuffer()
{
    return MakeBuffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}
static void InitViewDesc()
{
    g_viewDesc = {};
    g_viewDesc.Format = DXGI_FORMAT_R32_UINT;
    g_viewDesc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    g_viewDesc.Buffer.NumElements = 1024;
}
static bool CaseViewReenter()
{
    InitViewDesc();
    HookBefore(ReenterHook);
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 9);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 11); // learns the range: the tap's hook is live after this
    Check(ModelTap::Testing::ViewTrampolineSet(), "the view hook is live and its trampoline is stored");
    ClearRig rig(2);
    ID3D12Resource* bufA = UavBuffer();
    ID3D12Resource* bufB = UavBuffer();
    g_reInnerBuf = bufB;
    g_reInnerHandle = rig.Sv(1);
    g_reMax = 0;
    g_cntCalls = 0;
    g_reEnter = true;
    dev->CreateUnorderedAccessView(bufA, nullptr, &g_viewDesc, rig.Sv(0));
    Check(g_cntCalls == 2, "outer and inner call both reached the driver side (" + std::to_string(g_cntCalls.load()) + " of 2)");
    Check(g_reMax == 2, "the wrapper was entered twice, no deeper (depth " + std::to_string(g_reMax.load()) + ")");
    Check(rig.WorksThrough(0, bufA), "the outer view is in its descriptor and works");
    Check(rig.WorksThrough(1, bufB), "the inner view (made while re-entered) is in its descriptor and works");
    // the same again while a capture is pending on this thread, so the hook's slow path runs behind the re-entry
    NvUavInfo info = {};
    info.version = (unsigned) sizeof info | (2u << 16);
    cap(dev, &info);
    g_cntCalls = 0;
    g_reEnter = true;
    dev->CreateUnorderedAccessView(bufA, nullptr, &g_viewDesc, rig.Sv(0));
    Check(g_cntCalls == 2, "with a capture pending both calls still arrive (" + std::to_string(g_cntCalls.load()) + " of 2)");
    Check(info.va != 0, "and the capture was answered by the outer view");
    Check(rig.WorksThrough(1, bufB), "the inner view still works");
    Check(LogCount("watching unordered access view creation") == 1, "hook placed once");
    Check(DebugErrors() == 0, "the debug layer reports no error");
    return true;
}

static std::atomic<int> g_probeRan { 0 };
static ClearRig* g_probeRig = nullptr;
static ID3D12Resource* g_probeBuf = nullptr;
static void InstallProbe(void* trampoline)
{ // the trampoline is callable now, before the patch is live: use it for a real view (called on the installing thread)
    if (!trampoline)
        return;
    ((ViewFn) trampoline)(dev, g_probeBuf, nullptr, &g_viewDesc, g_probeRig->Sv(0));
    ++g_probeRan;
}
static bool CaseViewInstallWindow()
{
    InitViewDesc();
    HookBefore(CountHook);
    Prepare();
    ClearRig rig(2);
    ClearRig other(1);
    ID3D12Resource* probeBuf = UavBuffer();
    ID3D12Resource* buf = UavBuffer();
    g_probeRig = &rig;
    g_probeBuf = probeBuf;
    ModelTap::Testing::SetInstallProbe(InstallProbe);
    Check(!ModelTap::Testing::ViewTrampolineSet(), "no trampoline before the first capture");
    std::atomic<bool> go { false }, stop { false };
    std::atomic<int> issued { 0 };
    std::thread t([&]() {
        while (!go.load()) {}
        const auto h = other.Cpu(0);
        while (!stop.load())
        { // a game thread making views while the hook is installed
            dev->CreateUnorderedAccessView(buf, nullptr, &g_viewDesc, h);
            ++issued;
        }
    });
    g_cntCalls = 0;
    go = true;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    NvUavInfo info = {};
    info.version = (unsigned) sizeof info | (2u << 16);
    cap(dev, &info); // the first capture installs the hook while the other thread is running
    const int issuedAtInstall = issued.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    stop = true;
    t.join();
    Check(g_probeRan == 1, "the install probe ran once, before the patch was live");
    Check(ModelTap::Testing::ViewTrampolineSet(), "the hook is live and its trampoline is stored");
    Check(LogHas("watching unordered access view creation"), "the hook was placed");
    Check(issuedAtInstall > 0 && issued.load() > issuedAtInstall, "views were made before and after the install (" + std::to_string(issuedAtInstall) + " / " + std::to_string(issued.load()) + ")");
    Check(g_cntCalls == issued.load() + 1, "no call was dropped: " + std::to_string(g_cntCalls.load()) + " arrived, " + std::to_string(issued.load()) + " made by the thread + 1 probe");
    Check(rig.WorksThrough(0, probeBuf), "the view made through the trampoline before the patch is live works");
    // a stress run of the install itself: many threads, one install, nothing dropped
    Check(DebugErrors() == 0, "the debug layer reports no error");
    return true;
}

static bool CasePendingStale()
{ // threads ask for a range and die before making a view: their entries must not fill the list; the next real capture still works
    Prepare();
    for (int i = 0; i < 40; i++)
    {
        std::thread t([]() { NvUavInfo info = {}; info.version = (unsigned) sizeof info | (2u << 16); cap(dev, &info); });
        t.join();
    }
    // a thread that captures and never makes a view, then a normal arena on this thread
    Inst in;
    in.dll = &g_modA;
    Shape s;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 7);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 6);
    const double mx = CompareScores(0, ten, s.ntok(), s.cols, s.rows);
    Check(mx >= 0 && mx < 1e-4, "after 40 dead threads' captures the buffer range is still learned and the scores are exact");
    // the same thread asks twice before a view: the later ask is the one the view fills
    NvUavInfo i1 = {}, i2 = {};
    i1.version = i2.version = (unsigned) sizeof i1 | (2u << 16);
    cap(dev, &i1);
    cap(dev, &i2);
    ID3D12Resource* buf = MakeBuffer(1 << 20, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = DXGI_FORMAT_R32_TYPELESS;
    u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.NumElements = (1 << 20) / 4;
    u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    dev->CreateUnorderedAccessView(buf, nullptr, &u, NextDescriptor());
    Check(i2.va == buf->GetGPUVirtualAddress(), "the view filled the newest ask of its thread");
    Check(DebugErrors() == 0, "the debug layer reports no error");
    return true;
}

// ---- a freed buffer's range must not vouch for a new, smaller arena ----
// The tap's list of address ranges keeps the ranges of buffers the model freed. A new arena that is smaller sits inside an old
// big range: for a read that is not verified only the newest range that holds the pointer may decide. A wrapper below the
// tap's hook rewrites what the driver reports for one view, which is how the test makes "a new smaller arena inside the old
// big one" without a second real allocation at an address of the test's choosing.
static NvUavInfo* g_fakeInfo = nullptr;
static unsigned long long g_fakeVa = 0, g_fakeSize = 0;
static void STDMETHODCALLTYPE RewriteHook(ID3D12Device* d, ID3D12Resource* r, ID3D12Resource* c, const D3D12_UNORDERED_ACCESS_VIEW_DESC* v, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    g_cntOrig(d, r, c, v, h);
    if (g_fakeInfo)
    {
        g_fakeInfo->va = g_fakeVa;
        g_fakeInfo->size = g_fakeSize;
        g_fakeInfo = nullptr;
    }
}
// reports `va`/`size` as the range of the next view this thread makes
static void ReportRange(unsigned long long va, unsigned long long size)
{
    NvUavInfo info = {};
    info.version = (unsigned) sizeof info | (2u << 16);
    cap(dev, &info);
    g_fakeInfo = &info;
    g_fakeVa = va;
    g_fakeSize = size;
    ID3D12Resource* buf = MakeBuffer(1 << 20, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = DXGI_FORMAT_R32_TYPELESS;
    u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.NumElements = (1 << 20) / 4;
    u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    dev->CreateUnorderedAccessView(buf, nullptr, &u, NextDescriptor());
    g_fakeInfo = nullptr;
}
static bool StaleRange(bool verified)
{
    HookBefore(RewriteHook); // before the tap's own hook goes in (the first capture)
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    s.fp8 = verified;
    s.extra = 130; // an unlisted Model A shape needs its writer at launch 139
    if (verified)
        Allow(s);
    Arena a = MakeArena(); // the big range
    std::vector<unsigned char> ten = verified ? RandomTensor(s.ntok(), 31) : RandomTensor16(s.ntok(), 31);
    PutTensor(a, s.tensorOffset, ten);
    // a newer, smaller arena inside it: the tensor's start is inside it, near its end, and the tensor does not fit
    ReportRange(a.va + (512ull << 10), (512ull << 10) + (100ull << 10));
    Play(in, s, a, 4);
    Output o;
    const unsigned long long reads = GetOutput(o, 0) ? o.evaluation : 0;
    if (verified)
    {
        Check(reads == 2, "stock fp8 read: the old big range still counts (stock path unchanged), 2 reads of 4 (" + std::to_string(reads) + ")");
        Check(!LogHas("does not lie inside an address range"), "stock fp8 read: no range complaint");
        Check(o.verified, "the read says it is verified");
        return true;
    }
    Check(reads == 0, "plain fp16 read (not verified): the newest range holding the pointer is too small, no read (" + std::to_string(reads) + ")");
    Check(LogHas("does not lie inside an address range"), "R_RANGE is said");
    Check(!LogHas("switched off"), "two failures do not switch it off");
    // the same view made again: its range is the newest again (and a range seen again takes its new size)
    ID3D12Resource* big = a.res;
    NvUavInfo again = {};
    again.version = (unsigned) sizeof again | (2u << 16);
    cap(dev, &again);
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = DXGI_FORMAT_R32_TYPELESS;
    u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.NumElements = (UINT) (a.size / 4);
    u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    dev->CreateUnorderedAccessView(big, nullptr, &u, NextDescriptor());
    Check(again.va == a.va, "(the big arena's view was made again)");
    Play(in, s, a, 4);
    GetOutput(o, 0);
    Check(o.evaluation >= 2 && !o.verified, "after the big range is the newest again the plain fp16 read goes through, not verified (" + std::to_string(o.evaluation) + ")");
    const double mx = CompareScores(0, ten, s.ntok(), s.cols, s.rows, nullptr, false, true);
    Check(mx >= 0 && mx < 1e-4, "and its scores are exact");
    return true;
}
static bool CaseStaleRangeUnverified() { return StaleRange(false); }
static bool CaseStaleRangeVerified() { return StaleRange(true); }

// ---- cases in which the reader must stay off ----
// plays `evals` evaluations of `s` with the model file A and reports whether any read happened
static unsigned long long Negative(const Shape& s, bool allow, int evals, bool tensor = true)
{
    Prepare();
    Inst in;
    in.dll = &g_modA;
    if (allow)
        Allow(s);
    Arena a = MakeArena();
    if (tensor)
    {
        auto ten = RandomTensor(s.ntok() ? s.ntok() : 1, 3);
        PutTensor(a, s.tensorOffset, ten);
    }
    Play(in, s, a, evals);
    Output o;
    const unsigned long long reads = GetOutput(o, 0) ? o.evaluation : 0;
    Check(reads == 0, "no read");
    Check(OnceEach(), "each 'skipped' reason logged once");
    Check(SUCCEEDED(dev->GetDeviceRemovedReason()) && DebugErrors() == 0, "device healthy, debug layer quiet");
    return reads;
}
static bool CaseUntestedSet()
{
    Shape s;
    Negative(s, false, 8);
    Check(LogHas("kernel set not tested yet"), "'kernel set not tested yet' with the kernel set number");
    Check(LogCount("kernel set not tested yet") == 1, "one line only");
    char want[32];
    std::snprintf(want, sizeof want, "%016llx", ExpectedSet(s));
    Check(LogHas(want), "the line names the set (so it can be added after a test run)");
    Check(!LogHas("evaluation shape learned"), "not reported as learned");
    return true;
}
static bool CaseUntestedSetTried()
{ // the option on (default): an unlisted kernel set is read all the same, tagged unverified, with its hash line
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s; // (not allowed on purpose)
    s.extra = 130; // an unlisted Model A shape needs its writer at launch 139
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 12346);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 8);
    unsigned long long evals = 0;
    const double mx = CompareScores(0, ten, s.ntok(), s.cols, s.rows, &evals);
    Check(mx >= 0 && mx < 1e-4 && evals == 6, "read, exactly (" + std::to_string(mx) + ", " + std::to_string(evals) + ")");
    Check(LogCount("hash line: net=A elem=1") == 1 && !LogHas("kernel set not tested yet"), "one hash line, no refusal line");
    char want[40];
    std::snprintf(want, sizeof want, "set=0x%016llx", ExpectedSet(s));
    Check(LogHas(want), "the hash line names the set");
    Check(std::string(ModelTap::Status()) == "reading Model A (unverified model)", "status: " + ModelTap::Status());
    Check(!LogHas("switched off"), "nothing switched off");
    return true;
}
static bool CaseNegParamSize()
{
    Shape s;
    s.writerParams = 72;
    Negative(s, false, 10);
    Check(LogHas("unexpected parameter size") && LogHas("switched off after 5 failures"), "parameter size refused, five failures switch it off");
    return true;
}
static bool CaseNegOutside()
{
    Shape s;
    s.ptrDelta = -(1ll << 30); // far below the arena
    // the follower reads the same pointer, so the evaluation is well formed but the address was never obtained by the model
    Negative(s, true, 10);
    Check(LogHas("does not lie inside an address range"), "pointer outside every known buffer");
    return true;
}
static bool CaseNegFollower()
{
    Shape s;
    s.goodFollower = false;
    Negative(s, true, 10);
    Check(LogHas("the launch after the writer is not"), "wrong follower");
    return true;
}
static bool CaseNegSmallNet()
{
    Shape s;
    s.chained = 2;
    Negative(s, true, 10);
    Check(LogHas("block count"), "small network");
    return true;
}
static Shape ModelBShape();
static bool Fp16Exact(bool modelB, unsigned rows, unsigned cols)
{ // plain fp16 kernels: tensor of 2-byte values in the layout the readout expects, scores equal the CPU reference with the same weights
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s = modelB ? ModelBShape() : Shape();
    s.fp8 = false;
    s.rows = rows;
    s.cols = cols;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor16(s.ntok(), modelB ? 777 : 4242);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 8);
    unsigned long long evals = 0;
    const double mx = CompareScores(0, ten, s.ntok(), s.cols, s.rows, &evals, modelB, true);
    Check(mx >= 0 && mx < 1e-4, "fp16 tensor: scores equal the CPU reference (max relative difference " + std::to_string(mx) + ")");
    Check(evals == 6, "fp16 tensor: 6 reads of 8 (" + std::to_string(evals) + ")");
    Check(!LogHas("switched off") && !LogHas("2 bytes per value"), "fp16 tensor: nothing refused, nothing switched off");
    {
        Output od;
        Check(GetOutput(od, 0) && od.elem == 2 && od.net == (modelB ? 1 : 0) && od.verified, "the output says plain fp16, the network, verified (the set was allowed)");
    }
    return true;
}
static bool CaseFp16KernelFailure()
{ // our plain fp16 readout kernel cannot be made: only plain FP16 models lose their reading, the fp8 reader goes on
    ModelTap::Testing::FailFp16Kernel(true);
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s8;
    Shape s16;
    s16.fp8 = false;
    s16.tensorOffset = 8ull << 20;
    Allow(s8);
    Allow(s16);
    Arena a = MakeArena();
    auto t8 = RandomTensor(s8.ntok(), 51);
    auto t16 = RandomTensor16(s16.ntok(), 52);
    PutTensor(a, s8.tensorOffset, t8);
    PutTensor(a, s16.tensorOffset, t16);
    Play(in, s8, a, 6);
    unsigned long long before = 0;
    double mx = CompareScores(0, t8, s8.ntok(), s8.cols, s8.rows, &before);
    Check(mx >= 0 && mx < 1e-4 && before == 4, "the fp8 reader reads exactly (" + std::to_string(mx) + ", " + std::to_string(before) + " reads)");
    Check(LogCount("plain fp16 readout kernel could not be made") == 1, "one line says the fp16 kernel could not be made");
    Check(!LogHas("our kernel module could not be created") && !LogHas("switched off"), "it is no module failure and nothing is switched off");
    Play(in, s16, a, 8);
    unsigned long long afterFp16 = 0;
    Output o;
    if (GetOutput(o, 0))
        afterFp16 = o.evaluation;
    Check(afterFp16 == before, "plain fp16 evaluations are not read (" + std::to_string(afterFp16) + " reads, was " + std::to_string(before) + ")");
    Check(LogHas("plain FP16 models are not read"), "the skipped fp16 read says why, once");
    Check(LogCount("our readout kernel for plain fp16 tensors could not be made") == 1, "said once");
    Check(!LogHas("switched off") && ModelTap::Status().find("off") == std::string::npos, "the reader is not off: " + ModelTap::Status());
    Play(in, s8, a, 4);
    unsigned long long after = 0;
    mx = CompareScores(0, t8, s8.ntok(), s8.cols, s8.rows, &after);
    Check(mx >= 0 && mx < 1e-4 && after > afterFp16, "the fp8 reader keeps reading after fp16 evaluations were passed over (" + std::to_string(after) + ")");
    return true;
}
static bool CaseFp16ModelA() { return Fp16Exact(false, 72, 128); }
static bool CaseFp16ModelB() { return Fp16Exact(true, 96, 168); }
static bool CaseNegGrid()
{
    Shape s;
    s.rows = 0;
    s.cols = 0;
    Negative(s, true, 10, false);
    Check(LogHas("out of bounds"), "grid of 0");
    return true;
}
static bool CaseNegGridAbsurd()
{
    Shape s;
    s.rows = 100000;
    s.cols = 128;
    Negative(s, true, 10, false);
    Check(LogHas("out of bounds"), "absurd grid");
    return true;
}
static bool CaseNegTokens()
{
    Shape s;
    s.rows = 12;
    s.cols = 12;
    Negative(s, true, 10);
    Check(LogHas("not a multiple of 32"), "token count not a multiple of 32");
    return true;
}
static bool CaseNegMisaligned()
{
    Shape s;
    s.ptrDelta = 8;
    Negative(s, true, 10);
    Check(LogHas("16-byte aligned"), "a source pointer that is not 16-byte aligned is refused");
    return true;
}
static bool CaseNegUnknownNames()
{
    Shape s;
    s.unknownNames = true;
    Negative(s, true, 10, false);
    Check(LogHas("an evaluation ended without the writer launch"), "kernel names of no known role");
    return true;
}
static bool CaseNegPair()
{
    Shape s;
    s.pair = true;
    Negative(s, true, 10);
    Check(LogHas("several kernels in one NvAPI call") && LogHas("reader switched off"), "two kernels in one call switch it off");
    return true;
}
static bool CaseModuleRefused()
{
    // (RunOne handed the tap a CreateCuModule that fails)
    Shape s;
    Negative(s, true, 12);
    Check(LogHas("our kernel module could not be created"), "module refusal is logged");
    Check(std::string(ModelTap::Status()).find("could not be made") != std::string::npos, "status says our kernel could not be made");
    return true;
}
static bool CaseSecondSlot()
{ // two tensor addresses in turn within one pass: reads are skipped (never off), and resume once the address holds still
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    Allow(s);
    Arena a = MakeArena(), b = MakeArena();
    auto ten = RandomTensor(s.ntok(), 3), tenB = RandomTensor(s.ntok(), 9);
    PutTensor(a, s.tensorOffset, ten);
    PutTensor(b, s.tensorOffset, tenB);
    Warm(in, s);
    for (int i = 0; i < 24; i++)
    {
        RunEvaluation(in, s, (i & 1 ? b : a).va + s.tensorOffset);
        Flush();
    }
    Check(LogHas("keeps changing") && !LogHas("reader switched off"), "two addresses in turn in one pass: skipped, not off");
    Check(std::string(ModelTap::Status()).find("off") == std::string::npos, "status never says off: " + std::string(ModelTap::Status()));
    Output o;
    GetOutput(o, 0);
    Check(o.evaluation <= 6, "few reads while they flip (" + std::to_string(o.evaluation) + ")");
    Sleep(2300); // the flip window passes; the address now holds still
    for (int i = 0; i < 6; i++)
    {
        RunEvaluation(in, s, a.va + s.tensorOffset);
        Flush();
    }
    unsigned long long ev = 0;
    const double m = CompareScores(0, ten, s.ntok(), s.cols, s.rows, &ev);
    Check(m >= 0 && m < 1e-4, "reads resumed on the steady address and match its tensor");
    return true;
}
static bool CaseMultipass()
{ // pass 0 and pass 1 each with an arena of their own: the address alternates A, B, A, B and the tap stays on
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    Allow(s);
    Arena a = MakeArena(), b = MakeArena();
    auto t0 = RandomTensor(s.ntok(), 11), t1 = RandomTensor(s.ntok(), 22);
    PutTensor(a, s.tensorOffset, t0);
    PutTensor(b, s.tensorOffset, t1);
    int f0 = 0, f1 = 0; // two features: their addresses name the passes
    Warm(in, s);
    for (int i = 0; i < 20; i++)
    {
        RunEvaluation(in, s, (i & 1 ? b : a).va + s.tensorOffset, i & 1 ? (const void*) &f1 : (const void*) &f0);
        Flush();
    }
    unsigned long long e0 = 0, e1 = 0;
    const double m0 = CompareScores(0, t0, s.ntok(), s.cols, s.rows, &e0), m1 = CompareScores(1, t1, s.ntok(), s.cols, s.rows, &e1);
    Check(m0 >= 0 && m0 < 1e-4 && m1 >= 0 && m1 < 1e-4, "each pass has its own scores, exact for its own tensor");
    Check(e0 == 9 && e1 == 9, "both passes read every evaluation after the shape was learned (" + std::to_string(e0) + "/" + std::to_string(e1) + ")");
    Check(!LogHas("within one pass") && !LogHas("switched off"), "alternating addresses across passes: stays on, no 'second slot'");
    Check(LogCount("multipass") == 1, "multipass said once");
    Output o2;
    Check(!GetOutput(o2, 2), "a pass that never ran has no output");
    return true;
}
static bool Recreate()
{ // the weights switch: the model is made again (new feature, new arena) again and again; the renderer's first pass is
  // always pass 0 and its map must be fresh after every one of them, also the first
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    Allow(s);
    Warm(in, s);
    int features[8] = {};
    for (int cycle = 0; cycle < 6; cycle++)
    {
        Arena a = MakeArena();
        auto t = RandomTensor(s.ntok(), 100 + cycle);
        PutTensor(a, s.tensorOffset, t);
        Output before;
        const unsigned long long ev0 = GetOutput(before, 0) ? before.evaluation : 0;
        for (int i = 0; i < 12; i++)
        {
            RunEvaluation(in, s, a.va + s.tensorOffset, &features[cycle], 0);
            Flush();
        }
        unsigned long long e = 0;
        const double m = CompareScores(0, t, s.ntok(), s.cols, s.rows, &e);
        Check(m >= 0 && m < 1e-4 && e > ev0 + 4,
              "cycle " + std::to_string(cycle) + ": pass 0 has a fresh, exact map after the model was made again (reads " +
                  std::to_string(ev0) + " -> " + std::to_string(e) + ")");
        Check(!LogHas("switched off"), "cycle " + std::to_string(cycle) + ": stays on");
    }
    return true;
}
static bool CaseRecreate() { return Recreate(); }
static bool CaseSmallNetInTurn()
{ // the multipass game order: the lesser network's evaluations come between the main one's and are a plain skip
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape big, lesser;
    lesser.chained = 2;
    Allow(big);
    Arena a = MakeArena();
    auto ten = RandomTensor(big.ntok(), 5);
    PutTensor(a, big.tensorOffset, ten);
    Warm(in, big);
    Warm(in, lesser);
    for (int i = 0; i < 16; i++)
    {
        RunEvaluation(in, lesser, a.va + big.tensorOffset);
        Flush();
        RunEvaluation(in, big, a.va + big.tensorOffset);
        Flush();
    }
    const double m = CompareScores(0, ten, big.ntok(), big.cols, big.rows);
    Check(m >= 0 && m < 1e-4, "the main network is read exactly while the lesser one is skipped");
    Check(LogCount("block count") == 1 && !LogHas("switched off"), "one skip line, never switched off");
    const std::string st = ModelTap::Status();
    Check(st.find("reading") == 0 && st.find("passed over") != std::string::npos, "status says reading and the skipped count: " + st);
    // real failures in a row (a wrong parameter size) switch it off, and the status says so
    Shape bad = big;
    bad.writerParams = 72;
    Warm(in, bad);
    for (int i = 0; i < 6; i++)
    {
        RunEvaluation(in, bad, a.va + big.tensorOffset);
        Flush();
    }
    const std::string off = ModelTap::Status();
    Check(LogHas("switched off after 5 failures") && off.find("reading") == 0 && off.find("1 model file off (off after") != std::string::npos, "real failures switch it off, the status names it: " + off);
    return true;
}
// The small network (Model B): another block count, another grid, its own readout; this test shape's kernel set is not on
// the tested list, so it is read only after the test lets it. Its writer is launch 71, where Model B has it.
static Shape ModelBShape()
{
    Shape b;
    b.chained = (int) ModelTapDataB::kStageBlocks;
    b.extra = 68;
    b.rows = 48;
    b.cols = 88;
    return b;
}
static bool CaseModelB()
{
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape b = ModelBShape();
    Allow(b);
    Arena a = MakeArena();
    auto ten = RandomTensor(b.ntok(), 77);
    PutTensor(a, b.tensorOffset, ten);
    Play(in, b, a, 8);
    unsigned long long evals = 0;
    const double mx = CompareScores(0, ten, b.ntok(), b.cols, b.rows, &evals, true);
    Check(mx >= 0 && mx < 1e-4, "Model B: scores equal the CPU reference with its own weights (max relative difference " + std::to_string(mx) + ")");
    Check(evals == 6, "Model B: reading starts at the third evaluation (" + std::to_string(evals) + ")");
    Check(LogHas("Model B") && LogHas("reading starts"), "the learned line names Model B");
    Check(std::string(ModelTap::Status()) == "reading Model B (stock)", "status says reading Model B (stock): " + ModelTap::Status());
    Check(OnceEach() && !LogHas("switched off") && !LogHas("block count"), "nothing skipped, nothing switched off");
    {
        // the stock fp8 tensors of Model B are read with the EARLIER fit, not the joint one: the scores differ from the
        // joint fit's reference by more than rounding
        Output od;
        Check(GetOutput(od, 0) && od.net == 1 && od.elem == 1 && od.verified, "the output says Model B, fp8, verified");
        auto got = Fetch(od.scores, b.ntok());
        double worstJoint = 0;
        for (unsigned t = 0; t < b.ntok(); t++)
        {
            float w[256];
            for (int k = 0; k < 256; k++)
                w[k] = ModelTapDataB::kWeights[LogicalOf(k)];
            const double joint = ReferenceScore(ten.data(), b.ntok(), t, w, ModelTapDataB::kBias, ModelTapDataB::kGain);
            worstJoint = (std::max)(worstJoint, std::fabs(got[t] - joint));
        }
        Check(worstJoint > 1e-3, "stock Model B scores are not the joint fit's (largest difference " + std::to_string(worstJoint) + ")");
    }
    return true;
}
static bool CaseModelBUnlisted()
{ // not allowed, option off: learned, never read, one line that names the hash and the launch counts
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape b = ModelBShape();
    Arena a = MakeArena();
    auto ten = RandomTensor(b.ntok(), 78);
    PutTensor(a, b.tensorOffset, ten);
    Play(in, b, a, 10);
    Output o;
    Check(!GetOutput(o, 0), "no read on an unlisted kernel set");
    Check(LogCount("kernel set not tested yet") == 1 && LogHas("Model B") && LogHas("launches") && LogHas("unknown kernel set"), "one line: Model B, launches, unknown kernel set");
    char want[32];
    std::snprintf(want, sizeof want, "%016llx", ExpectedSet(b));
    Check(LogHas(want), "the line names the set (the number a game run needs to read off)");
    Check(!LogHas("switched off") && !LogHas("reading starts"), "not switched off, not reported as learned");
    const std::string st = ModelTap::Status();
    Check(st.find("Model B: kernel set not recognised yet") != std::string::npos, "status says it in words: " + st);
    return true;
}
static bool CaseModelBUnlistedTried()
{ // the option on: Model B with an unlisted kernel set is read, tagged unverified
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape b = ModelBShape();
    Arena a = MakeArena();
    auto ten = RandomTensor(b.ntok(), 79);
    PutTensor(a, b.tensorOffset, ten);
    Play(in, b, a, 8);
    unsigned long long evals = 0;
    const double mx = CompareScores(0, ten, b.ntok(), b.cols, b.rows, &evals, true);
    Check(mx >= 0 && mx < 1e-4 && evals == 6, "Model B read with its own weights (" + std::to_string(mx) + ", " + std::to_string(evals) + ")");
    Check(LogCount("hash line: net=B elem=1") == 1, "the hash line names Model B");
    Check(std::string(ModelTap::Status()) == "reading Model B (unverified model)", "status: " + ModelTap::Status());
    return true;
}
static bool CaseUnlistedWrongLaunch()
{ // an unlisted shape with no chained launches is guessed to be Model B, but its writer is not at launch 71: not read
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape b = ModelBShape();
    b.extra = 130; // the writer is launch 133
    Arena a = MakeArena();
    auto ten = RandomTensor(b.ntok(), 81);
    PutTensor(a, b.tensorOffset, ten);
    Play(in, b, a, 10);
    Output o;
    Check(!GetOutput(o, 0), "no read");
    Check(LogCount("hash line: net=B elem=1") == 1, "the hash line is logged (first)");
    Check(LogCount("not a network the reader knows") == 1, "one line says why it is not read");
    Check(!LogHas("switched off") && OnceEach(), "nothing switched off, each reason once");
    return true;
}
static bool CaseUnknownLayoutTried()
{ // a block count the reader has no readout for: learned, hash line, never read, nothing switched off
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    s.chained = 2;
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 80);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 10);
    Output o;
    Check(!GetOutput(o, 0), "no read");
    Check(LogCount("hash line: net=?") == 1, "the hash line is printed although no readout exists");
    Check(!LogHas("switched off"), "nothing switched off");
    Check(ModelTap::Status().find("unknown layout") != std::string::npos, "status names it: " + ModelTap::Status());
    return true;
}
static bool CaseModelBInTurn()
{ // Pass2Preset 2: the main network on pass 0 and the little one on pass 1, each read with its own readout and grid
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape big, little = ModelBShape();
    Allow(big);
    Allow(little);
    Arena a = MakeArena(), b = MakeArena();
    auto t0 = RandomTensor(big.ntok(), 31), t1 = RandomTensor(little.ntok(), 32);
    PutTensor(a, big.tensorOffset, t0);
    PutTensor(b, little.tensorOffset, t1);
    int f0 = 0, f1 = 0;
    Warm(in, big);
    Warm(in, little);
    for (int i = 0; i < 24; i++)
    {
        if (i & 1)
            RunEvaluation(in, little, b.va + little.tensorOffset, &f1);
        else
            RunEvaluation(in, big, a.va + big.tensorOffset, &f0);
        Flush();
    }
    const double m0 = CompareScores(0, t0, big.ntok(), big.cols, big.rows, nullptr, false);
    const double m1 = CompareScores(1, t1, little.ntok(), little.cols, little.rows, nullptr, true);
    Check(m0 >= 0 && m0 < 1e-4 && m1 >= 0 && m1 < 1e-4, "pass 0 is exact with Model A's readout, pass 1 with Model B's");
    Check(!LogHas("within one pass") && !LogHas("switched off") && !LogHas("block count"), "alternating networks: stays on, nothing skipped");
    return true;
}
static bool CaseFault()
{ // a fault inside the tap's own analysis: it switches itself off, the lock is handed back, and the process goes on
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 3);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 4);
    ModelTap::Testing::FaultNextAnalysis();
    Play(in, s, a, 1);
    Check(LogHas("a fault inside the tap's own code"), "the fault was caught and logged");
    Check(!ModelTap::Enabled(), "the tap is off for the rest of the run");
    // another thread must not be stuck on the lock
    std::atomic<bool> done { false };
    std::atomic<bool> free { false };
    std::thread t([&]() {
        free = ModelTap::Testing::LockIsFree(); // the tap's lock, tried from a thread that never faulted
        done = true;
    });
    for (int i = 0; i < 40 && !done; i++)
        Sleep(50);
    Check(done.load() && free.load(), "another thread can take the tap's lock (it was handed back after the fault)");
    if (done)
        t.join();
    else
        t.detach();
    Check(std::string(ModelTap::Status()) == "off after a fault (see log)", "status says off after a fault");
    Play(in, s, a, 3); // the game's launches go on unhindered
    Check(SUCCEEDED(dev->GetDeviceRemovedReason()), "device healthy");
    return true;
}
static bool CaseForeign()
{ // launches of kernels the tap was never told about, and of ones with names that are not the model's: ignored
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 3);
    PutTensor(a, s.tensorOffset, ten);
    Inst foreign; // made WITHOUT the tap's OnCreateFunction (a plain NvAPI call)
    std::string ptx = EmptyPtx("cc_fused_swin_8h_256_8_outview_wait_fp8", 88);
    void *mod = nullptr, *fn = nullptr;
    cmod(dev, ptx.data(), (unsigned) ptx.size(), &mod);
    cfn(dev, mod, "cc_fused_swin_8h_256_8_outview_wait_fp8", &fn);
    unsigned char params[88] = {};
    for (int i = 0; i < 20; i++)
    {
        NvLaunch k = { fn, { 8, 8, 1 }, { 1, 1, 1 }, 0, params, 88 };
        LaunchWrapped(&k, 1);
    }
    NvLaunch bad = { nullptr, { 1, 1, 1 }, { 1, 1, 1 }, 0, nullptr, 0 };
    ModelTap::OnLaunch(g_nv, cl, &bad, 1); // a launch call with a null function and no parameters
    ModelTap::OnLaunch(g_nv, cl, nullptr, 0);
    ModelTap::OnLaunch(g_nv, nullptr, &bad, 1);
    Flush();
    Output o;
    Check(!GetOutput(o, 0), "launches of unknown functions do nothing");
    Play(in, s, a, 5);
    const double mx = CompareScores(0, ten, s.ntok(), s.cols, s.rows);
    Check(mx >= 0 && mx < 1e-4, "the model's own launches are read as before");
    Check(!LogHas("switched off") && SUCCEEDED(dev->GetDeviceRemovedReason()), "nothing switched off, device healthy");
    return true;
}
static bool CaseTwoModels()
{ // a game's own copy and OptiScaler's: two model files with the same weights, each with its own kernels and buffer
    Prepare(true);
    Check(g_modA.h && g_modB.h && g_modA.h != g_modB.h, "two model files loaded as separate modules");
    Inst ia, ib;
    ia.dll = &g_modA;
    ib.dll = &g_modB;
    Shape s;
    Allow(s);
    Arena a = MakeArena(), b = MakeArena();
    auto ta = RandomTensor(s.ntok(), 31), tb = RandomTensor(s.ntok(), 32);
    PutTensor(a, s.tensorOffset, ta);
    PutTensor(b, s.tensorOffset, tb);
    Warm(ia, s);
    Warm(ib, s);
    for (int i = 0; i < 16; i++)
    {
        RunEvaluation(i & 1 ? ib : ia, s, (i & 1 ? b : a).va + s.tensorOffset);
        Flush();
    }
    unsigned long long e = 0;
    // both model files write their own tensor; the score buffer is per pass, so it holds the latest of the two: check it is exact for one of them
    const double ma = CompareScores(0, ta, s.ntok(), s.cols, s.rows, &e), mb = CompareScores(0, tb, s.ntok(), s.cols, s.rows);
    Check((ma >= 0 && ma < 1e-4) != (mb >= 0 && mb < 1e-4) || (ma < 1e-4 && mb < 1e-4), "the buffer holds one model's latest scores exactly");
    Check(e >= 10, "both files were read (" + std::to_string(e) + " reads)");
    Check(LogCount("makes kernels (told by the call stack)") == 2, "both model files were told by the call stack");
    Check(!LogHas("switched off") && !LogHas("could not be told"), "nothing switched off");
    return true;
}
static bool CaseSecondFileAlone()
{ // two model files loaded (a game's copy and ours), only the second ever makes kernels: it is found by the call stack, not "the first loaded"
    Prepare(true);
    Inst in;
    in.dll = &g_modB;
    Shape s;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 6);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 6);
    const double mx = CompareScores(0, ten, s.ntok(), s.cols, s.rows);
    Check(mx >= 0 && mx < 1e-4, "read, exact");
    Check(LogHas("modB") && LogHas("makes kernels (told by the call stack)") && !LogHas("modA"), "the second file is the one told, by the call stack");
    return true;
}
static bool CaseTwoModelsOneUnweighted()
{ // the second file carries other records: its evaluations are skipped, the first file is read
    Prepare(false, true);
    Check(g_modC.h != nullptr, "the file without the records is loaded");
    Inst ia, ic;
    ia.dll = &g_modA;
    ic.dll = &g_modC;
    Shape s;
    Allow(s);
    Arena a = MakeArena(), c = MakeArena();
    auto ta = RandomTensor(s.ntok(), 41), tc = RandomTensor(s.ntok(), 42);
    PutTensor(a, s.tensorOffset, ta);
    PutTensor(c, s.tensorOffset, tc);
    Warm(ia, s);
    Warm(ic, s);
    for (int i = 0; i < 16; i++)
    {
        RunEvaluation(i & 1 ? ic : ia, s, (i & 1 ? c : a).va + s.tensorOffset);
        Flush();
    }
    unsigned long long e = 0;
    const double ma = CompareScores(0, ta, s.ntok(), s.cols, s.rows, &e);
    Check(ma >= 0 && ma < 1e-4, "the file with the records is read, exactly");
    Check(LogHas("no readout for it") && LogHas("other model files are not affected"), "the other file is skipped alone, with one line");
    Check(!LogHas("switched off"), "nothing is switched off");
    return true;
}
static bool CaseUnweightedFileTried()
{ // the option on: the file with other weight records is read too, tagged unverified
    Prepare(false, true);
    Inst ic;
    ic.dll = &g_modC;
    Shape s;
    Allow(s);
    Arena c = MakeArena();
    auto tc = RandomTensor(s.ntok(), 43);
    PutTensor(c, s.tensorOffset, tc);
    Play(ic, s, c, 8);
    unsigned long long e = 0;
    const double mc = CompareScores(0, tc, s.ntok(), s.cols, s.rows, &e);
    Check(mc >= 0 && mc < 1e-4 && e == 6, "the file without the stock records is read, exactly (" + std::to_string(mc) + ")");
    Check(!LogHas("no readout for it"), "no refusal line");
    Check(std::string(ModelTap::Status()) == "reading Model A (unverified model)", "status: " + ModelTap::Status());
    return true;
}
static bool CaseNoModelFile()
{ // kernels made from outside any model file while no file is loaded: cannot be told
    Prepare();
    Inst in; // dll = nullptr: made from this program's own code
    Shape s;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 5);
    PutTensor(a, s.tensorOffset, ten);
    // (Prepare loaded model file A; unload it so no model file is in the process)
    FreeLibrary(g_modA.h);
    Play(in, s, a, 8);
    Output o;
    Check(!GetOutput(o, 0), "no model file, no read");
    Check(SUCCEEDED(dev->GetDeviceRemovedReason()), "device healthy");
    return true;
}
static bool CaseOnlyModelFile()
{ // kernels made from outside the model file, even with exactly one loaded: not credited to it (they may be another
  // NVIDIA module's, DLSS SR or ray reconstruction)
    Prepare();
    Inst in;
    in.dll = nullptr;
    Shape s;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 5);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 8);
    Output o;
    Check(!GetOutput(o, 0), "nothing read for kernels of an unknown caller");
    Check(!LogHas("being the only model file loaded") && LogHas("could not be told"), "not told by being the only model file loaded; says why");
    return true;
}
static bool CaseOtherModuleKernels()
{ // the model file reads; another module's kernels (no model file frame on the stack) come in a two-kernel call: the
  // model's reader stays on
    Prepare();
    Inst in, other;
    in.dll = &g_modA;
    other.dll = nullptr;
    Shape s, p;
    p.pair = true;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 5);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 6);
    Output o;
    Check(GetOutput(o, 0), "the model file's reader works");
    const unsigned long long before = o.evaluation;
    Play(other, p, a, 6);
    Play(in, s, a, 6);
    Check(GetOutput(o, 0) && o.evaluation >= before + 5, "and keeps reading after the other module's launches (" + std::to_string(before) + " -> " + std::to_string(o.evaluation) + ")");
    Check(!LogHas("switched off") && !LogHas("several kernels"), "nothing switched off, no multi-kernel complaint");
    Check(std::string(ModelTap::Status()).find("reading") == 0, "status says reading: " + ModelTap::Status());
    return true;
}
static bool CaseViewHookRetry()
{ // the first try to hook view creation is refused (another thread's Detours transaction): no failure is counted while the
  // ranges cannot be known, a later capture installs it and reads resume; with the hook up an unknown range counts again
    Prepare();
    ModelTap::Testing::FailViewInstalls(1);
    Inst in;
    in.dll = &g_modA;
    Shape s;
    Allow(s);
    Arena a1 = MakeArena(); // the first capture: the try is refused
    Check(!ModelTap::Testing::ViewTrampolineSet(), "the first try did not hook");
    auto t1 = RandomTensor(s.ntok(), 5);
    PutTensor(a1, s.tensorOffset, t1);
    Play(in, s, a1, 12);
    Output o;
    Check(!GetOutput(o, 0), "no read without the ranges");
    Check(!LogHas("switched off") && !LogHas("does not lie inside"), "waiting is not a failure (no R_RANGE count, no switch-off)");
    Check(LogHas("trying again later"), "the log says it tries again");
    std::this_thread::sleep_for(std::chrono::milliseconds(2300)); // the spacing between tries
    Arena a2 = MakeArena();                                       // a later capture: the hook goes in
    Check(ModelTap::Testing::ViewTrampolineSet(), "a later capture hooks");
    auto t2 = RandomTensor(s.ntok(), 6);
    PutTensor(a2, s.tensorOffset, t2);
    Play(in, s, a2, 6);
    Check(GetOutput(o, 0) && CompareScores(0, t2, s.ntok(), s.cols, s.rows) < 1e-4, "reads resume, exact, from the second arena");
    // the first arena's range was never learned: with the hook up that is a failure again, five in a row switch off
    Play(in, s, a1, 8);
    Check(LogHas("switched off after 5 failures"), "with the hook up an unknown range counts and switches the reader off");
    return true;
}
static bool CaseCannotTell()
{ // kernels made from outside, two model files loaded: cannot tell, nothing read
    Prepare(true);
    Inst in;
    in.dll = nullptr;
    Shape s;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 5);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 8);
    Output o;
    Check(!GetOutput(o, 0), "no read");
    Check(LogHas("could not be told"), "says why");
    return true;
}
static bool CaseDestroyModule()
{ // a destroyed module's functions are forgotten: launches with their old handles are not model launches any more
    Prepare();
    Inst in;
    in.dll = &g_modA;
    Shape s;
    Allow(s);
    Arena a = MakeArena();
    auto ten = RandomTensor(s.ntok(), 5);
    PutTensor(a, s.tensorOffset, ten);
    Play(in, s, a, 5);
    Output o;
    GetOutput(o, 0);
    const unsigned long long before = o.evaluation;
    Check(before == 3, "3 reads of 5 before");
    // destroy each module through the tap's hook (what DlssNrNative::DestroyModule does)
    for (auto& kv : in.mods)
        ModelTap::OnDestroyModule(kv.second);
    // the old handles (still valid for NvAPI, as the test never destroyed them there) now count as foreign
    Play(in, s, a, 6);
    GetOutput(o, 0);
    Check(o.evaluation == before, "launches of forgotten functions read nothing (" + std::to_string(o.evaluation) + ")");
    return true;
}
static bool CaseWrapTwice()
{
    Prepare();
    void* again = ModelTap::WrapCaptureUav((void*) cap);
    Check(again == (void*) cap, "asking to wrap the tap's own hook returns it unchanged");
    Check(ModelTap::WrapCaptureUav(nullptr) == nullptr, "a null original stays null");
    return true;
}
static bool CaseOff()
{ // [DlssNr] ModelSkinMask off: nothing is hooked, created or read
    // (the case runs with the option off from the start; Prepare is not used: the tap must not have been asked for anything)
    Check(!ModelTap::Enabled(), "the tap is off");
    Check(ModelTap::WrapCaptureUav((void*) 0x1234) == (void*) 0x1234, "the NvAPI function is handed back unchanged");
    Inst in;
    Shape s;
    Arena a = MakeArena(40ull << 20, false);
    for (int i = 0; i < 6; i++)
    {
        RunEvaluation(in, s, a.va + s.tensorOffset);
        Flush();
    }
    Output o;
    Check(!GetOutput(o, 0), "no output");
    Check(std::string(ModelTap::Status()) == "off", "status says off");
    Check(TapTestStub::g_log.empty(), "nothing was logged");
    return true;
}

struct Case
{
    const char* name;
    bool (*fn)();
    bool needsHook = true; // the case calls the tap's capture hook, so it needs the QueryInterface wrapping
};
static const Case kCases[] = {
    { "exact_128x72", CaseExact128x72 },
    { "exact_168x96", CaseExact168x96 },
    { "exact_12x8_ragged", CaseExactRagged },
    { "shapes_full_and_reused", CaseShapes },
    { "barrier_slow_writer", CaseBarrier },
    { "view_hook_plain", CaseViewHookPlain },
    { "view_hook_chained", CaseViewHookChained },
    { "pending_stale", CasePendingStale },
    { "stale_range_unverified_fp16", CaseStaleRangeUnverified },
    { "stale_range_verified_stock", CaseStaleRangeVerified },
    { "view_hook_reenter", CaseViewReenter },
    { "view_hook_install_window", CaseViewInstallWindow },
    { "untested_kernel_set", CaseUntestedSet },
    { "untested_kernel_set_tried", CaseUntestedSetTried },
    { "neg_param_size", CaseNegParamSize },
    { "neg_pointer_outside", CaseNegOutside },
    { "neg_follower", CaseNegFollower },
    { "neg_small_network", CaseNegSmallNet },
    { "fp16_exact_model_a", CaseFp16ModelA },
    { "fp16_exact_model_b", CaseFp16ModelB },
    { "fp16_kernel_failure", CaseFp16KernelFailure },
    { "neg_grid_zero", CaseNegGrid },
    { "neg_grid_absurd", CaseNegGridAbsurd },
    { "neg_token_count", CaseNegTokens },
    { "neg_misaligned", CaseNegMisaligned },
    { "neg_unknown_names", CaseNegUnknownNames },
    { "neg_two_kernels_one_call", CaseNegPair },
    { "module_refused", CaseModuleRefused },
    { "second_slot_in_one_pass", CaseSecondSlot },
    { "multipass_alternating", CaseMultipass },
    { "small_network_in_turn", CaseSmallNetInTurn },
    { "recreate_cycles_pass_from_renderer", CaseRecreate },
    { "model_b_exact", CaseModelB },
    { "model_b_unlisted_placeholder", CaseModelBUnlisted },
    { "model_b_unlisted_tried", CaseModelBUnlistedTried },
    { "unknown_layout_tried", CaseUnknownLayoutTried },
    { "unlisted_wrong_launch", CaseUnlistedWrongLaunch },
    { "model_b_in_turn_with_main", CaseModelBInTurn },
    { "fault_in_the_tap", CaseFault },
    { "foreign_launches", CaseForeign },
    { "two_model_files", CaseTwoModels },
    { "second_model_file_alone", CaseSecondFileAlone },
    { "two_model_files_one_without_readout", CaseTwoModelsOneUnweighted },
    { "unweighted_file_tried", CaseUnweightedFileTried },
    { "no_model_file", CaseNoModelFile },
    { "unknown_caller_not_credited", CaseOnlyModelFile },
    { "other_module_kernels", CaseOtherModuleKernels },
    { "view_hook_retry", CaseViewHookRetry },
    { "two_files_cannot_tell", CaseCannotTell },
    { "destroy_module", CaseDestroyModule },
    { "wrap_twice", CaseWrapTwice },
    { "option_off", CaseOff },
};

static int RunOne(const std::string& name, bool verbose)
{
    const Case* c = nullptr;
    for (auto& k : kCases)
        if (name == k.name)
            c = &k;
    if (!c)
    {
        std::printf("no such case: %s\n", name.c_str());
        return 2;
    }
    TapTestStub::g_verbose = verbose;
    TapTestStub::g_skinMask = name != "option_off";
    // [DlssNr] ModelSkinMaskAnyModel: on, except in the cases that test the old rules (only listed models, stock weights)
    TapTestStub::g_anyModel = !(name == "untested_kernel_set" || name == "model_b_unlisted_placeholder" || name == "two_model_files_one_without_readout");
    std::printf("case %s\n", c->name);
    HMODULE nvapi = LoadLibraryA("nvapi64.dll");
    QI qi = nvapi ? (QI) GetProcAddress(nvapi, "nvapi_QueryInterface") : nullptr;
    ID3D12Debug* dbg = nullptr;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg))))
        dbg->EnableDebugLayer();
    else
        std::printf("  (the D3D12 debug layer is not installed: running without it)\n");
    if (!qi || FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev))))
    {
        std::printf("no nvapi64.dll or no D3D12 device: not run\n");
        return 3;
    }
    if (((int (*)()) qi(0x0150e828))() != 0)
    {
        std::printf("NvAPI_Initialize failed: not run\n");
        return 3;
    }
    cmod = (FnCreateModule) qi(0xad1a677d);
    cfn = (FnCreateFunction) qi(0xe2436e22);
    chain = (FnLaunch) qi(0x24973538);
    capOrig = (FnCapture) qi(0x6e5ea9db);
    dmod = (FnDestroyModule) qi(0x41c65285);
    if (!cmod || !cfn || !chain || !capOrig)
    {
        std::printf("NvAPI has no CUDA interop here: not run\n");
        return 3;
    }
    dev->QueryInterface(IID_PPV_ARGS(&iq));
    D3D12_COMMAND_QUEUE_DESC qd = {};
    dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al));
    dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al, nullptr, IID_PPV_ARGS(&cl));
    dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 64;
    dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_cpuHeap));
    g_up = MakeBuffer(4ull << 20 << 2, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    g_rb = MakeBuffer(4ull << 20, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    // the QueryInterface wrapping the model's wrapper does: the tap hands back its own hook for CaptureUAVInfo
    cap = (FnCapture) ModelTap::WrapCaptureUav((void*) capOrig);
    // The tap is given NvAPI's own functions, as DlssNrNative does; "module_refused" hands it a CreateCuModule that fails
    g_nv.createModule = (void*) cmod;
    g_nv.createFunction = (void*) cfn;
    g_nv.launch = (void*) chain;
    if (name == "module_refused")
        g_nv.createModule = (void*) &RefuseModule;
    if (name == "option_off")
        cap = capOrig;
    const bool ran = c->fn();
    (void) ran;
    const int dbgErrors = DebugErrors();
    Check(dbgErrors == 0, "no D3D12 debug layer error in the whole case");
    std::printf("case %s: %s\n", c->name, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}

int main(int argc, char** argv)
{
    char exe[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    g_exeDir = exe;
    g_exeDir = g_exeDir.substr(0, g_exeDir.find_last_of(BS));
    std::string one;
    bool verbose = false;
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a.rfind("case=", 0) == 0)
            one = a.substr(5);
        else if (a == "verbose=1")
            verbose = true;
    }
    if (!one.empty())
        return RunOne(one, verbose);
    // every case in a process of its own
    int pass = 0, fail = 0, notRun = 0;
    std::vector<std::string> failed;
    for (auto& c : kCases)
    {
        std::string cmd = std::string("\"") + exe + "\" case=" + c.name + (verbose ? " verbose=1" : "");
        STARTUPINFOA si = { sizeof si };
        PROCESS_INFORMATION pi = {};
        std::vector<char> cmdl(cmd.begin(), cmd.end());
        cmdl.push_back(0);
        if (!CreateProcessA(nullptr, cmdl.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi))
        {
            std::printf("cannot start %s\n", c.name);
            ++fail;
            continue;
        }
        WaitForSingleObject(pi.hProcess, 180000);
        DWORD code = 99;
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        if (code == 0)
            ++pass;
        else if (code == 3)
            ++notRun;
        else
        {
            ++fail;
            failed.push_back(std::string(c.name) + " (exit " + std::to_string(code) + ")");
        }
    }
    std::printf("\nmodel_tap_glue_gpu: %d cases pass, %d fail, %d not run\n", pass, fail, notRun);
    for (auto& f : failed)
        std::printf("  FAILED: %s\n", f.c_str());
    return fail ? 1 : (notRun ? 3 : 0);
}
#endif
