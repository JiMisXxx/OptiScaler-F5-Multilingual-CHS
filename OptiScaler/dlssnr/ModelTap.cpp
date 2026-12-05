#include "pch.h"
#include "ModelTap.h"
#include "ModelTapCore.h"
#include "ModelTapRecKey.h"
#include "ModelTapData.h"
#include "ModelTapKernel.h"

#include <d3d12.h>
#include <detours/detours.h>
#include <psapi.h>
#include <wrl/client.h>

#include <atomic>
#include <cwctype>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ModelTap
{
namespace
{
// ---- NvAPI as the model's wrapper holds it (public prototypes, nvapi.h) ----
using Handle = void*;
struct Dim3
{
    unsigned x, y, z;
};
struct LaunchParams
{
    Handle fn;
    Dim3 grid, block;
    unsigned smem;
    const void* params;
    unsigned paramSize;
};
struct UavInfo
{
    unsigned version, surfaceHandle;
    unsigned long long va, size, flags;
};
using CreateModuleFn = int(__cdecl*)(ID3D12Device*, const void*, unsigned, Handle*);
using CreateFunctionFn = int(__cdecl*)(ID3D12Device*, Handle, const char*, Handle*);
using LaunchFn = int(__cdecl*)(ID3D12GraphicsCommandList*, const LaunchParams*, unsigned);
using CaptureFn = int(__cdecl*)(ID3D12Device*, UavInfo*);

// our readout kernel's parameter block (ModelTapKernel.h)
#pragma pack(push, 1)
struct ReadParams
{
    unsigned long long src, dst;
    unsigned ntok, nfrag;
    float bias, gain;
    float w[256];
};
#pragma pack(pop)
static_assert(sizeof(ReadParams) == 1056, "readout kernel parameter block");

constexpr int kMaxMods = Tracker::kMaxMods;
constexpr int kMaxOwn = 4;
constexpr unsigned long long kBigBuffer = 32ull << 20; // a buffer this size is the model's arena

std::atomic<int> g_state { 0 }; // 0 config not read, 1 off, 2 on
std::atomic<bool> g_dead { false };
HMODULE g_self = nullptr;

struct ModInfo
{
    HMODULE h = nullptr;
    std::wstring path;
    std::string id = "unknown model file";
    std::atomic<int> weights { 0 }; // 0 not looked up, 1 the readout belongs to this file, -1 it does not
    bool told = false;
};

struct Own
{
    Microsoft::WRL::ComPtr<ID3D12Device> dev;
    Microsoft::WRL::ComPtr<ID3D12Resource> scores;
    unsigned long long va = 0;
    Handle module = nullptr, fn = nullptr;
    int state = 0; // 0 not made, 1 ready, -1 failed
    unsigned cols = 0, rows = 0;
    unsigned long long evaluation = 0;
};

bool IsModelName(const wchar_t* path)
{
    const wchar_t* b = wcsrchr(path, L'\\');
    b = b ? b + 1 : path;
    wchar_t low[32] = {};
    for (int i = 0; i < 31 && b[i]; i++)
        low[i] = (wchar_t) towlower(b[i]);
    return !wcsncmp(low, L"nvngx_dlssnr", 12);
}

// Scans a mapped model file for the readout's weight records. Raw pointers only: a read error in a mapped file is an
// exception.
int ScanGuarded(const unsigned char* base, unsigned long long size, const RecEntry* recs, int n)
{
    __try
    {
        return RecScan(base, size, recs, n);
    }
    __except (EXCEPTION_EXECUTE_HANDLER)
    {
        return -2;
    }
}

class Impl final : public Host
{
  public:
    Impl() : tracker_(this, ModelTapData::kStageBlocks)
    {
        for (int k = 0; k < 256; k++)
            weightsBuffer_[k] = ModelTapData::kWeights[LogicalOf(k)];
        for (const auto& r : ModelTapData::kRecords)
            records_.push_back({ r.length, r.prefix, r.full });
        HMODULE self = nullptr;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(&IsModelName), &self))
            g_self = self;
    }

    // ---- Host (called by the tracker, lock held) ----
    bool Readable(const void* p, size_t n) override
    {
        MEMORY_BASIC_INFORMATION mi;
        if (!p || !VirtualQuery(p, &mi, sizeof mi))
            return false;
        if (mi.State != MEM_COMMIT || (mi.Protect & (PAGE_NOACCESS | PAGE_GUARD)))
            return false;
        return (const char*) p + n <= (const char*) mi.BaseAddress + mi.RegionSize;
    }
    bool InKnownRange(unsigned long long p, unsigned long long size) override
    {
        for (auto& r : ranges_)
            if (p >= r.first && size <= r.second && p - r.first <= r.second - size)
                return true;
        return false;
    }
    int Weights(int mod) override { return mods_[mod].weights.load(); }
    bool OwnReady() override { return OwnFor(curList_) != nullptr; }
    unsigned long long NowMs() override { return GetTickCount64(); }
    void Log(const char* line) override { LOG_INFO("[ModelTap] {}", line); }
    const char* ModId(int mod) override { return mods_[mod].id.c_str(); }

    std::recursive_mutex lock;

    // ---- model files ----
    int ModIndex(HMODULE m, const wchar_t* path, const char* how)
    {
        int idx = 0;
        bool added = false;
        for (int i = 1; i < modN_; i++)
            if (mods_[i].h == m)
            {
                idx = i;
                break;
            }
        if (!idx && modN_ < kMaxMods)
        {
            idx = modN_++;
            mods_[idx].h = m;
            mods_[idx].path = path;
            char id[MAX_PATH * 2] = {};
            WideCharToMultiByte(CP_UTF8, 0, path, -1, id, (int) sizeof id - 1, nullptr, nullptr);
            mods_[idx].id = id;
            added = true;
        }
        if (idx && how && !mods_[idx].told)
        {
            mods_[idx].told = true;
            LOG_INFO("[ModelTap] model file {} makes kernels (told by {})", mods_[idx].id, how);
        }
        if (added)
            StartResolve(idx);
        return idx;
    }
    int IdentifyCaller()
    {
        void* fr[48];
        const USHORT n = RtlCaptureStackBackTrace(0, 48, fr, nullptr);
        for (USHORT i = 0; i < n; i++)
        {
            HMODULE m = nullptr;
            wchar_t p[MAX_PATH];
            if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                    (LPCWSTR) fr[i], &m) ||
                !m || m == g_self)
                continue;
            if (GetModuleFileNameW(m, p, MAX_PATH) && IsModelName(p))
                return ModIndex(m, p, "the call stack");
        }
        // no frame of a model file on the stack: if exactly one is loaded, it is that one
        HMODULE mods[1024];
        DWORD need = 0;
        HMODULE only = nullptr;
        int count = 0;
        wchar_t op[MAX_PATH] = {};
        if (K32EnumProcessModules(GetCurrentProcess(), mods, sizeof mods, &need))
            for (DWORD i = 0; i < need / sizeof(HMODULE) && i < 1024; i++)
            {
                wchar_t p[MAX_PATH];
                if (GetModuleFileNameW(mods[i], p, MAX_PATH) && IsModelName(p))
                {
                    ++count;
                    only = mods[i];
                    wcscpy_s(op, p);
                }
            }
        if (count == 1)
            return ModIndex(only, op, "being the only model file loaded");
        return 0;
    }

    // The model file is looked up on a thread of its own: the scan reads a ~290 MB file (about half a second) and must
    // never hold up a game thread. Until it is done the tap only watches.
    void StartResolve(int idx)
    {
        const std::wstring path = mods_[idx].path;
        const std::string id = mods_[idx].id;
        try
        {
            std::thread(
                [this, idx, path, id]()
                {
                    const int r = Resolve(path);
                    mods_[idx].weights.store(r == 1 ? 1 : -1);
                    if (r == 1)
                        LOG_INFO("[ModelTap] model file {}: the readout belongs to it (all {} weight records found)",
                                 id, records_.size());
                    else
                        LOG_INFO("[ModelTap] model file {}: no readout for it ({}): its evaluations are skipped", id,
                                 r == 0 ? "weight records not all found" : "file could not be read");
                })
                .detach();
        }
        catch (...)
        {
            mods_[idx].weights.store(-1);
            LOG_INFO("[ModelTap] model file {}: could not start the file check: the tap stays off for it", id);
        }
    }
    // 1 = every listed record found, 0 = not all, -1 = file not readable
    int Resolve(const std::wstring& path)
    {
        HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                               FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE)
            return -1;
        LARGE_INTEGER sz = {};
        GetFileSizeEx(h, &sz);
        HANDLE m = sz.QuadPart ? CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
        const unsigned char* base = m ? (const unsigned char*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
        int got = -1;
        if (base)
        {
            got = ScanGuarded(base, (unsigned long long) sz.QuadPart, records_.data(), (int) records_.size());
            UnmapViewOfFile(base);
        }
        if (m)
            CloseHandle(m);
        CloseHandle(h);
        if (got < 0)
            return -1;
        return got == (int) records_.size() ? 1 : 0;
    }

    // ---- kernels ----
    void CreateFunctionDone(void* device, const char* name, Handle h)
    {
        (void) device;
        if (!name || !Readable(name, 4))
            return;
        FnInfo fi = Classify(name);
        if (!fi.cc)
            return;
        fi.mod = (unsigned char) IdentifyCaller();
        const bool known = fn_.count(h) != 0;
        fn_[h] = fi;
        if (fn_.size() > 4096)
            fn_.clear();
        if (fi.kind == Kind::Writer && !known)
        {
            ++epoch_;
            LOG_INFO("[ModelTap] model file {} made its kernels ({})", mods_[fi.mod].id, name);
        }
        if (fi.kind == Kind::Writer && !fi.mod)
            tracker_.Note(R_UNKNOWNMOD);
    }
    void DestroyFunction(Handle h) { fn_.erase(h); }

    // ---- buffer ranges (what the model asked CaptureUAVInfo for) ----
    void CaptureDone(ID3D12Device* dev, UavInfo* p, int r)
    {
        if (r != 0 || !p || !dev || !Readable(dev, sizeof(void*)))
            return;
        if (!uavHookTried_)
        {
            uavHookTried_ = true;
            void** vt = *(void***) dev;
            if (Readable(vt, 20 * sizeof(void*)))
            { // ID3D12Device::CreateUnorderedAccessView is slot 19; the driver fills the caller's struct when the next
              // view is made
                PVOID target = vt[19];
                DetourTransactionBegin();
                DetourUpdateThread(GetCurrentThread());
                const LONG a = DetourAttach(&target, (PVOID) HkCreateUav);
                if (a == NO_ERROR && DetourTransactionCommit() == NO_ERROR)
                {
                    origCreateUav_ = (CreateUavFn) target;
                    uavHooked_ = true;
                    LOG_INFO("[ModelTap] watching unordered access view creation (for the model's buffer ranges)");
                }
                else
                    DetourTransactionAbort();
            }
            if (!uavHooked_)
                LOG_WARN("[ModelTap] could not watch view creation: the model's buffer ranges stay unknown, so the "
                         "reader will not run");
        }
        if (!uavHooked_ || pending_.size() >= 16)
            return;
        pending_.push_back({ p, GetCurrentThreadId() });
    }
    void UavCreated()
    {
        const DWORD tid = GetCurrentThreadId();
        UavInfo* p = nullptr;
        for (size_t i = 0; i < pending_.size(); i++)
            if (pending_[i].second == tid)
            { // the call that asked is on this thread, and its struct is filled by the view that follows it
                p = pending_[i].first;
                pending_.erase(pending_.begin() + i);
                break;
            }
        if (!p || !Readable(p, 24) || !p->va || !p->size || p->size > (64ull << 30))
            return;
        bool have = false;
        for (auto& r : ranges_)
            if (r.first == p->va)
            {
                r.second = p->size;
                have = true;
            }
        if (!have)
        {
            if (ranges_.size() >= 512)
                ranges_.erase(ranges_.begin());
            ranges_.push_back({ p->va, p->size });
        }
        if (!have && p->size >= kBigBuffer)
            ++epoch_; // a new big buffer = the model was (re)created or resized
    }

    // ---- our own objects, one set per device, made between evaluations ----
    Own* OwnFor(ID3D12GraphicsCommandList* list)
    {
        if (!list || !Readable(list, sizeof(void*)))
            return nullptr;
        Microsoft::WRL::ComPtr<ID3D12Device> dev;
        if (FAILED(list->GetDevice(IID_PPV_ARGS(&dev))) || !dev)
            return nullptr;
        for (auto& o : own_)
            if (o.dev.Get() == dev.Get())
                return o.state == 1 ? &o : nullptr;
        return nullptr;
    }
    void SetupOwn(ID3D12GraphicsCommandList* list, const NvApi& api)
    {
        Microsoft::WRL::ComPtr<ID3D12Device> dev;
        if (!Readable(list, sizeof(void*)) || FAILED(list->GetDevice(IID_PPV_ARGS(&dev))) || !dev)
        {
            tracker_.Note(R_NODEVICE);
            return;
        }
        Own* o = nullptr;
        for (auto& x : own_)
            if (x.dev.Get() == dev.Get())
                return; // made (or failed) before
        for (auto& x : own_)
            if (!x.dev)
            {
                o = &x;
                break;
            }
        if (!o)
            return;   // more devices than the tap serves: nothing to do for this one
        o->dev = dev; // kept (and never released) until process exit
        o->state = -1;
        D3D12_RESOURCE_DESC d = {};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = (UINT64) Tracker::kMaxTokens * 4;
        d.Height = 1;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.SampleDesc.Count = 1;
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        const HRESULT hr = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON,
                                                        nullptr, IID_PPV_ARGS(&o->scores));
        if (FAILED(hr) || !o->scores)
        {
            char t[32];
            snprintf(t, sizeof t, "0x%08x", (unsigned) hr);
            tracker_.Note(R_BUFFERS, t);
            return;
        }
        o->va = o->scores->GetGPUVirtualAddress();
        if (!o->va)
        {
            tracker_.Note(R_BUFFERS, "no address");
            return;
        }
        // our kernel: PTX text, assembled by the driver for whatever GPU this is
        std::string ptx;
        for (unsigned i = 0; i < ModelTapKernel::kPtxPieceCount; i++)
            ptx += ModelTapKernel::kPtxPieces[i];
        auto createModule = (CreateModuleFn) api.createModule;
        auto createFunction = (CreateFunctionFn) api.createFunction;
        const int r1 = createModule ? createModule(dev.Get(), ptx.data(), (unsigned) ptx.size(), &o->module) : -999;
        const int r2 =
            (r1 == 0 && createFunction) ? createFunction(dev.Get(), o->module, "model_tap_read", &o->fn) : -999;
        if (r1 != 0 || r2 != 0 || !o->fn)
        {
            char t[64];
            snprintf(t, sizeof t, "module %d, function %d", r1, r2);
            tracker_.Note(R_MODULE, t);
            return;
        }
        o->state = 1;
        LOG_INFO("[ModelTap] ready: our kernel and score buffer exist (scores at 0x{:X})", o->va);
    }

    // ---- one launch call of the model ----
    void Launched(const NvApi& api, ID3D12GraphicsCommandList* list, const LaunchParams* k, unsigned n)
    {
        std::lock_guard<std::recursive_mutex> g(lock);
        if (!k || !n)
            return;
        auto it = fn_.find(k[0].fn);
        if (it == fn_.end() || !it->second.cc)
            return; // not one of the model's kernels
        const FnInfo fi = it->second;
        if (n != 1)
        {
            tracker_.NoteMulti(fi.mod);
            return;
        }
        curList_ = list;
        Launch l;
        l.fn = (unsigned long long) (uintptr_t) k[0].fn;
        l.gx = k[0].grid.x;
        l.gy = k[0].grid.y;
        l.gz = k[0].grid.z;
        l.params = k[0].params;
        l.paramSize = k[0].paramSize;
        Action act;
        tracker_.OnLaunch(list, l, fi, epoch_, act);
        if (fi.kind == Kind::Post && mods_[fi.mod].weights.load() == 1 && !tracker_.Disabled(fi.mod))
            SetupOwn(list, api); // one-off, between evaluations
        if (act.read)
            Read(api, list, act);
    }
    void Read(const NvApi& api, ID3D12GraphicsCommandList* list, const Action& act)
    {
        Own* o = OwnFor(list);
        if (!o)
        {
            tracker_.ReadRefused(list, act, R_DEVICE);
            return;
        }
        auto launch = (LaunchFn) api.launch;
        void** vt = *(void***) list;
        if (!launch || !Readable(vt, 64 * sizeof(void*)))
        {
            tracker_.ReadRefused(list, act, R_BARRIER);
            return;
        }
        // The model's kernels hand work to each other through flags of their own, not through D3D12 barriers, so a
        // launch right behind the writer can start before the writer's last windows are written. A UAV barrier on the
        // game's list makes our read wait for them.
        D3D12_RESOURCE_BARRIER bar = {};
        bar.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        list->ResourceBarrier(1, &bar);
        ReadParams p = {};
        p.src = act.src;
        p.dst = o->va;
        p.ntok = act.ntok;
        p.nfrag = act.ntok / 32;
        p.bias = ModelTapData::kBias;
        p.gain = ModelTapData::kGain;
        memcpy(p.w, weightsBuffer_, sizeof p.w);
        LaunchParams k = { o->fn, { (act.ntok + 127) / 128, 1, 1 }, { 128, 1, 1 }, 0, &p, (unsigned) sizeof p };
        const int r = launch(list, &k, 1); // the original call: our own hook never sees it
        tracker_.ReadResult(list, act, r);
        if (r == 0)
        {
            o->cols = act.cols;
            o->rows = act.rows;
            ++o->evaluation;
        }
    }

    bool GetOut(ModelTap::Output& out)
    {
        std::lock_guard<std::recursive_mutex> g(lock);
        const Own* best = nullptr;
        for (auto& o : own_)
            if (o.state == 1 && o.evaluation && (!best || o.evaluation > best->evaluation))
                best = &o;
        if (!best)
            return false;
        out.device = best->dev.Get();
        out.scores = best->scores.Get();
        out.gpuAddress = best->va;
        out.cols = best->cols;
        out.rows = best->rows;
        out.evaluation = best->evaluation;
        return true;
    }
    const char* StatusText()
    {
        std::lock_guard<std::recursive_mutex> g(lock);
        if (g_dead.load())
            return "off after a fault (see log)";
        bool reading = false, any = false;
        for (auto& o : own_)
        {
            any |= o.state != 0;
            reading |= o.state == 1 && o.evaluation != 0;
        }
        if (reading)
            return "reading";
        return any ? "ready, not reading yet (see log)" : "waiting for the model";
    }

    // hooks ---------------------------------------------------------------
    using CreateUavFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*,
                                                 const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
    static void STDMETHODCALLTYPE HkCreateUav(ID3D12Device* d, ID3D12Resource* r,
                                              const D3D12_UNORDERED_ACCESS_VIEW_DESC* v, D3D12_CPU_DESCRIPTOR_HANDLE h);
    CreateUavFn origCreateUav_ = nullptr;
    CaptureFn origCapture = nullptr;
    unsigned epoch_ = 1;
    void UavCreatedLocked()
    {
        std::lock_guard<std::recursive_mutex> g(lock);
        if (!pending_.empty())
            UavCreated();
    }
    void CaptureLocked(ID3D12Device* dev, UavInfo* p, int r)
    {
        std::lock_guard<std::recursive_mutex> g(lock);
        CaptureDone(dev, p, r);
    }
    void CreateFunctionLocked(void* device, const char* name, Handle h)
    {
        std::lock_guard<std::recursive_mutex> g(lock);
        CreateFunctionDone(device, name, h);
    }

  private:
    Tracker tracker_;
    ModInfo mods_[kMaxMods];
    int modN_ = 1; // index 0 = unknown model file, never has a readout
    std::unordered_map<Handle, FnInfo> fn_;
    std::vector<std::pair<unsigned long long, unsigned long long>> ranges_;
    std::vector<std::pair<UavInfo*, DWORD>> pending_;
    bool uavHookTried_ = false, uavHooked_ = false;
    Own own_[kMaxOwn];
    std::vector<RecEntry> records_;
    float weightsBuffer_[256] = {};
    ID3D12GraphicsCommandList* curList_ = nullptr;

  public:
    Tracker& tracker() { return tracker_; }
};

Impl& Get()
{
    static Impl* impl = new Impl; // process lifetime: GPU objects are left to the process exit
    return *impl;
}

void STDMETHODCALLTYPE Impl::HkCreateUav(ID3D12Device* d, ID3D12Resource* r, const D3D12_UNORDERED_ACCESS_VIEW_DESC* v,
                                         D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    Impl& s = Get();
    s.origCreateUav_(d, r, v, h);
    if (!Enabled())
        return;
    __try
    {
        s.UavCreatedLocked();
    }
    __except (EXCEPTION_EXECUTE_HANDLER)
    {
        g_dead = true;
    }
}

int __cdecl HkCaptureUav(ID3D12Device* dev, UavInfo* p)
{
    Impl& s = Get();
    const int r = s.origCapture(dev, p);
    if (Enabled())
    {
        __try
        {
            s.CaptureLocked(dev, p, r);
        }
        __except (EXCEPTION_EXECUTE_HANDLER)
        {
            g_dead = true;
        }
    }
    return r;
}

void CreateFunctionGuarded(Impl& s, void* device, const char* name, void* function)
{
    __try
    {
        s.CreateFunctionLocked(device, name, function);
    }
    __except (EXCEPTION_EXECUTE_HANDLER)
    {
        g_dead = true;
    }
}

void LaunchGuarded(Impl& s, const NvApi& api, ID3D12GraphicsCommandList* list, const LaunchParams* k, unsigned n)
{
    __try
    {
        s.Launched(api, list, k, n);
    }
    __except (EXCEPTION_EXECUTE_HANDLER)
    { // a fault in the tap ends its activity for this process; the model was not touched
        g_dead = true;
        LOG_ERROR("[ModelTap] a fault inside the tap's own code: it is off for the rest of this run");
    }
}
} // namespace

bool Enabled()
{
    int s = g_state.load(std::memory_order_relaxed);
    if (!s)
    {
        s = Config::Instance()->DlssNrModelSkinMask.value_or_default() ? 2 : 1;
        g_state.store(s);
        if (s == 2)
            LOG_INFO("[ModelTap] ModelSkinMask is on (Direct3D 12 only): the tap watches the model's launches");
    }
    return s == 2 && !g_dead.load(std::memory_order_relaxed);
}

void* WrapCaptureUav(void* original)
{
    if (!original || !Enabled())
        return original;
    Impl& s = Get();
    s.origCapture = (CaptureFn) original;
    return (void*) &HkCaptureUav;
}

void OnCreateFunction(const NvApi& api, void* device, const char* name, void* function)
{
    (void) api;
    if (!Enabled() || !function)
        return;
    CreateFunctionGuarded(Get(), device, name, function);
}

void OnDestroyFunction(void* function)
{
    if (!Enabled())
        return;
    Impl& s = Get();
    std::lock_guard<std::recursive_mutex> g(s.lock);
    s.DestroyFunction(function);
}

void OnLaunch(const NvApi& api, ID3D12GraphicsCommandList* list, const void* launches, unsigned count)
{
    if (!Enabled())
        return;
    LaunchGuarded(Get(), api, list, (const LaunchParams*) launches, count);
}

void NoteUnsupportedApi(const char* api)
{
    static std::atomic<bool> said { false };
    if (Enabled() && !said.exchange(true))
        LOG_INFO("[ModelTap] ModelSkinMask is on, but the tap works on Direct3D 12 only ({} is running): nothing to do",
                 api);
}

bool GetOutput(Output& out)
{
    if (!Enabled())
        return false;
    return Get().GetOut(out);
}

const char* Status()
{
    if (!Enabled())
        return g_state.load() == 2 ? "off after a fault (see log)" : "off";
    return Get().StatusText();
}
} // namespace ModelTap
