#include "pch.h"
#include "ModelTap.h"
#include "ModelTapCore.h"
#include "ModelTapRecKey.h"
#include "ModelTapData.h"
#include "ModelTapDataB.h"
#include "ModelTapProfiles.h"
#include "ModelTapKernel.h"

#include <State.h>

#include <d3d12.h>
#include <detours/detours.h>
#include <psapi.h>
#include <wrl/client.h>

#include <atomic>
#include <cwctype>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// How this file keeps the tap from ever hurting the game:
//  - Every entry point returns at once when the tap is off, and when nothing of the model has been seen yet.
//  - What the tap does with game memory (reading kernel names, parameter blocks, the structs the model hands to
//    NvAPI) and with its own tables runs in a guarded call (CallGuarded: structured exception handling). A fault there
//    switches the tap off for the rest of the run, and whatever lock the faulting thread held is handed back (the
//    project builds with /EHsc, so no destructor runs on the way out of a fault).
//  - Driver calls (the original launch, the barrier, resource and module creation, the view hook install) are never
//    inside a guarded call and never inside the tap's lock.
//  - A C++ exception is caught at every entry point as well.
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
using CreateUavFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, ID3D12Resource*,
                                             const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);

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
static_assert(Tracker::kPasses == kPasses, "pass count");

constexpr int kMaxMods = Tracker::kMaxMods;
constexpr int kMaxOwn = 4;
constexpr int kPass = Tracker::kPasses;
constexpr unsigned long long kBigBuffer = 32ull << 20; // a buffer this size is the model's arena
constexpr unsigned kPendingMs = 2000;                  // how long a capture waits for the view that fills it
constexpr size_t kPendingMax = 16;

std::atomic<int> g_state { 0 }; // 0 config not read, 1 off, 2 on
std::atomic<bool> g_dead { false };
std::atomic<long long> g_modelLaunches { 0 }; // launches of the model's kernels seen (for the idle line)
HMODULE g_self = nullptr;
#ifdef MODEL_TAP_TESTING
std::atomic<bool> g_testFault { false };
#endif

// ---- a lock that can be handed back after a fault ----
class TapLock
{
  public:
    TapLock() { InitializeCriticalSection(&cs_); }
    void Lock()
    {
        EnterCriticalSection(&cs_);
        owner_.store(GetCurrentThreadId());
        ++depth_;
    }
    void Unlock()
    {
        if (depth_ <= 0)
            return;
        if (--depth_ == 0)
            owner_.store(0);
        LeaveCriticalSection(&cs_);
    }
#ifdef MODEL_TAP_TESTING
    bool TryLock()
    {
        if (!TryEnterCriticalSection(&cs_))
            return false;
        LeaveCriticalSection(&cs_);
        return true;
    }
#endif
    // After a fault: leave every level this thread still holds (no destructor ran on the way out)
    void ReleaseHeld()
    {
        if (owner_.load() != GetCurrentThreadId())
            return;
        int d = depth_;
        depth_ = 0;
        owner_.store(0);
        while (d-- > 0)
            LeaveCriticalSection(&cs_);
    }

  private:
    CRITICAL_SECTION cs_;
    std::atomic<DWORD> owner_ { 0 };
    int depth_ = 0;
};
struct LockGuard
{
    TapLock& l;
    explicit LockGuard(TapLock& x) : l(x) { l.Lock(); }
    ~LockGuard() { l.Unlock(); }
};

// ---- guarded reads of the game's memory (no C++ objects in these functions) ----
bool SafeCopy(void* dst, const void* src, size_t n)
{
    __try
    {
        memcpy(dst, src, n);
        return true;
    }
    __except (EXCEPTION_EXECUTE_HANDLER)
    {
        return false;
    }
}
// Copies a NUL-terminated string of the game's (false when it cannot be read or does not fit)
bool SafeCString(char* dst, size_t cap, const char* src)
{
    __try
    {
        for (size_t i = 0; i < cap; i++)
        {
            dst[i] = src[i];
            if (!src[i])
                return true;
        }
        return false;
    }
    __except (EXCEPTION_EXECUTE_HANDLER)
    {
        return false;
    }
}
// Runs one step of the tap's own logic. False when it faulted (the caller then calls Fault()).
bool CallGuarded(void (*f)(void*), void* ctx)
{
    __try
    {
        f(ctx);
        return true;
    }
    __except (EXCEPTION_EXECUTE_HANDLER)
    {
        return false;
    }
}

bool IsModelName(const wchar_t* path)
{
    const wchar_t* b = wcsrchr(path, L'\\');
    b = b ? b + 1 : path;
    wchar_t low[32] = {};
    for (int i = 0; i < 31 && b[i]; i++)
        low[i] = (wchar_t) towlower(b[i]);
    return !wcsncmp(low, L"nvngx_dlssnr", 12);
}

struct ModInfo
{
    HMODULE h = nullptr;
    std::wstring path;
    std::string id = "unknown model file";
    std::string name = "unknown model file"; // the file name without the folder, for lines that must stay short
    std::atomic<int> weights { 0 };          // 0 not looked up, 1 the readout belongs to this file, -1 it does not
    bool told = false;
};

struct Own
{
    Microsoft::WRL::ComPtr<ID3D12Device> dev;
    Microsoft::WRL::ComPtr<ID3D12Resource> scores[kPass];
    unsigned long long va[kPass] = {};
    Handle module = nullptr, fn = nullptr, fn16 = nullptr; // fn16: the same readout for plain fp16 tensors
    int state = 0;                                         // 0 free, 1 ready, 2 being made, -1 failed
    unsigned cols[kPass] = {}, rows[kPass] = {};
    unsigned long long evaluation[kPass] = {};
    // what the latest read of each pass was made of (ModelTap::Output)
    bool verified[kPass] = {};
    int net[kPass] = { -1, -1, -1 }, elem[kPass] = { 1, 1, 1 };
    unsigned long long key[kPass] = {};
};

struct FnRec
{
    FnInfo fi;
    Handle module = nullptr;
};

// what the analysis of one launch call decided; the driver calls it asks for happen after, outside every guard
struct Plan
{
    int setup = -1; // index of an Own to make
    bool read = false;
    int ownIndex = -1;
    Action act;
    Handle fn = nullptr;
    unsigned long long dst = 0;
};

class Impl;
Impl& Get();
void Fault();
void Dead(const char* why);

void STDMETHODCALLTYPE HkCreateUav(ID3D12Device* d, ID3D12Resource* r, ID3D12Resource* c,
                                   const D3D12_UNORDERED_ACCESS_VIEW_DESC* v, D3D12_CPU_DESCRIPTOR_HANDLE h);
int __cdecl HkCaptureUav(ID3D12Device* dev, UavInfo* p);

thread_local bool tl_inCreateUav = false;
#ifdef MODEL_TAP_TESTING
void (*g_installProbe)(void*) = nullptr;
std::atomic<int> g_failInstalls { 0 };
std::atomic<bool> g_failFp16 { false };
#endif

class Impl final : public Host
{
  public:
    Impl() : tracker_(this, ProfileForNet(0)->stageBlocks, 5, 2, (int) ProfileForNet(1)->stageBlocks)
    {
        tracker_.TryAnyModel(Config::Instance()->DlssNrModelSkinMaskAnyModel.value_or_default());
        // the readout of each network and storage, in the kernel's buffer channel order
        for (int net = 0; net < 2; net++)
            for (int elem = 1; elem <= 2; elem++)
                for (int k = 0; k < 256; k++)
                    weightsBuffer_[net][elem - 1][k] = ReadoutFor(net, elem).weights[LogicalOf(k)];
        for (const auto& r : ModelTapData::kRecords)
            records_.push_back({ r.length, r.prefix, r.full });
        HMODULE self = nullptr;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(&IsModelName), &self))
            g_self = self;
    }

    // ---- Host (called by the tracker, lock held) ----
    bool Copy(void* dst, const void* src, size_t n) override { return src && SafeCopy(dst, src, n); }
    bool ViewHookUp() override { return uavHooked_.load(); }
    bool InKnownRange(unsigned long long p, unsigned long long size, bool newestOnly) override
    {
        if (newestOnly)
        { // ranges_ is ordered oldest to newest (a view made again moves its range to the end): only the newest range
          // that holds the pointer decides, because a freed buffer's range stays in the list and a new smaller arena
          // may sit inside it
            for (auto r = ranges_.rbegin(); r != ranges_.rend(); ++r)
                if (p >= r->first && p - r->first < r->second)
                    return size <= r->second && p - r->first <= r->second - size;
            return false;
        }
        for (auto& r : ranges_)
            if (p >= r.first && size <= r.second && p - r.first <= r.second - size)
                return true;
        return false;
    }
    int Weights(int mod) override { return mods_[mod].weights.load(); }
    bool OwnReady() override { return FindOwn(curDev_) >= 0; }
    unsigned long long NowMs() override { return GetTickCount64(); }
    void Log(const char* line) override { LOG_INFO("[ModelTap] {}", line); }
    const char* ModId(int mod) override { return mods_[mod].id.c_str(); }
    const char* ModName(int mod) override { return mods_[mod].name.c_str(); }

    TapLock lock;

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
            const size_t cut = mods_[idx].id.find_last_of("\\/");
            mods_[idx].name =
                (cut == std::string::npos ? mods_[idx].id : mods_[idx].id.substr(cut + 1)) + "#" + std::to_string(idx);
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
        // No frame of a model file on the stack: another module's kernels (DLSS SR, ray reconstruction, ...) are not
        // the model's, so the caller is unknown (module 0, nothing of ours runs for it). Only when the stack walk
        // itself gave nothing (n == 0) is the one model file loaded, if there is exactly one, taken as the caller.
        if (n != 0)
            return 0;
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
        const std::vector<RecEntry> recs = records_;
        try
        {
            std::thread(
                [this, idx, path, id, recs]()
                {
                    const int r = Resolve(path, recs);
                    mods_[idx].weights.store(r == 1 ? 1 : -1);
                    if (State::Instance().isShuttingDown)
                        return; // the log may already be gone
                    if (r == 1)
                        LOG_INFO("[ModelTap] model file {}: the readout belongs to it (all {} weight records found)",
                                 id, recs.size());
                    else if (tracker_.TriesAnyModel())
                        LOG_INFO("[ModelTap] model file {}: not the stock weights ({}): its evaluations are tried "
                                 "all the same and tagged unverified model",
                                 id, r == 0 ? "weight records not all found" : "file could not be read");
                    else
                        LOG_INFO("[ModelTap] model file {}: no readout for it ({}): its evaluations are skipped", id,
                                 r == 0 ? "weight records not all found" : "file could not be read");
                })
                .detach();
        }
        catch (...)
        {
            mods_[idx].weights.store(-1);
            LOG_INFO("[ModelTap] model file {}: could not start the file check: {}", id,
                     tracker_.TriesAnyModel() ? "its evaluations are tried, tagged unverified model"
                                              : "the tap stays off for it");
        }
    }
    // 1 = every listed record found, 0 = not all, -1 = file not readable. Plain ReadFile in pieces: a read error is a
    // return value, not a fault in a mapped view.
    static int Resolve(const std::wstring& path, const std::vector<RecEntry>& recs)
    {
        HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                               FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE)
            return -1;
        RecScanner sc(recs.data(), (int) recs.size());
        std::vector<unsigned char> buf(4u << 20);
        unsigned long long total = 0;
        bool readOk = true;
        while (!sc.Done())
        {
            DWORD got = 0;
            if (!ReadFile(h, buf.data(), (DWORD) buf.size(), &got, nullptr))
            {
                readOk = false;
                break;
            }
            if (!got)
                break;
            total += got;
            sc.Feed(buf.data(), got);
        }
        CloseHandle(h);
        if (!sc.Done() && (!readOk || total < 64))
            return -1;
        return sc.Done() ? 1 : 0;
    }

    // ---- kernels ----
    void CreateFunctionDone(const char* name, Handle module, Handle h)
    {
        char nm[256];
        if (!name || !SafeCString(nm, sizeof nm, name))
            return;
        FnInfo fi = Classify(nm);
        if (!fi.cc)
            return;
        fi.mod = (unsigned char) IdentifyCaller();
        const bool known = fn_.count(h) != 0;
        fn_[h] = { fi, module };
        if (fn_.size() > 4096)
            fn_.clear();
        nFns_.store((int) fn_.size());
        if (fi.kind == Kind::Writer && !known && fi.mod)
        { // (kernels of a caller that is no model file are none of ours: they do not restart the shape learning)
            ++epoch_;
            LOG_INFO("[ModelTap] model file {} made its kernels ({})", mods_[fi.mod].id, nm);
        }
        if (fi.kind == Kind::Writer && !fi.mod)
            tracker_.Note(R_UNKNOWNMOD);
    }
    void DestroyFunction(Handle h)
    {
        fn_.erase(h);
        nFns_.store((int) fn_.size());
    }
    void DestroyModule(Handle m)
    {
        for (auto i = fn_.begin(); i != fn_.end();)
            if (i->second.module == m)
                i = fn_.erase(i);
            else
                ++i;
        nFns_.store((int) fn_.size());
    }

    // ---- buffer ranges (what the model asked CaptureUAVInfo for) ----
    // Once, after the first capture: patch ID3D12Device::CreateUnorderedAccessView (slot 19), because the driver fills
    // the caller's struct when the next view is made. Outside every guard and lock: it is a code patch.
    void InstallUavHook(ID3D12Device* dev)
    {
        if (uavHooked_.load() || uavTries_.load() >= kInstallTries)
            return;
        // One try at a time, and spaced: another thread may hold a Detours transaction right now, so a try that fails
        // is repeated on a later capture (a few times, then given up with the warning below)
        const unsigned long long nowMs = GetTickCount64();
        if (nowMs < uavNextMs_.load())
            return;
        if (uavBusy_.exchange(true))
            return;
        uavNextMs_.store(nowMs + kInstallSpacingMs);
        const int tries = uavTries_.fetch_add(1) + 1;
        void* vt = nullptr;
        void* target = nullptr;
#ifdef MODEL_TAP_TESTING
        if (g_failInstalls.load() > 0)
        {
            g_failInstalls.fetch_sub(1);
            target = nullptr; // a test's refused try
        }
        else
#endif
            if (dev && SafeCopy(&vt, dev, sizeof vt) && vt && SafeCopy(&target, (void**) vt + 19, sizeof target) &&
                target)
        {
            // Detours builds the trampoline inside DetourAttachEx, before anything is patched; it is stored here,
            // BEFORE the commit makes the hook live, so the hook always has an original to call and never calls the
            // patched slot itself. If another module has already detoured the slot, Detours follows its jump and this
            // hook chains behind it.
            PVOID pointer = target;
            PDETOUR_TRAMPOLINE tramp = nullptr;
            PVOID realTarget = nullptr;
            const LONG begun = DetourTransactionBegin();
            LONG a = begun;
            if (begun == NO_ERROR)
            {
                DetourUpdateThread(GetCurrentThread());
                a = DetourAttachEx(&pointer, (PVOID) &HkCreateUav, &tramp, &realTarget, nullptr);
            }
            if (begun != NO_ERROR)
            { // nothing was started, nothing to abort
            }
            else if (a == NO_ERROR && tramp)
            {
                trampoline_.store((CreateUavFn) tramp, std::memory_order_release);
#ifdef MODEL_TAP_TESTING
                if (g_installProbe)
                    g_installProbe((void*) tramp);
#endif
            }
            if (a == NO_ERROR && tramp && DetourTransactionCommit() == NO_ERROR)
            {
                uavHooked_.store(true);
                LOG_INFO("[ModelTap] watching unordered access view creation (for the model's buffer ranges)");
            }
            else
            {
                if (begun == NO_ERROR)
                    DetourTransactionAbort();
                trampoline_.store(nullptr);
            }
        }
        if (!uavHooked_.load())
        {
            if (tries >= kInstallTries)
                LOG_WARN("[ModelTap] could not watch view creation after {} tries: the model's buffer ranges stay "
                         "unknown, so the reader will not run",
                         tries);
            else
                LOG_INFO("[ModelTap] could not watch view creation (try {} of {}): trying again later", tries,
                         kInstallTries);
        }
        uavBusy_.store(false);
    }
    // the model asked for a range: its struct is filled by the next view this thread makes
    void CaptureNoteLocked(UavInfo* p)
    {
        LockGuard g(lock);
        const unsigned long long now = GetTickCount64();
        const DWORD tid = GetCurrentThreadId();
        PurgePending(now);
        for (size_t i = 0; i < pending_.size(); i++)
            if (pending_[i].tid == tid)
            { // only the next view of this thread can fill a struct: an older entry of it is dead
                pending_.erase(pending_.begin() + i);
                break;
            }
        if (pending_.size() >= kPendingMax)
            pending_.erase(pending_.begin()); // the oldest
        pending_.push_back({ p, tid, now });
        pendingCount_.store((int) pending_.size());
    }
    void PurgePending(unsigned long long now)
    {
        for (size_t i = 0; i < pending_.size();)
            if (now - pending_[i].ms > kPendingMs)
                pending_.erase(pending_.begin() + i);
            else
                ++i;
        pendingCount_.store((int) pending_.size());
    }
    void UavCreatedLocked()
    {
        LockGuard g(lock);
        const unsigned long long now = GetTickCount64();
        const DWORD tid = GetCurrentThreadId();
        PurgePending(now);
        UavInfo* p = nullptr;
        for (size_t i = 0; i < pending_.size(); i++)
            if (pending_[i].tid == tid)
            {
                p = pending_[i].p;
                pending_.erase(pending_.begin() + i);
                break;
            }
        pendingCount_.store((int) pending_.size());
        UavInfo u = {};
        if (!p || !SafeCopy(&u, p, sizeof u) || !u.va || !u.size || u.size > (64ull << 30))
            return;
        // The list runs from the oldest range to the newest. A range seen again (the same view made once more) takes
        // the new size and moves to the end: it is the newest again.
        bool have = false;
        for (size_t i = 0; i < ranges_.size(); i++)
            if (ranges_[i].first == u.va)
            {
                ranges_.erase(ranges_.begin() + i);
                ranges_.push_back({ u.va, u.size });
                have = true;
                break;
            }
        if (!have)
        {
            if (ranges_.size() >= 512)
                ranges_.erase(ranges_.begin());
            ranges_.push_back({ u.va, u.size });
        }
        if (!have && u.size >= kBigBuffer)
            ++epoch_; // a new big buffer = the model was (re)created or resized
    }

    // ---- passes ----
    // One pass is about to be recorded on `list`: the pass is the feature's place in the order the features appeared
    void NoteBeginLocked(const void* feature, ID3D12GraphicsCommandList* list, int pass)
    {
        LockGuard g(lock);
        if (pass >= 0)
        { // the renderer knows the pass: the first pass is always 0, whatever features the model had before
            passList_ = list;
            passIdx_ = pass < kPass ? pass : -1; // -1 = more passes than served
            return;
        }
        int idx = -1;
        for (int i = 0; i < passN_; i++)
            if (features_[i] == feature)
                idx = i;
        if (idx < 0)
        { // a feature the tap has not met. More than the passes there can be means the old ones are gone (the model was
          // made again): start the numbering over
            if (passN_ >= kPass)
            {
                passN_ = 0;
                for (auto& f : features_)
                    f = nullptr;
            }
            idx = passN_;
            features_[passN_++] = feature;
        }
        passList_ = list;
        passIdx_ = idx;
    }
    int PassOf(ID3D12GraphicsCommandList* list) const { return list == passList_ ? passIdx_ : 0; }

    // ---- our own objects, one set per device, made between evaluations ----
    int FindOwn(const ID3D12Device* dev) const
    {
        if (!dev)
            return -1;
        for (int i = 0; i < kMaxOwn; i++)
            if (own_[i].dev.Get() == dev)
                return own_[i].state == 1 ? i : -1;
        return -1;
    }
    // Under the lock: claims a slot for a device that has none (-1: it has one, or the tap serves no more devices)
    int ReserveOwn(ID3D12Device* dev)
    {
        if (!dev)
        {
            tracker_.Note(R_NODEVICE);
            return -1;
        }
        for (auto& x : own_)
            if (x.dev.Get() == dev)
                return -1; // made (or failed, or being made) before
        for (int i = 0; i < kMaxOwn; i++)
            if (!own_[i].dev)
            {
                own_[i].dev = dev; // kept (and never released) until process exit
                own_[i].state = 2;
                return i;
            }
        if (!ownFullSaid_)
        {
            ownFullSaid_ = true;
            LOG_INFO("[ModelTap] the tap serves {} devices and a further one is running the model: no reader for it",
                     kMaxOwn);
        }
        return -1;
    }
    struct PublishCtx
    {
        Impl* self;
        int idx;
        Microsoft::WRL::ComPtr<ID3D12Resource>* scores;
        unsigned long long* va;
        Handle module, fn, fn16;
        Reason fail;
        char detail[64];
        double ms;
    };
    static void PublishThunk(void* p)
    {
        PublishCtx& c = *(PublishCtx*) p;
        LockGuard g(c.self->lock);
        Own& o = c.self->own_[c.idx];
        if (c.fail != R_NONE)
        {
            o.state = -1;
            c.self->tracker_.Note(c.fail, c.detail);
            return;
        }
        for (int i = 0; i < kPass; i++)
        {
            o.scores[i] = c.scores[i];
            o.va[i] = c.va[i];
        }
        o.module = c.module;
        o.fn = c.fn;
        o.fn16 = c.fn16;
        o.state = 1;
        LOG_INFO("[ModelTap] ready: our kernel and {} score buffers exist (first at 0x{:X}); set up in {:.1f} ms",
                 kPass, o.va[0], c.ms);
    }
    // One-off, between evaluations, on the first post block: creates the score buffers and our kernel. Driver calls, so
    // outside the lock and every guard; the slot is ours until it is published.
    void MakeOwn(int idx, const NvApi& api)
    {
        ID3D12Device* dev = own_[idx].dev.Get();
        LARGE_INTEGER f, t0, t1;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&t0);
        PublishCtx c = {};
        c.self = this;
        c.idx = idx;
        Microsoft::WRL::ComPtr<ID3D12Resource> scores[kPass];
        unsigned long long va[kPass] = {};
        c.scores = scores;
        c.va = va;
        c.fail = R_NONE;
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
        for (int i = 0; i < kPass && c.fail == R_NONE; i++)
        {
            const HRESULT hr = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON,
                                                            nullptr, IID_PPV_ARGS(&scores[i]));
            if (FAILED(hr) || !scores[i])
            {
                c.fail = R_BUFFERS;
                snprintf(c.detail, sizeof c.detail, "0x%08x", (unsigned) hr);
            }
            else if (!(va[i] = scores[i]->GetGPUVirtualAddress()))
            {
                c.fail = R_BUFFERS;
                snprintf(c.detail, sizeof c.detail, "no address");
            }
        }
        if (c.fail == R_NONE)
        { // our kernel: PTX text, assembled by the driver for whatever GPU this is
            std::string ptx;
            for (unsigned i = 0; i < ModelTapKernel::kPtxPieceCount; i++)
                ptx += ModelTapKernel::kPtxPieces[i];
            auto createModule = (CreateModuleFn) api.createModule;
            auto createFunction = (CreateFunctionFn) api.createFunction;
            const int r1 = createModule ? createModule(dev, ptx.data(), (unsigned) ptx.size(), &c.module) : -999;
            const int r2 = (r1 == 0 && createFunction) ? createFunction(dev, c.module, "model_tap_read", &c.fn) : -999;
            if (r1 != 0 || r2 != 0 || !c.fn)
            {
                c.fail = R_MODULE;
                snprintf(c.detail, sizeof c.detail, "module %d, function %d", r1, r2);
            }
            else
            { // the plain fp16 readout is a second kernel: if only that one cannot be made, only plain FP16 models lose
              // their reading (said once, when one is met), the fp8 reader goes on
                int r3 = createFunction ? createFunction(dev, c.module, "model_tap_read_f16", &c.fn16) : -999;
#ifdef MODEL_TAP_TESTING
                if (g_failFp16.load())
                    r3 = -7; // a test's refused kernel
#endif
                if (r3 != 0)
                {
                    c.fn16 = nullptr;
                    LOG_INFO(
                        "[ModelTap] our plain fp16 readout kernel could not be made (status {}): plain FP16 models "
                        "will not be read, the fp8 reader is not affected",
                        r3);
                }
            }
        }
        QueryPerformanceCounter(&t1);
        c.ms = (double) (t1.QuadPart - t0.QuadPart) * 1000.0 / (double) f.QuadPart;
        if (!CallGuarded(&PublishThunk, &c))
            Fault();
    }

    // ---- one launch call of the model ----
    struct AnalyseCtx
    {
        Impl* self;
        ID3D12GraphicsCommandList* list;
        ID3D12Device* dev;
        const LaunchParams* k;
        unsigned n;
        Plan* plan;
    };
    static void AnalyseThunk(void* p)
    {
        AnalyseCtx& c = *(AnalyseCtx*) p;
        c.self->AnalyseLocked(c);
    }
    void AnalyseLocked(AnalyseCtx& c)
    {
        LockGuard g(lock);
#ifdef MODEL_TAP_TESTING
        if (g_testFault.exchange(false))
            *(volatile int*) nullptr = 1;
#endif
        auto it = fn_.find(c.k[0].fn);
        if (it == fn_.end() || !it->second.fi.cc)
            return; // not one of the model's kernels
        const FnInfo fi = it->second.fi;
        g_modelLaunches.fetch_add(1, std::memory_order_relaxed);
        if (c.n != 1)
        {
            tracker_.NoteMulti(fi.mod);
            return;
        }
        curDev_ = c.dev;
        Launch l;
        l.fn = (unsigned long long) (uintptr_t) c.k[0].fn;
        l.gx = c.k[0].grid.x;
        l.gy = c.k[0].grid.y;
        l.gz = c.k[0].grid.z;
        l.params = c.k[0].params;
        l.paramSize = c.k[0].paramSize;
        l.pass = PassOf(c.list);
        Action act;
        tracker_.OnLaunch(c.list, l, fi, epoch_, act);
        const int weightsAnswer = mods_[fi.mod].weights.load();
        if (fi.kind == Kind::Post && (weightsAnswer == 1 || (weightsAnswer == -1 && tracker_.TriesAnyModel())) &&
            !tracker_.Disabled(fi.mod))
            c.plan->setup = ReserveOwn(c.dev);
        if (act.read)
        {
            const int oi = FindOwn(c.dev);
            if (oi < 0)
                tracker_.ReadRefused(c.list, act, R_DEVICE);
            else
            {
                c.plan->read = true;
                c.plan->ownIndex = oi;
                c.plan->act = act;
                c.plan->fn = act.elem == 2 ? own_[oi].fn16 : own_[oi].fn;
                c.plan->dst = own_[oi].va[act.pass];
                if (!c.plan->fn)
                { // no kernel for this storage on this device: this read does not happen (one log line, no failure)
                    c.plan->read = false;
                    tracker_.Note(R_FP16);
                }
            }
        }
        curDev_ = nullptr;
    }
    struct SettleCtx
    {
        Impl* self;
        ID3D12GraphicsCommandList* list;
        const Plan* plan;
        int status;
        Reason refused;
    };
    static void SettleThunk(void* p)
    {
        SettleCtx& c = *(SettleCtx*) p;
        LockGuard g(c.self->lock);
        if (c.refused != R_NONE)
        {
            c.self->tracker_.ReadRefused(c.list, c.plan->act, c.refused);
            return;
        }
        c.self->tracker_.ReadResult(c.list, c.plan->act, c.status);
        if (c.status == 0)
        {
            Own& o = c.self->own_[c.plan->ownIndex];
            const int ps = c.plan->act.pass;
            o.cols[ps] = c.plan->act.cols;
            o.rows[ps] = c.plan->act.rows;
            o.verified[ps] = c.plan->act.verified;
            o.net[ps] = c.plan->act.net;
            o.elem[ps] = c.plan->act.elem;
            // names the model: the file, the network and the storage (a map is judged per model). Not the kernel set:
            // with the bottleneck reused, one model alternates between two of them
            unsigned long long k = 1469598103934665603ull;
            for (const char* s = c.self->mods_[c.plan->act.mod].name.c_str(); *s; ++s)
                k = (k ^ (unsigned char) *s) * 1099511628211ull;
            const unsigned long long parts[2] = { (unsigned long long) c.plan->act.net,
                                                  (unsigned long long) c.plan->act.elem };
            for (unsigned long long x : parts)
                for (int b = 0; b < 8; b++)
                    k = (k ^ ((x >> (8 * b)) & 0xFF)) * 1099511628211ull;
            o.key[ps] = k;
            ++o.evaluation[ps];
        }
    }
    // The read itself: a UAV barrier, then our kernel through the original launch call. Driver calls, outside every
    // guard and lock.
    void DoRead(const NvApi& api, ID3D12GraphicsCommandList* list, const Plan& pl)
    {
        auto launch = (LaunchFn) api.launch;
        void* vt = nullptr;
        SettleCtx sc = { this, list, &pl, 0, R_NONE };
        if (!launch || !SafeCopy(&vt, list, sizeof vt) || !vt)
        {
            sc.refused = R_BARRIER;
            if (!CallGuarded(&SettleThunk, &sc))
                Fault();
            return;
        }
        // The model's kernels hand work to each other through flags of their own, not through D3D12 barriers, so a
        // launch right behind the writer can start before the writer's last windows are written. A UAV barrier on the
        // game's list makes our read wait for them.
        D3D12_RESOURCE_BARRIER bar = {};
        bar.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        list->ResourceBarrier(1, &bar);
        ReadParams p = {};
        p.src = pl.act.src;
        p.dst = pl.dst;
        p.ntok = pl.act.ntok;
        p.nfrag = pl.act.ntok / 32;
        // the readout of the network this evaluation belongs to (0 = Model A, the main network; 1 = Model B, the small
        // one) for the storage of its tensor
        const int net = pl.act.net == 1 ? 1 : 0;
        const int elem = pl.act.elem == 2 ? 2 : 1;
        const Readout readout = ReadoutFor(net, elem);
        p.bias = readout.bias;
        p.gain = readout.gain;
        memcpy(p.w, weightsBuffer_[net][elem - 1], sizeof p.w);
        LaunchParams k = { pl.fn, { (pl.act.ntok + 127) / 128, 1, 1 }, { 128, 1, 1 }, 0, &p, (unsigned) sizeof p };
        sc.status = launch(list, &k, 1); // the original call: our own hook never sees it
        if (!CallGuarded(&SettleThunk, &sc))
            Fault();
    }
    void LaunchEntry(const NvApi& api, ID3D12GraphicsCommandList* list, const LaunchParams* k, unsigned n)
    {
        try
        {
            if (!k || !n || !list || nFns_.load(std::memory_order_relaxed) == 0)
                return; // no kernel of the model known yet: nothing to look at
            // the list's device: a plain COM call, outside every guard and lock
            Microsoft::WRL::ComPtr<ID3D12Device> dev;
            if (FAILED(list->GetDevice(IID_PPV_ARGS(&dev))))
                dev.Reset();
            Plan plan;
            AnalyseCtx c = { this, list, dev.Get(), k, n, &plan };
            if (!CallGuarded(&AnalyseThunk, &c))
            {
                Fault();
                return;
            }
            if (plan.setup >= 0)
                MakeOwn(plan.setup, api);
            if (plan.read)
                DoRead(api, list, plan);
        }
        catch (...)
        {
            Dead("an exception inside the tap's own code");
        }
    }

    // ---- entry points that only touch the tap's tables (guarded, lock inside) ----
    struct CreateCtx
    {
        Impl* self;
        const char* name;
        Handle module, fn;
    };
    static void CreateThunk(void* p)
    {
        CreateCtx& c = *(CreateCtx*) p;
        LockGuard g(c.self->lock);
        c.self->CreateFunctionDone(c.name, c.module, c.fn);
    }
    static void DestroyFnThunk(void* p)
    {
        LockGuard g(((CreateCtx*) p)->self->lock);
        ((CreateCtx*) p)->self->DestroyFunction(((CreateCtx*) p)->fn);
    }
    static void DestroyModThunk(void* p)
    {
        LockGuard g(((CreateCtx*) p)->self->lock);
        ((CreateCtx*) p)->self->DestroyModule(((CreateCtx*) p)->module);
    }
    struct PassCtx
    {
        Impl* self;
        const void* feature;
        ID3D12GraphicsCommandList* list;
        int pass;
    };
    static void PassThunk(void* p)
    {
        PassCtx& c = *(PassCtx*) p;
        c.self->NoteBeginLocked(c.feature, c.list, c.pass);
    }
    struct CaptureCtx
    {
        Impl* self;
        UavInfo* p;
    };
    static void CaptureThunk(void* p) { ((CaptureCtx*) p)->self->CaptureNoteLocked(((CaptureCtx*) p)->p); }
    static void UavThunk(void* p) { ((Impl*) p)->UavCreatedLocked(); }

    void CaptureEntry(ID3D12Device* dev, UavInfo* p)
    {
        try
        {
            InstallUavHook(dev);
            if (!uavHooked_.load())
                return;
            CaptureCtx c = { this, p };
            if (!CallGuarded(&CaptureThunk, &c))
                Fault();
        }
        catch (...)
        {
            Dead("an exception inside the tap's own code");
        }
    }
    void UavEntry()
    {
        try
        {
            if (!CallGuarded(&UavThunk, this))
                Fault();
        }
        catch (...)
        {
            Dead("an exception inside the tap's own code");
        }
    }
    bool Simple(void (*thunk)(void*), void* ctx)
    {
        try
        {
            if (!CallGuarded(thunk, ctx))
            {
                Fault();
                return false;
            }
            return true;
        }
        catch (...)
        {
            Dead("an exception inside the tap's own code");
            return false;
        }
    }

    // ---- what the rest of the program asks ----
    bool GetOut(Output& out, int pass, ID3D12Device* onlyDevice)
    {
        LockGuard g(lock);
        if (pass < 0 || pass >= kPass)
            return false;
        const Own* best = nullptr;
        for (auto& o : own_)
            if (o.state == 1 && o.evaluation[pass] && (!onlyDevice || o.dev.Get() == onlyDevice) &&
                (!best || o.evaluation[pass] > best->evaluation[pass]))
                best = &o;
        if (!best)
            return false;
        out.device = best->dev.Get();
        out.scores = best->scores[pass].Get();
        out.gpuAddress = best->va[pass];
        out.cols = best->cols[pass];
        out.rows = best->rows[pass];
        out.evaluation = best->evaluation[pass];
        out.pass = pass;
        out.verified = best->verified[pass];
        out.net = best->net[pass];
        out.elem = best->elem[pass];
        out.modelKey = best->key[pass];
        return true;
    }
    std::string StatusText()
    {
        LockGuard g(lock);
        bool reading = false, any = false, madeFailed = false;
        for (auto& o : own_)
        {
            any |= o.state != 0;
            madeFailed |= o.state == -1;
            for (int i = 0; i < kPass; i++)
                reading |= o.state == 1 && o.evaluation[i] != 0;
        }
        // The truth, not the last good moment: a reader that gave up is off whatever it read before
        return Tracker::StatusLine(tracker_.Snapshot(), reading, any, madeFailed && !reading);
    }
    bool AnyFunctions() const { return nFns_.load(std::memory_order_relaxed) != 0; }

    std::atomic<CaptureFn> origCapture_ { nullptr };
    std::atomic<CreateUavFn> trampoline_ { nullptr }; // the game's CreateUnorderedAccessView, behind our patch
    std::atomic<int> pendingCount_ { 0 };

#ifdef MODEL_TAP_TESTING
    void SetRecords(const RecEntry* r, int n)
    {
        LockGuard g(lock);
        records_.assign(r, r + n);
    }
    void AllowKernelSet(unsigned long long h)
    {
        LockGuard g(lock);
        tracker_.AllowKernelSet(h);
    }
    unsigned long long LastSet()
    {
        LockGuard g(lock);
        return tracker_.LastKernelSet();
    }
    bool WaitWeights(int ms)
    {
        for (int t = 0; t <= ms; t += 5)
        {
            bool all = true;
            {
                LockGuard g(lock);
                for (int i = 1; i < modN_; i++)
                    all &= mods_[i].weights.load() != 0;
            }
            if (all)
                return true;
            Sleep(5);
        }
        return false;
    }
#endif

  private:
    struct Pending
    {
        UavInfo* p;
        DWORD tid;
        unsigned long long ms;
    };
    Tracker tracker_;
    ModInfo mods_[kMaxMods];
    int modN_ = 1; // index 0 = unknown model file, never has a readout
    std::unordered_map<Handle, FnRec> fn_;
    std::atomic<int> nFns_ { 0 };
    std::vector<std::pair<unsigned long long, unsigned long long>> ranges_;
    std::vector<Pending> pending_;
    static constexpr int kInstallTries = 5;
    static constexpr unsigned long long kInstallSpacingMs = 2000;
    std::atomic<bool> uavHooked_ { false }, uavBusy_ { false };
    std::atomic<int> uavTries_ { 0 };
    std::atomic<unsigned long long> uavNextMs_ { 0 };
    Own own_[kMaxOwn];
    std::vector<RecEntry> records_;
    float weightsBuffer_[2][2][256] = {}; // [network][storage - 1][buffer channel]
    bool ownFullSaid_ = false;
    ID3D12Device* curDev_ = nullptr; // the device of the launch being analysed (lock held)
    const void* features_[kPass] = {};
    int passN_ = 0, passIdx_ = 0;
    ID3D12GraphicsCommandList* passList_ = nullptr;
    unsigned epoch_ = 1;

  public:
    Tracker& tracker() { return tracker_; }
};

Impl& Get()
{
    static Impl* impl = new Impl; // process lifetime: GPU objects are left to the process exit
    return *impl;
}

void Dead(const char* why)
{
    if (!g_dead.exchange(true))
        LOG_ERROR("[ModelTap] {}: it is off for the rest of this run", why);
}
// A guarded step faulted: hand back the lock this thread held and switch the tap off
void Fault()
{
    Get().lock.ReleaseHeld();
    Dead("a fault inside the tap's own code");
}

// The view hook. The driver fills the struct of a CaptureUAVInfo call when the next view is made on that thread.
void STDMETHODCALLTYPE HkCreateUav(ID3D12Device* d, ID3D12Resource* r, ID3D12Resource* c,
                                   const D3D12_UNORDERED_ACCESS_VIEW_DESC* v, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    Impl& s = Get();
    // Never drop the game's call. Null cannot happen once the hook is live: the trampoline is stored before the commit.
    CreateUavFn orig = s.trampoline_.load(std::memory_order_acquire);
    if (!orig)
        return;
    if (tl_inCreateUav)
    { // re-entered on this thread (a wrapper behind us calls the slot again): the call still goes through, only our
      // own bookkeeping is skipped
        orig(d, r, c, v, h);
        return;
    }
    tl_inCreateUav = true;
    orig(d, r, c, v, h);
    tl_inCreateUav = false;
    if (!Enabled() || s.pendingCount_.load(std::memory_order_relaxed) == 0)
        return; // nearly every view of the game ends here without a lock
    s.UavEntry();
}

int __cdecl HkCaptureUav(ID3D12Device* dev, UavInfo* p)
{
    Impl& s = Get();
    CaptureFn orig = s.origCapture_.load();
    if (!orig)
        return -1;
    const int r = orig(dev, p);
    if (r == 0 && Enabled())
        s.CaptureEntry(dev, p);
    return r;
}

void IdleWatch()
{
    static std::atomic<bool> started { false };
    if (started.exchange(true))
        return;
    try
    {
        std::thread(
            []()
            {
                for (int i = 0; i < 180; i++)
                {
                    Sleep(1000);
                    if (State::Instance().isShuttingDown || g_modelLaunches.load() > 0)
                        return;
                }
                if (!State::Instance().isShuttingDown && !g_modelLaunches.load())
                    LOG_INFO("[ModelTap] no evaluation of the model seen in 3 minutes (Neural Rendering off, another "
                             "model DLL, or the model does not run on Direct3D 12): nothing to do");
            })
            .detach();
    }
    catch (...)
    {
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
        {
            LOG_INFO("[ModelTap] ModelSkinMask is on (Direct3D 12, and Direct3D 11 games whose Neural Rendering runs "
                     "on the paired Direct3D 12 device): the tap watches the model's launches");
            IdleWatch();
        }
    }
    return s == 2 && !g_dead.load(std::memory_order_relaxed);
}

bool StartedOn()
{
    Enabled(); // latches the setting at its current value if nothing did yet
    return g_state.load(std::memory_order_relaxed) == 2;
}

void* WrapCaptureUav(void* original)
{
    if (!original || !Enabled())
        return original;
    if (original == (void*) &HkCaptureUav)
        return original; // asked again for what we already gave out: never wrap our own hook
    Get().origCapture_.store((CaptureFn) original);
    return (void*) &HkCaptureUav;
}

void OnCreateFunction(const NvApi& api, void* device, void* module, const char* name, void* function)
{
    (void) api;
    (void) device;
    if (!Enabled() || !function)
        return;
    Impl& s = Get();
    Impl::CreateCtx c = { &s, name, module, function };
    s.Simple(&Impl::CreateThunk, &c);
}

void OnDestroyFunction(void* function)
{
    if (!Enabled())
        return;
    Impl& s = Get();
    if (!s.AnyFunctions())
        return; // nothing of the model known: nothing to forget, no lock
    Impl::CreateCtx c = { &s, nullptr, nullptr, function };
    s.Simple(&Impl::DestroyFnThunk, &c);
}

void OnDestroyModule(void* module)
{
    if (!Enabled())
        return;
    Impl& s = Get();
    if (!s.AnyFunctions())
        return;
    Impl::CreateCtx c = { &s, nullptr, module, nullptr };
    s.Simple(&Impl::DestroyModThunk, &c);
}

void OnBeginEvaluate(const void* feature, ID3D12GraphicsCommandList* list, int pass)
{
    if (!list || !Enabled())
        return;
    Impl& s = Get();
    Impl::PassCtx c = { &s, feature, list, pass };
    s.Simple(&Impl::PassThunk, &c);
}

void OnLaunch(const NvApi& api, ID3D12GraphicsCommandList* list, const void* launches, unsigned count)
{
    if (!Enabled())
        return;
    Get().LaunchEntry(api, list, (const LaunchParams*) launches, count);
}

void NoteUnsupportedApi(const char* api)
{
    static std::atomic<bool> said { false };
    if (Enabled() && !said.exchange(true))
        LOG_INFO(
            "[ModelTap] ModelSkinMask is on, but the tap serves Direct3D 12 (and Direct3D 11 on the paired Direct3D 12 "
            "device) only, {} is running: nothing to do",
            api);
}

bool GetOutput(Output& out, int pass, ID3D12Device* onlyDevice)
{
    if (!Enabled())
        return false;
    return Get().GetOut(out, pass, onlyDevice);
}

std::string Status()
{
    if (!Enabled())
        return g_state.load() == 2 ? "off after a fault (see log)" : "off";
    return Get().StatusText();
}

#ifdef MODEL_TAP_TESTING
namespace Testing
{
void SetRecords(const void* recEntries, int n) { Get().SetRecords((const RecEntry*) recEntries, n); }
void AllowKernelSet(unsigned long long hash) { Get().AllowKernelSet(hash); }
unsigned long long LastKernelSet() { return Get().LastSet(); }
void FaultNextAnalysis() { g_testFault.store(true); }
bool WaitWeights(int ms) { return Get().WaitWeights(ms); }
bool LockIsFree() { return Get().lock.TryLock(); }
void SetInstallProbe(void (*fn)(void*)) { g_installProbe = fn; }
void FailViewInstalls(int n) { g_failInstalls.store(n); }
void FailFp16Kernel(bool on) { g_failFp16.store(on); }
bool ViewTrampolineSet() { return Get().trampoline_.load() != nullptr; }
} // namespace Testing
#endif
} // namespace ModelTap
