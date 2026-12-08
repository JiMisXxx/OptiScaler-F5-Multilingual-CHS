#pragma once
// Engine sets: the runtime side. When the latched kernel set is an engine set (its set.txt says
// engine=nvfp4, int8 or fp8) this reads its manifest, checks every file against it once per session on a worker thread
// (Base runs until that is done), loads the set's own plugin DLL and tells the router (DlssNr_EngineRouter.h) it may
// run. The set's files are in a folder named like its kind. Every set folder has its own copy of the plugin, and a
// loaded plugin stays loaded: the router keeps which plugin made which feature. The rules are in DlssNr_EngineRules.h;
// nothing here touches the render path.
#include "DlssNr_EngineRouter.h"

#include <Config.h>

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

namespace DlssNr::Engine
{
inline EngineRouter::Router& Route()
{
    static auto* router = new EngineRouter::Router;
    return *router;
}

struct State
{
    std::mutex mutex;
    bool seen = false;          // OnLatch has looked at least once
    std::string seenName;       // the latched set it looked at last (an ordinary set too)
    std::string name;           // the latched engine set, empty = none
    std::filesystem::path root; // OptiScaler\nr_kernels
    EngineRules::Manifest manifest;
    bool manifestOk = true;
    EngineRules::Kind kind = EngineRules::Kind::Nvfp4; // of the latched engine set
    std::string gpuName, gpuRefusal;
    std::atomic<bool> checking { false };
    std::atomic<int> checked { 0 };
    std::atomic<bool> cancel { false };
    int total = 0;
    std::string damaged; // the first file that does not match
    bool dllFailed = false;
    bool verified = false; // files matched and the plugin is loaded
    std::thread worker;
    std::mutex life; // one OnLatch / Retry at a time: they stop and start the worker, which must not interleave
    void* driverQuery = nullptr; // the driver's own nvapi_QueryInterface (null = the system's)
};

inline State& S()
{
    static auto* state = new State;
    return *state;
}

// The log prefix names the kind of the set that is latched (a plugin's own lines come from its thread of the render
// path)
inline std::atomic<int>& LatchedKind()
{
    static std::atomic<int> kind { (int) EngineRules::Kind::Nvfp4 };
    return kind;
}

inline void LogLine(const char* line)
{
    LOG_INFO("{} engine: {}", EngineRules::KindLabel((EngineRules::Kind) LatchedKind().load()), line ? line : "");
}

inline void StopWorker(State& s)
{
    s.cancel = true;
    if (s.worker.joinable())
        s.worker.join();
    s.cancel = false;
}

// The whole check on a worker thread: files, then the plugin. Ends with the router told the engine is ready, or with
// the reason in the state.
inline void Verify(State* s, std::filesystem::path dir, EngineRules::Manifest manifest, std::wstring packDir)
{
    const EngineRules::Kind kind = manifest.kind;
    const char* label = EngineRules::KindLabel(kind);
    s->checked = 0;
    s->checking = true;
    std::string damaged;
    for (const auto& entry : manifest.files)
    {
        if (s->cancel)
        {
            s->checking = false;
            return;
        }
        if (!EngineRules::CheckFile(dir / std::filesystem::path(entry.path).make_preferred(), entry, s->cancel))
        {
            if (s->cancel)
            {
                s->checking = false;
                return;
            }
            damaged = entry.path.substr(
                entry.path.find_last_of('/') == std::string::npos ? 0 : entry.path.find_last_of('/') + 1);
            break;
        }
        ++s->checked;
    }

    bool dllFailed = false;
    HMODULE dll = nullptr;
    EngineRouter::Plugin plugin;
    if (damaged.empty())
    {
        dll = LoadLibraryExW((dir / manifest.dll).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (dll != nullptr)
        {
            auto P = [&](const char* name) { return (void*) GetProcAddress(dll, name); };
            plugin.create = (EngineRouter::CreateFn) P("dlssnr_call_create");
            plugin.evaluate = (EngineRouter::EvaluateFn) P("dlssnr_call_evaluate_v2");
            plugin.release = (EngineRouter::ReleaseFn) P("dlssnr_call_release");
            plugin.error = (const char* (*) ()) P("dlssnr_call_error");
            plugin.configure = (int (*)(const wchar_t*, int)) P("nr_engine_configure");
            plugin.setReuse = (void (*)(int)) P("nr_engine_set_reuse");
            plugin.releaseDevice = (void (*)(ID3D12Device*)) P("nr_engine_release_device");
            plugin.retireIdle = (unsigned long long (*)(ID3D12Device*, unsigned, unsigned)) P("nr_engine_retire_idle");
            plugin.freeRetired = (void (*)(ID3D12Device*, unsigned long long)) P("nr_engine_free_retired");
            plugin.id = (uintptr_t) dll;
            plugin.reuse = EngineRules::KindHasReuse(kind);
            // A plugin of another kind than NVFP4 must be told which one it is, before anything else; a plugin that
            // cannot be told is refused, so the wrong code never runs
            const auto setKind = (void (*)(int)) P("nr_engine_set_kind");
            if (setKind)
                setKind((int) kind);
            else if (kind != EngineRules::Kind::Nvfp4)
                plugin.create = nullptr;
            if (auto setQuery = (void (*)(void*)) P("nr_engine_set_driver_query"))
            {
                void* query = nullptr;
                {
                    std::lock_guard<std::mutex> lock(s->mutex);
                    query = s->driverQuery;
                }
                setQuery(query);
            }
            if (auto setLog = (void (*)(void (*)(const char*))) P("nr_engine_set_log"))
                setLog(&LogLine);
        }
        dllFailed = !plugin.Usable() || plugin.releaseDevice == nullptr;
        if (dllFailed)
            LOG_ERROR("{} engine: {} would not load (error {})", label, (dir / manifest.dll).string(), GetLastError());
    }

    std::lock_guard<std::mutex> lock(s->mutex);
    s->damaged = damaged;
    s->dllFailed = dllFailed;
    s->verified = damaged.empty() && !dllFailed;
    s->checking = false;
    if (s->verified)
    {
        Route().SetPlugin(plugin);
        Route().SetState(true, true, packDir);
        LOG_INFO("{} engine: files checked ({} files), plugin loaded", label, manifest.files.size());
    }
    else
    {
        if (!damaged.empty())
            LOG_ERROR("{} engine: {} does not match the manifest; Base runs", label, damaged);
        Route().SetState(true, false, packDir);
    }
}

// The adapter's name, for the generation check (before the first latch)
inline void SetAdapter(const std::string& name)
{
    State& s = S();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.gpuName = name;
}

// The driver's own nvapi_QueryInterface for the plugin (before the first latch)
inline void SetDriverQuery(void* query)
{
    State& s = S();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.driverQuery = query;
}

// The latched set moved (or the player asked to try again, `again`). `latched` is the effective folder name, empty for
// Base; `root` is OptiScaler\nr_kernels. Called on the render thread wherever the latch is looked at.
inline void OnLatch(const std::string& latched, const std::filesystem::path& root, bool again = false)
{
    State& s = S();
    std::lock_guard<std::mutex> life(s.life);
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (!again && s.seen && s.seenName == latched)
            return; // nothing moved
        s.seen = true;
        s.seenName = latched;
    }
    StopWorker(s);
    std::lock_guard<std::mutex> lock(s.mutex);
    s.name.clear();
    s.manifest = {};
    s.manifestOk = true;
    s.kind = EngineRules::Kind::Nvfp4;
    s.gpuRefusal.clear();
    s.damaged.clear();
    s.dllFailed = false;
    s.verified = false;
    s.total = 0;
    s.checked = 0;
    s.checking = false;
    Route().Retry();
    Route().SetState(false, false, L"");
    if (latched.empty())
        return;

    const std::filesystem::path dir = root / latched;
    std::string text;
    {
        std::ifstream in(dir / L"set.txt", std::ios::binary);
        if (!in)
            return;
        text.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (text.size() > (1u << 20))
            text.clear();
    }
    if (!EngineRules::IsEngineManifest(text))
        return; // an ordinary kernel set: the forwarder's

    s.name = latched;
    s.root = root;
    s.manifest = EngineRules::ParseManifest(text);
    s.manifestOk = s.manifest.valid;
    if (!s.manifestOk)
    {
        LOG_ERROR("Engine set: set.txt of '{}' is not usable: {}", latched, s.manifest.error);
        Route().SetState(true, false, L"");
        return;
    }
    s.kind = s.manifest.kind;
    LatchedKind() = (int) s.kind;
    s.gpuRefusal = EngineRules::GpuRefusal(s.gpuName, s.kind);
    if (!s.gpuRefusal.empty())
    {
        LOG_WARN("{} engine: this GPU is {}; the set needs {}", EngineRules::KindLabel(s.kind), s.gpuRefusal,
                 EngineRules::KindGpuNeed(s.kind));
        Route().SetState(true, false, L"");
        return;
    }
    s.total = (int) s.manifest.files.size();
    const std::wstring pack = (dir / std::filesystem::path(EngineRules::KindName(s.kind))).wstring();
    Route().SetState(true, false, pack);
    s.checking = true;
    s.worker = std::thread(Verify, &s, dir, s.manifest, pack);
}

// The player asked to try again after a refusal: forget the failure and check again
inline void Retry()
{
    State& s = S();
    std::string name;
    std::filesystem::path root;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        name = s.name;
        root = s.root;
    }
    if (!name.empty())
        OnLatch(name, root, true);
}

// A check cut short here is started again by the next look at the latched set
inline void Shutdown()
{
    State& s = S();
    std::lock_guard<std::mutex> life(s.life);
    StopWorker(s);
    std::lock_guard<std::mutex> lock(s.mutex);
    s.seen = false;
}

// True when the latched set is an engine set (even one that cannot run: the forwarder must not be handed it)
inline bool EngineSetLatched()
{
    State& s = S();
    std::lock_guard<std::mutex> lock(s.mutex);
    return !s.name.empty();
}

// Part of the rebuild key: features built before the engine was ready ran on the DLL's own kernels
inline std::string KeyPart()
{
    State& s = S();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.name.empty())
        return {};
    return s.verified && !Route().FailedEarlier() ? "|e=1" : "|e=0";
}

// Whether the engine runs the passes on Preset A now (what the surfaces and the page are made for)
inline bool EngineRunning() { return Route().WouldRun() && Route().EngineFeatures() > 0; }

// The kind of the latched engine set (Nvfp4 when none is latched), and its name for the player ("NVFP4")
inline EngineRules::Kind LatchedKindNow()
{
    State& s = S();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.kind;
}
inline const char* LatchedLabel() { return EngineRules::KindLabel(LatchedKindNow()); }

inline EngineRules::Manifest CurrentManifest()
{
    State& s = S();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.manifest;
}

// The manifest of a set folder for the menu, read straight from disk (a set that was chosen but not latched yet has not
// been looked at by OnLatch). Not valid for an ordinary set or an unreadable one. The menu asks several times a frame:
// the answer is kept for a second.
inline EngineRules::Manifest ReadManifestUncached(const std::filesystem::path& root, const std::string& name);
inline EngineRules::Manifest ReadManifest(const std::filesystem::path& root, const std::string& name)
{
    static std::mutex m;
    static std::string keptName;
    static EngineRules::Manifest kept;
    static std::chrono::steady_clock::time_point at {};
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(m);
    if (at == std::chrono::steady_clock::time_point {} || keptName != name || now - at > std::chrono::seconds(1))
    {
        kept = ReadManifestUncached(root, name);
        keptName = name;
        at = now;
    }
    return kept;
}

inline EngineRules::Manifest ReadManifestUncached(const std::filesystem::path& root, const std::string& name)
{
    if (name.empty() || EngineRules::SafeRelativePath(name).empty())
        return {};
    std::ifstream in(root / std::filesystem::path(name) / L"set.txt", std::ios::binary);
    if (!in)
        return {};
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.size() > (1u << 20) || !EngineRules::IsEngineManifest(text))
        return {};
    return EngineRules::ParseManifest(text);
}

// What the menu shows (the adapter's short name and the pass count are the caller's)
inline EngineRules::EngineInput Input()
{
    State& s = S();
    EngineRules::EngineInput in;
    std::lock_guard<std::mutex> lock(s.mutex);
    in.name = s.name;
    in.kind = s.kind;
    if (!s.manifest.dll.empty())
        in.dllName = s.manifest.dll;
    in.manifestOk = s.manifestOk;
    in.gpuRefusal = s.gpuRefusal;
    in.checking = s.checking.load();
    in.checkedFiles = s.checked.load();
    in.totalFiles = s.total;
    in.damagedFile = s.damaged;
    in.dllFailed = s.dllFailed;
    in.createReason = Route().FailureReason();
    in.failedEarlier = Route().FailedEarlier();
    in.engineRunning = EngineRunning();
    return in;
}
} // namespace DlssNr::Engine
