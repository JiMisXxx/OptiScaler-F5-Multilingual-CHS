#pragma once
// Engine sets: the runtime side. When the latched kernel set is an engine set (its set.txt says
// engine=nvfp4, int8 or fp8) this reads its manifest, checks the files the chosen weights name needs against it once
// per session on a worker thread (Base runs until that is done), loads the set's own plugin DLL by its full path and
// tells the router (DlssNr_EngineRouter.h) it may run. A set either holds its files (a folder named like its kind) or
// says files_from=<folder>: the files are then in that folder of the OptiScaler folder, put there by the player, and
// only the plugin and set.txt are the set's. Every set folder has its own copy of the plugin, and a loaded plugin stays
// loaded: the router keeps which plugin made which feature. The rules are in DlssNr_EngineRules.h; nothing here touches
// the render path.
#include "DlssNr_EngineRouter.h"

#ifndef NR_ENGINE_HOST_TEST
#include <Config.h> // the log macros and the Windows types; tests/nr_engine_state_smoke.cpp brings its own
#endif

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
    std::string weightsName;    // [DlssNr] WeightsSetA as it was looked at (what a try again checks)
    int weightsNumber = -1;     // the weights number the files were checked for
    std::filesystem::path root; // OptiScaler\nr_kernels
    EngineRules::Manifest manifest;
    bool manifestOk = true;
    bool manifestNewer = false; // the manifest asks for an engine or format this OptiScaler does not know
    EngineRules::Kind kind = EngineRules::Kind::Nvfp4; // of the latched engine set
    std::string gpuName, gpuRefusal;
    unsigned vendorId = 0; // of the adapter (0 = not known)
    std::atomic<bool> checking { false };
    std::atomic<unsigned long long> checked { 0 }; // bytes read so far
    std::atomic<bool> cancel { false };
    unsigned long long total = 0; // bytes to read
    std::string damaged; // the first file that does not match
    std::string filesRefusal; // the files_from folder is missing or another version (EngineRules::FilesFromLine)
    bool dllFailed = false;
    std::string dllReason; // why the plugin cannot run its kind, in words (empty = it would not load)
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

// The sets whose files matched their manifest this session: switching back to one reads nothing again unless a file or
// the manifest changed (EngineRules::FolderStamp)
inline EngineRules::VerifiedSets& Verified()
{
    static auto* sets = new EngineRules::VerifiedSets;
    return *sets;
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

// What one check is given: the files to read and where, the plugin, and the pack folder the plugin is configured with
struct Job
{
    std::filesystem::path filesRoot; // the files of the list are relative to this
    std::filesystem::path dllPath;   // the plugin, loaded by this full path only
    EngineRules::Manifest manifest;
    std::vector<EngineRules::File> files; // the ones the chosen weights name needs
    std::wstring packDir;
    std::string stamp;
};

// The whole check on a worker thread: files, then the plugin. Ends with the router told the engine is ready, or with
// the reason in the state.
inline void Verify(State* s, Job job)
{
    const EngineRules::Manifest& manifest = job.manifest;
    const EngineRules::Kind kind = manifest.kind;
    const char* label = EngineRules::KindLabel(kind);
    s->checked = 0;
    s->checking = true;
    std::string damaged;
    // A set whose files were all checked this session (same folder, manifest, sizes and write times) is not read again
    const bool alreadyChecked = Verified().Has(job.stamp);
    for (const auto& entry : job.files)
    {
        if (alreadyChecked)
            break;
        if (s->cancel)
        {
            s->checking = false;
            return;
        }
        if (!EngineRules::CheckFile(job.filesRoot / std::filesystem::path(entry.path).make_preferred(), entry,
                                    s->cancel, &s->checked))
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
    }
    if (damaged.empty() && !alreadyChecked)
        Verified().Add(job.stamp);

    bool dllFailed = false;
    std::string dllReason;
    HMODULE dll = nullptr;
    EngineRouter::Plugin plugin;
    if (damaged.empty())
    {
        // By full path, from the set's own folder: a plugin is code that runs in the game, so it is never found by
        // searching
        dll = LoadLibraryExW(job.dllPath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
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
            plugin.holdsWeights = EngineRules::KindHoldsWeights(kind);
            // The plugin must be told which kind it runs, before anything else. One that is too old to know kinds
            // (NVFP4 only), or that does not run this kind, is refused with its own words, so the wrong code never runs
            dllReason =
                EngineRules::CheckPluginKind(kind, (int (*)(int)) P("nr_engine_set_kind"), plugin.error, manifest.dll);
            // A list made for one host release only runs with a plugin built from the same one
            if (dllReason.empty())
                dllReason = EngineRules::CheckHostVersion(
                    manifest.hostVersion, (const char* (*) ()) P("nr_engine_host_version"), manifest.dll);
            if (!dllReason.empty())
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
        if (dllFailed && dll == nullptr)
            LOG_ERROR("{} engine: {} would not load (error {})", label, EngineRules::PathText(job.dllPath),
                      GetLastError());
        else if (dllFailed)
            LOG_ERROR("{} engine: {} cannot be used: {}", label, EngineRules::PathText(job.dllPath),
                      dllReason.empty() ? std::string("its exports are incomplete") : dllReason);
    }

    std::lock_guard<std::mutex> lock(s->mutex);
    s->damaged = damaged;
    s->dllFailed = dllFailed;
    s->dllReason = dllReason;
    s->verified = damaged.empty() && !dllFailed;
    s->checking = false;
    if (s->verified)
    {
        Route().SetPlugin(plugin);
        Route().SetState(true, true, job.packDir);
        LOG_INFO("{} engine: files checked ({} files), plugin loaded", label, job.files.size());
    }
    else
    {
        if (!damaged.empty())
            LOG_ERROR("{} engine: {} does not match the manifest; Base runs", label, damaged);
        Route().SetState(true, false, job.packDir);
    }
}

// The adapter's name, for the generation check (before the first latch)
inline void SetAdapter(const std::string& name, unsigned vendorId = 0)
{
    State& s = S();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.gpuName = name;
    s.vendorId = vendorId;
}

// The driver's own nvapi_QueryInterface for the plugin (before the first latch)
inline void SetDriverQuery(void* query)
{
    State& s = S();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.driverQuery = query;
}

// The latched set moved, or the Preset A weights name now means another weights number (the files of the new weights
// are checked before the next create), or the player asked to try again (`again`). `latched` is the effective folder
// name, empty for Base; `root` is OptiScaler\nr_kernels. Called on the render thread wherever the latch is looked at.
inline void OnLatch(const std::string& latched, const std::filesystem::path& root,
                    const std::string& weightsName = std::string(), bool again = false)
{
    State& s = S();
    std::lock_guard<std::mutex> life(s.life);
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (!again && s.seen && s.seenName == latched)
        {
            // Nothing moved, unless the weights name now means other weights (the same list, other files)
            if (s.name.empty() || !s.manifestOk ||
                EngineRules::WeightsNumber(s.manifest, weightsName) == s.weightsNumber)
                return;
        }
        s.seen = true;
        s.seenName = latched;
    }
    StopWorker(s);
    Job job;
    bool inlineNow = false;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.name.clear();
        s.manifest = {};
        s.manifestOk = true;
        s.manifestNewer = false;
        s.kind = EngineRules::Kind::Nvfp4;
        s.gpuRefusal.clear();
        s.filesRefusal.clear();
        s.damaged.clear();
        s.dllFailed = false;
        s.dllReason.clear();
        s.verified = false;
        s.weightsNumber = -1;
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
        s.weightsName = weightsName;
        s.manifest = EngineRules::ParseManifest(text);
        s.manifestOk = s.manifest.valid;
        s.manifestNewer = s.manifest.needsNewer;
        if (!s.manifestOk)
        {
            LOG_ERROR("Engine set: set.txt of '{}' is not usable: {}", latched, s.manifest.error);
            Route().SetState(true, false, L"");
            return;
        }
        s.kind = s.manifest.kind;
        LatchedKind() = (int) s.kind;
        // Set before any return below: "nothing moved" compares it, and a refused GPU or folder must not make every
        // call read set.txt and warn again
        s.weightsNumber = EngineRules::WeightsNumber(s.manifest, weightsName);
        s.gpuRefusal = EngineRules::GpuRefusal(s.gpuName, s.kind, s.vendorId);
        if (!s.gpuRefusal.empty())
        {
            LOG_WARN("{} engine: this GPU is {}; the set needs {}", EngineRules::KindLabel(s.kind), s.gpuRefusal,
                     EngineRules::KindGpuNeed(s.kind));
            Route().SetState(true, false, L"");
            return;
        }
        // Only the files of the chosen weights name are looked at (a set holds several 300 MB weights files)
        const std::filesystem::path osFolder = root.parent_path();
        const EngineRules::FilesProbe probe = EngineRules::ProbeFilesFrom(osFolder, s.manifest, s.weightsNumber);
        if (probe.state != EngineRules::FilesState::Ok)
        {
            s.filesRefusal = EngineRules::FilesFromLine(s.manifest, probe.state);
            LOG_WARN("{} engine: {}{}", EngineRules::KindLabel(s.kind), s.filesRefusal,
                     probe.file.empty() ? std::string() : " (" + probe.file + ")");
            Route().SetState(true, false, L"");
            return;
        }
        const EngineRules::SetPaths paths = EngineRules::PathsFor(s.manifest, dir, osFolder);
        job.filesRoot = paths.filesRoot;
        job.dllPath = paths.dll;
        job.packDir = paths.pack.wstring();
        job.manifest = s.manifest;
        job.files = EngineRules::NeededFiles(s.manifest, s.weightsNumber);
        job.stamp = EngineRules::FolderStamp(job.filesRoot, job.files, text, "w=" + std::to_string(s.weightsNumber));
        for (const auto& f : job.files)
            s.total += f.size;
        Route().SetState(true, false, job.packDir);
        s.checking = true;
        // Everything read before and the plugin loaded: nothing to wait for, so no pass runs on Base in between
        inlineNow = Verified().Has(job.stamp);
        if (!inlineNow)
            s.worker = std::thread(Verify, &s, job);
    }
    if (inlineNow)
        Verify(&s, std::move(job));
}

// True when the set failed for a reason the player can fix outside the game (a folder put there, a file copied again):
// a flip of the Neural Rendering switch then looks again
inline bool NeedsRetry()
{
    State& s = S();
    std::lock_guard<std::mutex> lock(s.mutex);
    return !s.name.empty() && (!s.filesRefusal.empty() || !s.damaged.empty() || s.dllFailed);
}

// The files of the latched engine set are being checked (a worker thread reads them, then loads the plugin). The render
// path skips its Neural Rendering pass meanwhile instead of building Base: the stock DLL refuses cards under RTX 50,
// and that failure would stay after the check ends. Always ends: the worker clears it when it finishes, fails or is
// cancelled (Shutdown, a new OnLatch), and a refusal before the worker starts never sets it.
inline bool Checking() { return S().checking.load(); }

// The weights number the files were checked for (what the plugin is told to create with); 0 when no set is latched
inline int CheckedWeightsNumber()
{
    State& s = S();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.weightsNumber < 0 ? 0 : s.weightsNumber;
}

// The player asked to try again after a refusal: forget the failure and check again
inline void Retry()
{
    State& s = S();
    std::string name, weights;
    std::filesystem::path root;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        name = s.name;
        weights = s.weightsName;
        root = s.root;
    }
    if (!name.empty())
        OnLatch(name, root, weights, true);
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

// What the Kernels page knows about a set folder without choosing it: names and sizes only, no file is read and no
// plugin is loaded. `greyed` = the list shows the set but it cannot be chosen (its folder is missing or another
// version), or this GPU can never run its kind. The card comes first: a set the card cannot run is no use with any
// folder, so its grey reason is the card's, and the folder is not asked about.
struct SetInfo
{
    bool engine = false;
    EngineRules::Manifest manifest;
    EngineRules::FilesState files = EngineRules::FilesState::Ok;
    std::string filesLine; // why it is greyed, in the words of the page
    bool greyed = false;
    bool gpuReason = false; // filesLine is the card's reason, not the folder's
};

inline SetInfo Inspect(const std::filesystem::path& root, const std::string& name, const std::string& weightsName,
                       const std::string& gpuName = std::string(), unsigned vendorId = 0)
{
    SetInfo info;
    if (name.empty() || EngineRules::SafeRelativePath(name).empty())
        return info;
    std::ifstream in(root / std::filesystem::path(name) / L"set.txt", std::ios::binary);
    if (!in)
        return info;
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.size() > (1u << 20) || !EngineRules::IsEngineManifest(text))
        return info;
    info.engine = true;
    info.manifest = EngineRules::ParseManifest(text);
    if (!info.manifest.valid)
        return info; // the status line says the set is damaged (or needs a newer OptiScaler) when it is chosen
    if (const std::string refusal = EngineRules::GpuRefusal(gpuName, info.manifest.kind, vendorId); !refusal.empty())
    {
        info.filesLine = EngineRules::GpuLine(info.manifest.kind, refusal);
        info.greyed = true;
        info.gpuReason = true;
        return info;
    }
    const auto probe = EngineRules::ProbeFilesFrom(root.parent_path(), info.manifest,
                                                   EngineRules::WeightsNumber(info.manifest, weightsName));
    info.files = probe.state;
    info.filesLine = EngineRules::FilesFromLine(info.manifest, probe.state);
    info.greyed = probe.state != EngineRules::FilesState::Ok;
    return info;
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
    in.manifestNewer = s.manifestNewer;
    in.gpuRefusal = s.gpuRefusal;
    in.checking = s.checking.load();
    in.checkedBytes = s.checked.load();
    in.totalBytes = s.total;
    in.damagedFile = s.damaged;
    in.filesRefusal = s.filesRefusal;
    in.filesFrom = s.manifest.filesFrom;
    in.hostVersion = s.manifest.hostVersion;
    in.dllFailed = s.dllFailed;
    in.dllReason = s.dllReason;
    in.createReason = Route().FailureReason();
    in.failedEarlier = Route().FailedEarlier();
    in.engineRunning = EngineRunning();
    return in;
}
} // namespace DlssNr::Engine
