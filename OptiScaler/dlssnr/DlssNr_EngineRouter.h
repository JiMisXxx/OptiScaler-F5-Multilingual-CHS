#pragma once
// Engine sets: which of the two model backends a feature belongs to. The render path calls ONE create
// / evaluate / release; these decide per call. A pass on Preset A of a latched, ready engine set goes to the engine
// plugin (nr_engine_nvfp4.dll); every other pass, and a pass the engine could not create, goes to the forwarder as
// before. A feature is released by the backend that made it. Plain code with function pointers for both backends, no
// config and no D3D12 headers, so tests/nr_engine_router_smoke.cpp runs it with stubs.
//
// Reuse bottleneck for an engine feature follows [DlssNr] VitEvery: the plugin is told, before each evaluation, to
// compute and keep the ViT result, to reuse the kept one, or to do neither (DlssNr_EngineRules.h ChooseReuse). A kept
// result is only reused while the command list it was recorded on has not been discarded (reset without being
// executed): the watcher below reports that, and without a watcher a kept result is never reused.

#include "DlssNr_EngineRules.h"

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace DlssNr::EngineRouter
{
using CreateFn = void*(__cdecl*) (const wchar_t*, const wchar_t*, ID3D12Device*, ID3D12GraphicsCommandList*, void*,
                                  unsigned int, unsigned int, int, float, int, float, float, float, int, int);
using EvaluateFn = int(__cdecl*)(ID3D12GraphicsCommandList*, void*, void*, ID3D12Resource*, ID3D12Resource*,
                                 ID3D12Resource*, ID3D12Resource*, unsigned int, unsigned int, unsigned int,
                                 unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                                 unsigned int, int, int, float, int, float, float, float, int, float, float);
using ReleaseFn = void(__cdecl*)(void*);

struct Forwarder
{
    CreateFn create = nullptr;
    EvaluateFn evaluate = nullptr;
    ReleaseFn release = nullptr;
    const char* (*error)() = nullptr; // the forwarder's account of the last failure (may be null)
};

struct Plugin
{
    CreateFn create = nullptr;
    EvaluateFn evaluate = nullptr;
    ReleaseFn release = nullptr;
    const char* (*error)() = nullptr;
    int (*configure)(const wchar_t* packDir, int weightSet) = nullptr;
    void (*setReuse)(int mode) = nullptr;
    void (*releaseDevice)(ID3D12Device*) = nullptr;
    // Optional: sets aside the buffers of Model resolutions no feature uses any more (returns a ticket, 0 = nothing)
    // and frees what a ticket set aside once the GPU is done with every list recorded before it was handed out
    unsigned long long (*retireIdle)(ID3D12Device*, unsigned keep, unsigned recent) = nullptr;
    void (*freeRetired)(ID3D12Device*, unsigned long long ticket) = nullptr;
    bool Usable() const { return create && evaluate && release && configure && setReuse; }
};

// What the render path knows about the evaluation it is about to make
struct EvalHints
{
    unsigned int every = 1;  // [DlssNr] VitEvery
    long long slot = -1;     // the frame number, the same for every pass of a frame
    bool forcedFull = false; // Reuse detail or the edit cache runs: compute every time, keep nothing
};

// Tells when the list a result was kept on is discarded. Returns false when that cannot be watched (the command list
// hooks are not on): the kept result is then never reused.
using SaveWatcher = bool (*)(ID3D12GraphicsCommandList*, const std::shared_ptr<std::atomic<int>>&);
// Takes one more reference on a device the engine made a feature on (and gives it back with the matching release)
using DeviceRef = void (*)(ID3D12Device*);
// Called just before the first thing of a create that will run the engine (the safe start's marker, DlssNr_SafeStart.h)
using BeforeEngine = void (*)();

struct Counters
{
    unsigned engineCreates = 0, forwarderCreates = 0, engineFallbacks = 0;
    unsigned engineEvaluates = 0, forwarderEvaluates = 0;
    unsigned engineReleases = 0, forwarderReleases = 0;
    unsigned saves = 0, reuses = 0, plain = 0;
};

// A ticket for buffers the engine set aside on a device (Plugin::retireIdle). The router took a reference on the device
// for it (the DeviceRef given to SetWatcher): whoever takes the ticket frees the buffers, then releases that reference.
struct Retired
{
    ID3D12Device* device = nullptr;
    unsigned long long ticket = 0;
};

// The router never holds its lock across a call into the engine or the forwarder: a create or an evaluation can take a
// long time, and the menu reads these answers every frame.
class Router
{
  public:
    void SetForwarder(const Forwarder& f)
    {
        std::lock_guard<std::mutex> lock(_m);
        _fwd = f;
    }
    void SetPlugin(const Plugin& p)
    {
        std::lock_guard<std::mutex> lock(_m);
        _plugin = p;
    }
    void SetWatcher(SaveWatcher w, DeviceRef addRef)
    {
        std::lock_guard<std::mutex> lock(_m);
        _watcher = w;
        _addRef = addRef;
    }
    void SetBeforeEngine(BeforeEngine f)
    {
        std::lock_guard<std::mutex> lock(_m);
        _before = f;
    }
    // The latched set is an engine set, and whether the engine may run now (files checked, plugin loaded, no refusal)
    void SetState(bool engineSetLatched, bool ready, const std::wstring& packDir)
    {
        std::lock_guard<std::mutex> lock(_m);
        _latched = engineSetLatched;
        _ready = ready && _plugin.Usable();
        _packDir = packDir;
    }
    void SetWeights(int number)
    {
        std::lock_guard<std::mutex> lock(_m);
        _weights = number;
    }
    void SetHints(const EvalHints& h)
    {
        std::lock_guard<std::mutex> lock(_m);
        _hints = h;
    }
    // The engine could not make a feature or run one: Base is used from now on until the player tries again (SetState)
    void NoteFailure(const std::string& why)
    {
        std::lock_guard<std::mutex> lock(_m);
        NoteFailureLocked(why);
    }
    void Retry()
    {
        std::lock_guard<std::mutex> lock(_m);
        _reason.clear();
        _failedEarlier = false;
        _evalFailed = false;
    }
    // True once after an engine evaluation failed (the frame passes through unchanged, Base is built next)
    bool TakeEvalFailure()
    {
        std::lock_guard<std::mutex> lock(_m);
        const bool was = _evalFailed;
        _evalFailed = false;
        return was;
    }
    void ClearEvalFailure()
    {
        std::lock_guard<std::mutex> lock(_m);
        _evalFailed = false;
    }
    // Would a pass on Preset A run on the engine now (the surfaces are made for it)
    bool WouldRun()
    {
        std::lock_guard<std::mutex> lock(_m);
        return _latched && _ready && !_failedEarlier;
    }

    void* Create(const wchar_t* snippet, const wchar_t* data, ID3D12Device* device, ID3D12GraphicsCommandList* cmd,
                 void* caps, unsigned int w, unsigned int h, int preset, float intensity, int style, float structure,
                 float tone, float skin, int autoMask, int uiCorrection)
    {
        Plugin plugin;
        Forwarder fwd;
        BeforeEngine before = nullptr;
        DeviceRef addRef = nullptr;
        std::wstring pack;
        int weights = 0;
        bool useEngine = false;
        bool insertedDevice = false;
        {
            std::lock_guard<std::mutex> lock(_m);
            useEngine = EngineRules::PassUsesEngine(_latched, _ready, (unsigned) preset);
            plugin = _plugin;
            fwd = _fwd;
            before = _before;
            addRef = _addRef;
            pack = _packDir;
            weights = _weights;
            // The device is noted BEFORE the create: a create that fails half way can leave objects of the engine on
            // it, and the caller releases them behind the fence (TakeDevices)
            if (useEngine && device != nullptr && _devices.insert(device).second)
                insertedDevice = true;
        }
        if (useEngine)
        {
            if (insertedDevice && addRef)
                addRef(device);
            if (before)
                before();
            void* feature = nullptr;
            std::string failure;
            if (!plugin.configure(pack.c_str(), weights))
                failure = ErrorOf(plugin.error);
            else if ((feature = plugin.create(snippet, data, device, cmd, caps, w, h, preset, intensity, style,
                                              structure, tone, skin, autoMask, uiCorrection)) == nullptr)
                failure = ErrorOf(plugin.error);
            std::lock_guard<std::mutex> lock(_m);
            if (feature != nullptr)
            {
                Feature f;
                f.device = device;
                _features[feature] = f;
                _everRan = true;
                ++_counters.engineCreates;
                RetireLocked(device);
                return feature;
            }
            NoteFailureLocked(failure);
            ++_counters.engineFallbacks;
            ++_counters.forwarderCreates;
            // A create that failed half way may have left buffers behind: whatever the plugin keeps for a size that
            // no live feature of this device uses is set aside (it is freed behind the fence, like after a resize)
            RetireLocked(device);
        }
        else
        {
            std::lock_guard<std::mutex> lock(_m);
            ++_counters.forwarderCreates;
            // The DLL's own call: its failure text is the one to show, not an engine failure of earlier
            _lastEngineCall = false;
            _lastError.clear();
        }
        return fwd.create ? fwd.create(snippet, data, device, cmd, caps, w, h, preset, intensity, style, structure,
                                       tone, skin, autoMask, uiCorrection)
                          : nullptr;
    }

    int Evaluate(ID3D12GraphicsCommandList* cmd, void* feature, void* caps, ID3D12Resource* color,
                 ID3D12Resource* depth, ID3D12Resource* motion, ID3D12Resource* output, unsigned int width,
                 unsigned int height, unsigned int guideW, unsigned int guideH, unsigned int motionW,
                 unsigned int motionH, unsigned int depthBX, unsigned int depthBY, unsigned int motionBX,
                 unsigned int motionBY, int depthInverted, int reset, float intensity, int style, float structure,
                 float tone, float skin, int autoMask, float mvX, float mvY)
    {
        Plugin plugin;
        Forwarder fwd;
        EngineRules::ReuseMode mode = EngineRules::ReuseMode::Off;
        {
            std::lock_guard<std::mutex> lock(_m);
            auto it = _features.find(feature);
            if (it == _features.end())
            {
                ++_counters.forwarderEvaluates;
                fwd = _fwd;
                _lastEngineCall = false; // see Create: a later Base failure must not show an old engine text
                _lastError.clear();
            }
            else
            {
                Feature& f = it->second;
                const auto state = f.save ? (EngineRules::SaveState) f.save->load() : EngineRules::SaveState::None;
                mode = EngineRules::ChooseReuse(_hints.every, _hints.slot, reset != 0, _hints.forcedFull,
                                                EngineRules::SaveUsable(state), f.skips);
                plugin = _plugin;
                ++_counters.engineEvaluates;
            }
        }
        if (!plugin.evaluate)
            return fwd.evaluate
                       ? fwd.evaluate(cmd, feature, caps, color, depth, motion, output, width, height, guideW, guideH,
                                      motionW, motionH, depthBX, depthBY, motionBX, motionBY, depthInverted, reset,
                                      intensity, style, structure, tone, skin, autoMask, mvX, mvY)
                       : 0;
        plugin.setReuse((int) mode);
        const int result =
            plugin.evaluate(cmd, feature, caps, color, depth, motion, output, width, height, guideW, guideH, motionW,
                            motionH, depthBX, depthBY, motionBX, motionBY, depthInverted, reset, intensity, style,
                            structure, tone, skin, autoMask, mvX, mvY);
        plugin.setReuse(0); // nothing leaks into the next call
        const std::string error = result != 1 ? ErrorOf(plugin.error) : std::string();
        std::lock_guard<std::mutex> lock(_m);
        _lastEngineCall = true;
        auto it = _features.find(feature);
        if (result != 1)
        {
            _lastError = error;
            // This frame passes through; from now on Base runs (the next create goes to the forwarder). Neural
            // Rendering itself stays on.
            NoteFailureLocked(error);
            _evalFailed = true;
            if (it != _features.end())
            {
                it->second.save.reset();
                it->second.skips = 0;
            }
            return result;
        }
        _lastError.clear();
        if (it == _features.end())
            return result;
        Feature& f = it->second;
        if (mode == EngineRules::ReuseMode::Reuse)
        {
            f.skips++;
            ++_counters.reuses;
        }
        else if (mode == EngineRules::ReuseMode::Save)
        {
            f.skips = 0;
            f.save = std::make_shared<std::atomic<int>>((int) EngineRules::SaveState::Pending);
            if (!_watcher || !_watcher(cmd, f.save))
                f.save->store((int) EngineRules::SaveState::Discarded); // cannot be watched: never reused
            ++_counters.saves;
        }
        else
        {
            f.skips = 0;
            f.save.reset();
            ++_counters.plain;
        }
        return result;
    }

    void Release(void* feature)
    {
        Plugin plugin;
        Forwarder fwd;
        ID3D12Device* device = nullptr;
        bool mine = false;
        {
            std::lock_guard<std::mutex> lock(_m);
            auto it = _features.find(feature);
            mine = it != _features.end();
            if (mine)
            {
                device = it->second.device;
                _features.erase(it);
                ++_counters.engineReleases;
                plugin = _plugin;
            }
            else
            {
                ++_counters.forwarderReleases;
                fwd = _fwd;
            }
        }
        if (!mine)
        {
            if (fwd.release)
                fwd.release(feature);
            return;
        }
        plugin.release(feature);
        std::lock_guard<std::mutex> lock(_m);
        RetireLocked(device); // the size this feature had may be unused now
    }

    bool Owns(void* feature)
    {
        std::lock_guard<std::mutex> lock(_m);
        return _features.count(feature) != 0;
    }
    // Engine features alive on a device: the engine's kernels and weights of that device are only released at zero
    size_t FeaturesOnDevice(ID3D12Device* device)
    {
        std::lock_guard<std::mutex> lock(_m);
        return FeaturesOnLocked(device);
    }
    // Features the engine made that are alive (a parked one counts until its release runs)
    size_t EngineFeatures()
    {
        std::lock_guard<std::mutex> lock(_m);
        return _features.size();
    }
    // The devices an engine feature was made on, handed over once (each had one reference taken); the caller releases
    // the engine's objects of each (nr_engine_release_device) when the GPU is done with the last list that used them
    std::vector<ID3D12Device*> TakeDevices()
    {
        std::lock_guard<std::mutex> lock(_m);
        std::vector<ID3D12Device*> out(_devices.begin(), _devices.end());
        _devices.clear();
        return out;
    }
    // The caller took a device (TakeDevices) but an engine feature lives on it: it is handed back, so the engine's
    // objects of it are released when the last feature goes. True when the router now owns the caller's reference;
    // false when the device was noted again meanwhile (that noting holds one) and the caller drops its own.
    bool GiveBackDevice(ID3D12Device* device)
    {
        std::lock_guard<std::mutex> lock(_m);
        return _devices.insert(device).second;
    }
    // The noted devices no engine feature lives on any more, handed over once like TakeDevices (a reference each). The
    // caller releases them as soon as the feature that was last is released, which is when the GPU is done with it.
    std::vector<ID3D12Device*> TakeIdleDevices()
    {
        std::lock_guard<std::mutex> lock(_m);
        std::vector<ID3D12Device*> out;
        for (auto it = _devices.begin(); it != _devices.end();)
            if (FeaturesOnLocked(*it) == 0)
            {
                out.push_back(*it);
                it = _devices.erase(it);
            }
            else
                ++it;
        return out;
    }
    // Buffers of Model resolutions set aside since the last call (each ticket carries a reference on its device that
    // the caller releases after the free): the caller frees each behind the fence (Plugin::freeRetired) once the GPU is
    // done with the lists recorded before now
    std::vector<Retired> TakeRetired()
    {
        std::lock_guard<std::mutex> lock(_m);
        std::vector<Retired> out;
        out.swap(_retired);
        return out;
    }
    // The retire tickets of one device, taken out of the list (the caller released the device's engine objects, so
    // the tickets are void): the number is how many references on the device the caller drops
    size_t DropRetiredFor(ID3D12Device* device)
    {
        std::lock_guard<std::mutex> lock(_m);
        size_t n = 0;
        for (auto it = _retired.begin(); it != _retired.end();)
            if (it->device == device)
            {
                ++n;
                it = _retired.erase(it);
            }
            else
                ++it;
        return n;
    }
    // The model failure line: the engine's own words after an engine failure, otherwise the forwarder's
    std::string LastError()
    {
        Forwarder fwd;
        {
            std::lock_guard<std::mutex> lock(_m);
            if (_lastEngineCall && !_lastError.empty())
                return _lastError;
            fwd = _fwd;
        }
        return ErrorOf(fwd.error);
    }
    void ClearLastEngineCall()
    {
        std::lock_guard<std::mutex> lock(_m);
        _lastEngineCall = false;
        _lastError.clear();
    }

    // For the status line
    std::string FailureReason()
    {
        std::lock_guard<std::mutex> lock(_m);
        return _reason;
    }
    bool FailedEarlier()
    {
        std::lock_guard<std::mutex> lock(_m);
        return _failedEarlier;
    }
    bool EverRan()
    {
        std::lock_guard<std::mutex> lock(_m);
        return _everRan;
    }
    Counters GetCounters()
    {
        std::lock_guard<std::mutex> lock(_m);
        return _counters;
    }
    Plugin GetPlugin()
    {
        std::lock_guard<std::mutex> lock(_m);
        return _plugin;
    }

  private:
    struct Feature
    {
        ID3D12Device* device = nullptr;
        std::shared_ptr<std::atomic<int>> save; // where the kept ViT result stands (EngineRules::SaveState)
        unsigned int skips = 0;                 // evaluations in a row that reused it
    };
    static std::string ErrorOf(const char* (*error)())
    {
        const char* text = error ? error() : nullptr;
        return text ? text : "";
    }
    void NoteFailureLocked(const std::string& why)
    {
        _reason = why;
        _failedEarlier = true;
        _ready = false;
    }
    size_t FeaturesOnLocked(ID3D12Device* device) const
    {
        size_t n = 0;
        for (const auto& f : _features)
            n += f.second.device == device ? 1 : 0;
        return n;
    }
    // Sets aside the buffers of resolutions no live feature of the device needs (see Plugin::retireIdle)
    void RetireLocked(ID3D12Device* device)
    {
        if (!_plugin.retireIdle || device == nullptr)
            return;
        const unsigned long long ticket = _plugin.retireIdle(device, (unsigned) FeaturesOnLocked(device) + 1u, 8u);
        if (ticket == 0)
            return;
        // The device must outlive the ticket: a reference goes with it
        if (_addRef)
            _addRef(device);
        _retired.push_back({ device, ticket });
    }

    std::mutex _m;
    Forwarder _fwd;
    Plugin _plugin;
    SaveWatcher _watcher = nullptr;
    DeviceRef _addRef = nullptr;
    BeforeEngine _before = nullptr;
    bool _latched = false;
    bool _ready = false;
    std::wstring _packDir;
    int _weights = 0;
    EvalHints _hints;
    std::map<void*, Feature> _features;
    std::set<ID3D12Device*> _devices;
    std::vector<Retired> _retired;
    std::string _reason, _lastError;
    bool _failedEarlier = false, _lastEngineCall = false, _everRan = false, _evalFailed = false;
    Counters _counters;
};
} // namespace DlssNr::EngineRouter
