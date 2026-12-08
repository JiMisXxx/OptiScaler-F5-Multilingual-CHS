// x64 MSVC: cl /std:c++20 /EHsc /W4 /WX /O2 tests/nr_engine_router_smoke.cpp
// Engine sets (OptiScaler/dlssnr/DlssNr_EngineRouter.h) with stub backends: which backend a pass goes to, that a feature is
// released by the one that made it, the fallback after a failed create (and the retry), the Reuse cadence on VitEvery = 2
// and its off switch at 1, a saved result whose list was discarded is not reused, devices handed over once.
#include "../OptiScaler/dlssnr/DlssNr_EngineRouter.h"

#include <algorithm>
#include <cstdio>

using namespace DlssNr::EngineRouter;
using DlssNr::EngineRules::SaveState;

static int failures = 0;
#define CHECK(c)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            printf("FAIL line %d: %s\n", __LINE__, #c);                                                                \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

// Stub backends
static int g_nextFeature = 0x1000;
static int g_engineCreates, g_fwdCreates, g_engineEvals, g_fwdEvals, g_engineReleases, g_fwdReleases;
static bool g_engineCreateFails = false, g_configureFails = false, g_engineEvalFails = false;
static int g_reuseMode = 0;               // what the plugin was last asked for
static std::vector<int> g_modes;          // the mode of every engine evaluation
static int g_configuredWeights = -1;
static std::wstring g_configuredDir;
static const char* g_error = "";

static void* __cdecl EngineCreate(const wchar_t*, const wchar_t*, ID3D12Device*, ID3D12GraphicsCommandList*, void*,
                                  unsigned, unsigned, int, float, int, float, float, float, int, int)
{
    ++g_engineCreates;
    return g_engineCreateFails ? nullptr : (void*) (intptr_t) (g_nextFeature += 0x10);
}
static void* __cdecl FwdCreate(const wchar_t*, const wchar_t*, ID3D12Device*, ID3D12GraphicsCommandList*, void*, unsigned,
                               unsigned, int, float, int, float, float, float, int, int)
{
    ++g_fwdCreates;
    return (void*) (intptr_t) (g_nextFeature += 0x10);
}
static int __cdecl EngineEval(ID3D12GraphicsCommandList*, void*, void*, ID3D12Resource*, ID3D12Resource*,
                              ID3D12Resource*, ID3D12Resource*, unsigned, unsigned, unsigned, unsigned, unsigned,
                              unsigned, unsigned, unsigned, unsigned, unsigned, int, int, float, int, float, float, float,
                              int, float, float)
{
    ++g_engineEvals;
    g_modes.push_back(g_reuseMode);
    return g_engineEvalFails ? 0 : 1;
}
static int __cdecl FwdEval(ID3D12GraphicsCommandList*, void*, void*, ID3D12Resource*, ID3D12Resource*, ID3D12Resource*,
                           ID3D12Resource*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                           unsigned, unsigned, int, int, float, int, float, float, float, int, float, float)
{
    ++g_fwdEvals;
    return 1;
}
static void __cdecl EngineRelease(void*) { ++g_engineReleases; }
static void __cdecl FwdRelease(void*) { ++g_fwdReleases; }
static const char* EngineError() { return g_error; }
static int ConfigureStub(const wchar_t* dir, int weights)
{
    g_configuredDir = dir;
    g_configuredWeights = weights;
    return g_configureFails ? 0 : 1;
}
static void SetReuseStub(int mode) { g_reuseMode = mode; }
static int g_releasedDevices = 0;
static void ReleaseDeviceStub(ID3D12Device*) { ++g_releasedDevices; }
static int g_retireCalls = 0;
static unsigned long long g_retireTicket = 0; // what the stub hands out (0 = nothing set aside)
static unsigned long long RetireIdleStub(ID3D12Device*, unsigned, unsigned)
{
    ++g_retireCalls;
    return g_retireTicket;
}

// The save watcher: tests choose what happens to the list
static std::shared_ptr<std::atomic<int>> g_watched;
static bool g_watcherWorks = true;
static int g_addRefs = 0;
static bool Watcher(ID3D12GraphicsCommandList*, const std::shared_ptr<std::atomic<int>>& state)
{
    g_watched = state;
    return g_watcherWorks;
}
static void AddRef(ID3D12Device*) { ++g_addRefs; }

static void Setup(Router& r, bool latched = true, bool ready = true)
{
    r.SetForwarder({ FwdCreate, FwdEval, FwdRelease, nullptr });
    Plugin p;
    p.create = EngineCreate;
    p.evaluate = EngineEval;
    p.release = EngineRelease;
    p.error = EngineError;
    p.configure = ConfigureStub;
    p.setReuse = SetReuseStub;
    p.releaseDevice = ReleaseDeviceStub;
    p.retireIdle = RetireIdleStub;
    r.SetPlugin(p);
    r.SetWatcher(Watcher, AddRef);
    r.SetState(latched, ready, L"C:\\pack\\nvfp4");
}

static void* CreateOn(Router& r, int preset, ID3D12Device* device = nullptr)
{
    return r.Create(L"", L"", device, nullptr, nullptr, 1280, 720, preset, 1.f, 0, 1.f, 1.f, -1.f, 0, 0);
}
static int Eval(Router& r, void* feature, int reset = 0)
{
    return r.Evaluate(nullptr, feature, nullptr, nullptr, nullptr, nullptr, nullptr, 2560, 1440, 2560, 1440, 2560, 1440,
                      0, 0, 0, 0, 0, reset, 1.f, 0, 1.f, 1.f, -1.f, 0, 0.f, 0.f);
}
static void Reset()
{
    g_engineCreates = g_fwdCreates = g_engineEvals = g_fwdEvals = g_engineReleases = g_fwdReleases = 0;
    g_engineCreateFails = g_configureFails = g_engineEvalFails = false;
    g_reuseMode = 0;
    g_modes.clear();
    g_watched.reset();
    g_watcherWorks = true;
    g_addRefs = 0;
    g_releasedDevices = 0;
    g_error = "";
}

// Two plugins at once (an NVFP4 set and an INT8 set, each with its own copy of its DLL): the stubs count per plugin
template <int N> struct PluginStub
{
    static inline int creates = 0, evals = 0, releases = 0, setReuseCalls = 0, releasedDevices = 0, retireCalls = 0,
                      freed = 0;
    static inline std::vector<int> modes;
    static inline int mode = 0;
    static inline unsigned long long ticket = 0;
    static inline bool failEvals = false;
    static inline std::vector<void*> made;
    static void Reset()
    {
        creates = evals = releases = setReuseCalls = releasedDevices = retireCalls = freed = 0;
        modes.clear();
        mode = 0;
        ticket = 0;
        failEvals = false;
        made.clear();
    }
    static void* __cdecl Create(const wchar_t*, const wchar_t*, ID3D12Device*, ID3D12GraphicsCommandList*, void*,
                                unsigned, unsigned, int, float, int, float, float, float, int, int)
    {
        ++creates;
        void* f = (void*) (intptr_t) (0x100000 * N + 0x10 * creates);
        made.push_back(f);
        return f;
    }
    static int __cdecl Eval(ID3D12GraphicsCommandList*, void* f, void*, ID3D12Resource*, ID3D12Resource*,
                            ID3D12Resource*, ID3D12Resource*, unsigned, unsigned, unsigned, unsigned, unsigned,
                            unsigned, unsigned, unsigned, unsigned, unsigned, int, int, float, int, float, float, float,
                            int, float, float)
    {
        // a plugin is only ever asked to run a feature it made
        if (std::find(made.begin(), made.end(), f) == made.end())
            ++failures;
        ++evals;
        modes.push_back(mode);
        return failEvals ? 0 : 1;
    }
    static void __cdecl Release(void* f)
    {
        if (std::find(made.begin(), made.end(), f) == made.end())
            ++failures;
        ++releases;
    }
    static int Configure(const wchar_t*, int) { return 1; }
    static void SetReuse(int m)
    {
        ++setReuseCalls;
        mode = m;
    }
    static void ReleaseDevice(ID3D12Device*) { ++releasedDevices; }
    static unsigned long long RetireIdle(ID3D12Device*, unsigned, unsigned)
    {
        ++retireCalls;
        return ticket;
    }
    static void FreeRetired(ID3D12Device*, unsigned long long) { ++freed; }
    static Plugin Make(bool reuse, bool holdsWeights = false)
    {
        Plugin p;
        p.create = Create;
        p.evaluate = Eval;
        p.release = Release;
        p.configure = Configure;
        p.setReuse = SetReuse;
        p.releaseDevice = ReleaseDevice;
        p.retireIdle = RetireIdle;
        p.freeRetired = FreeRetired;
        p.id = (uintptr_t) N;
        p.reuse = reuse;
        p.holdsWeights = holdsWeights;
        return p;
    }
};

int main()
{
    ID3D12Device* const dev = (ID3D12Device*) 0x1234;

    // Two plugins: a set switch leaves parked features of the old plugin, which still evaluate, release and free by
    // the plugin that made them; devices and tickets are told apart by plugin
    {
        Reset();
        PluginStub<1>::Reset();
        PluginStub<2>::Reset();
        Router r;
        r.SetForwarder({ FwdCreate, FwdEval, FwdRelease, nullptr });
        r.SetWatcher(Watcher, AddRef);
        const Plugin a = PluginStub<1>::Make(true), b = PluginStub<2>::Make(false);
        r.SetPlugin(a);
        r.SetState(true, true, L"C:\\pack\\nvfp4");
        PluginStub<1>::ticket = 5;
        void* fa = CreateOn(r, 1, dev);
        CHECK(PluginStub<1>::creates == 1 && r.FeaturesOnDevice(dev, 1) == 1);
        // the player switches to the INT8 set: the old feature is parked, a new one is made by the new plugin
        r.SetPlugin(b);
        r.SetState(true, true, L"C:\\pack\\int8");
        PluginStub<1>::ticket = 0;
        PluginStub<2>::ticket = 6;
        void* fb = CreateOn(r, 1, dev);
        CHECK(PluginStub<2>::creates == 1 && PluginStub<1>::creates == 1);
        CHECK(r.FeaturesOnDevice(dev, 1) == 1 && r.FeaturesOnDevice(dev, 2) == 1);
        CHECK(r.EngineFeatures() == 1 && r.AllEngineFeatures() == 2); // the menu counts the current plugin only
        // the parked feature of the old plugin is still evaluated by it, the new one by the new plugin
        r.SetHints({ 2, 0, false });
        CHECK(Eval(r, fa) == 1 && PluginStub<1>::evals == 1 && PluginStub<2>::evals == 0);
        CHECK(Eval(r, fb) == 1 && PluginStub<2>::evals == 1);
        // the plugin that can reuse is asked, the one that cannot never is (and never keeps a result)
        r.SetHints({ 2, 1, false });
        Eval(r, fa);
        Eval(r, fb);
        CHECK((PluginStub<1>::modes == std::vector<int> { 2, 1 }));
        CHECK((PluginStub<2>::modes == std::vector<int> { 0, 0 }) && PluginStub<2>::setReuseCalls == 0);
        CHECK(PluginStub<1>::setReuseCalls == 4); // before and after each of its two evaluations
        // devices: one entry per plugin and device
        const auto taken = r.TakeDevices();
        CHECK(taken.size() == 2 && taken[0].device == dev && taken[1].device == dev &&
              taken[0].plugin.id != taken[1].plugin.id);
        for (const auto& t : taken)
            CHECK(r.GiveBackDevice(t)); // both features are alive: handed back
        // tickets carry their plugin; dropping the old plugin's leaves the new one's
        CHECK(r.DropRetiredFor(dev, 1) >= 1);
        // the old plugin's feature goes: ITS device entry is idle, the new plugin's is not
        r.Release(fa);
        CHECK(PluginStub<1>::releases == 1 && PluginStub<2>::releases == 0);
        const auto idle = r.TakeIdleDevices();
        CHECK(idle.size() == 1 && idle[0].plugin.id == 1 && idle[0].plugin.releaseDevice == a.releaseDevice);
        CHECK(r.FeaturesOnDevice(dev, 2) == 1);
        r.Release(fb);
        CHECK(PluginStub<2>::releases == 1);
        const auto idle2 = r.TakeIdleDevices();
        CHECK(idle2.size() == 1 && idle2[0].plugin.id == 2);
        // buffers set aside by one plugin are freed by it
        for (const auto& t : r.TakeRetired())
            CHECK(t.plugin.id == 1 || t.plugin.id == 2);
        // a Base switch: nothing of either plugin is asked again, the forwarder runs
        r.SetState(false, false, L"");
        void* base = CreateOn(r, 1, dev);
        CHECK(!r.Owns(base) && PluginStub<1>::creates == 1 && PluginStub<2>::creates == 1);
        r.Release(base);
        CHECK(failures == 0);
    }
    // F9: a parked feature of an earlier plugin that fails does not turn the set that runs now into Base
    {
        Reset();
        PluginStub<1>::Reset();
        PluginStub<2>::Reset();
        Router r;
        r.SetForwarder({ FwdCreate, FwdEval, FwdRelease, nullptr });
        r.SetWatcher(Watcher, AddRef);
        r.SetPlugin(PluginStub<1>::Make(true));
        r.SetState(true, true, L"x");
        void* fa = CreateOn(r, 1, dev);
        r.SetPlugin(PluginStub<2>::Make(false));
        r.SetState(true, true, L"y");
        void* fb = CreateOn(r, 1, dev);
        PluginStub<1>::failEvals = true;
        CHECK(Eval(r, fa) == 0);
        CHECK(r.WouldRun() && !r.TakeEvalFailure() && !r.FailedEarlier());
        CHECK(Eval(r, fb) == 1 && r.WouldRun());
        // the current plugin's own failure still does
        PluginStub<2>::failEvals = true;
        CHECK(Eval(r, fb) == 0);
        CHECK(!r.WouldRun() && r.TakeEvalFailure() && r.FailedEarlier());
        // the features of the old plugin do not make the menu say the engine runs
        PluginStub<2>::failEvals = false;
        r.Release(fb);
        CHECK(r.EngineFeatures() == 0 && r.AllEngineFeatures() == 1);
        r.Release(fa);
    }
    // F5: a plugin that keeps every weights name on the GPU holds a create with other weights back until its objects of
    // the device are released; bounded, and never for the first create, the same weights, Base or a plugin that frees them
    {
        using namespace std::chrono;
        Reset();
        PluginStub<1>::Reset();
        Router r;
        r.SetForwarder({ FwdCreate, FwdEval, FwdRelease, nullptr });
        r.SetWatcher(Watcher, AddRef);
        r.SetPlugin(PluginStub<1>::Make(false, true));
        r.SetState(true, true, L"int8");
        const auto t0 = steady_clock::time_point(seconds(100));
        r.SetWeights(1);
        CHECK(!r.HoldCreate(dev, 1, t0)); // nothing of this plugin on the device yet
        void* a = CreateOn(r, 1, dev);
        CHECK(!r.HoldCreate(dev, 1, t0));   // the same weights: nothing to wait for
        CHECK(!r.HoldCreate(dev, 2, t0));   // Preset B is the forwarder's
        r.SetWeights(2);
        CHECK(!r.HoldCreate(dev, 0, t0));
        CHECK(r.HoldCreate(dev, 1, t0));    // other weights, the old ones are still there
        CHECK(r.HoldCreate(dev, 1, t0 + milliseconds(2900)));
        // the pipeline parks the feature and its device; the GPU finishes; the plugin releases the device
        const auto taken = r.TakeDevices();
        CHECK(taken.size() == 1 && r.HoldCreate(dev, 1, t0 + milliseconds(2950)));
        r.Release(a);
        CHECK(r.TakeIdleDevices().empty()); // already taken above
        CHECK(r.HoldCreate(dev, 1, t0 + milliseconds(2990))); // released the feature, not the device yet
        r.DeviceReleased(taken[0]);
        CHECK(!r.HoldCreate(dev, 1, t0 + milliseconds(3000)));
        void* b = CreateOn(r, 1, dev);       // weights 2 now
        CHECK(!r.HoldCreate(dev, 1, t0 + milliseconds(3100)) && r.HoldsGivenUp() == 0);
        // a device given back (a feature lives there) keeps what it holds
        r.SetWeights(3);
        const auto again = r.TakeDevices();
        CHECK(r.GiveBackDevice(again[0]) && r.HoldCreate(dev, 1, t0 + seconds(10)));
        // the hold is bounded: a feature that never goes does not stop the pass for ever
        CHECK(r.HoldCreate(dev, 1, t0 + seconds(12)));
        CHECK(!r.HoldCreate(dev, 1, t0 + seconds(14)) && r.HoldsGivenUp() == 1);
        CHECK(!r.HoldCreate(dev, 1, t0 + seconds(15)) && r.HoldsGivenUp() == 1); // counted once
        // not needed any more (same weights as held), a later need starts a new wait
        r.SetWeights(2);
        CHECK(!r.HoldCreate(dev, 1, t0 + seconds(16)));
        r.SetWeights(3);
        CHECK(r.HoldCreate(dev, 1, t0 + seconds(17)));
        // a hold that timed out or was interrupted (Neural Rendering turned off during it, so nobody asked) must not
        // leave its start time behind: the next change of weights gets its own full wait
        r.SetWeights(2);
        CHECK(!r.HoldCreate(dev, 1, t0 + seconds(30)));
        r.SetWeights(3);
        CHECK(r.HoldCreate(dev, 1, t0 + seconds(100)));                   // starts a hold
        CHECK(r.HoldCreate(dev, 1, t0 + seconds(100) + milliseconds(500)));
        // nobody asks for a minute (Neural Rendering off), then it is needed again
        CHECK(r.HoldCreate(dev, 1, t0 + seconds(160)));                   // a new wait, not the old one run out
        CHECK(r.HoldCreate(dev, 1, t0 + seconds(162)));
        CHECK(!r.HoldCreate(dev, 1, t0 + seconds(164)) && r.HoldsGivenUp() == 2);
        r.Release(b);
        // a plugin that frees its weights with the feature never holds
        Router q;
        q.SetForwarder({ FwdCreate, FwdEval, FwdRelease, nullptr });
        q.SetWatcher(Watcher, AddRef);
        q.SetPlugin(PluginStub<1>::Make(true, false));
        q.SetState(true, true, L"x");
        q.SetWeights(1);
        void* c = CreateOn(q, 1, dev);
        q.SetWeights(2);
        CHECK(!q.HoldCreate(dev, 1, t0));
        q.Release(c);
    }
    // Tickets: made by one plugin, freed by that plugin's function even after another one is current
    {
        Reset();
        PluginStub<1>::Reset();
        PluginStub<2>::Reset();
        Router r;
        r.SetForwarder({ FwdCreate, FwdEval, FwdRelease, nullptr });
        r.SetWatcher(Watcher, AddRef);
        r.SetPlugin(PluginStub<1>::Make(true));
        r.SetState(true, true, L"x");
        PluginStub<1>::ticket = 11;
        void* fa = CreateOn(r, 1, dev);
        r.SetPlugin(PluginStub<2>::Make(false));
        const auto tickets = r.TakeRetired();
        CHECK(tickets.size() == 1 && tickets[0].ticket == 11 && tickets[0].plugin.freeRetired == PluginStub<1>::FreeRetired);
        PluginStub<1>::ticket = 0;
        r.Release(fa);
    }

    // Base: not an engine set, or not ready -> the forwarder for every pass
    {
        Reset();
        Router r;
        Setup(r, false, false);
        void* f = CreateOn(r, 1);
        CHECK(g_fwdCreates == 1 && g_engineCreates == 0 && !r.Owns(f));
        CHECK(Eval(r, f) == 1 && g_fwdEvals == 1 && g_engineEvals == 0);
        r.Release(f);
        CHECK(g_fwdReleases == 1 && g_engineReleases == 0);
    }
    // Latched but still being checked (not ready): Base runs, then the engine once ready
    {
        Reset();
        Router r;
        Setup(r, true, false);
        void* f = CreateOn(r, 1);
        CHECK(g_fwdCreates == 1 && !r.Owns(f));
        r.SetState(true, true, L"C:\\pack\\nvfp4");
        void* g = CreateOn(r, 1, dev);
        CHECK(g_engineCreates == 1 && r.Owns(g) && r.EngineFeatures() == 1 && r.FeaturesOnDevice(dev, 0) == 1);
        // the old Base feature still goes to the forwarder
        CHECK(Eval(r, f) == 1 && g_fwdEvals == 1);
        r.Release(f);
        r.Release(g);
        CHECK(g_fwdReleases == 1 && g_engineReleases == 1 && r.EngineFeatures() == 0);
    }
    // Preset routing and the weights number
    {
        Reset();
        Router r;
        Setup(r);
        r.SetWeights(10);
        void* a = CreateOn(r, 1, dev);
        void* b = CreateOn(r, 2, dev);
        void* d = CreateOn(r, 0, dev);
        CHECK(r.Owns(a) && !r.Owns(b) && !r.Owns(d));
        CHECK(g_engineCreates == 1 && g_fwdCreates == 2);
        CHECK(g_configuredWeights == 10 && g_configuredDir == L"C:\\pack\\nvfp4");
        CHECK(g_addRefs == 1); // one reference per device, not per feature
        void* a2 = CreateOn(r, 1, dev);
        CHECK(g_addRefs == 1 && r.FeaturesOnDevice(dev, 0) == 2);
        r.Release(a);
        r.Release(a2);
        r.Release(b);
        r.Release(d);
        CHECK(g_engineReleases == 2 && g_fwdReleases == 2);
        const auto devices = r.TakeDevices();
        CHECK(devices.size() == 1 && devices[0].device == dev && r.TakeDevices().empty());
    }
    // A device taken while a feature lives on it is given back and reported again when the last feature goes
    {
        Reset();
        Router r;
        Setup(r);
        void* a = CreateOn(r, 1, dev);
        const auto taken = r.TakeDevices(); // what a park does while pass 1 is alive
        CHECK(taken.size() == 1 && r.FeaturesOnDevice(dev, 0) == 1);
        CHECK(r.TakeIdleDevices().empty());
        CHECK(r.GiveBackDevice(taken[0])); // the router owns the reference again
        CHECK(r.TakeIdleDevices().empty()); // a feature still lives there
        r.Release(a);
        const auto idle = r.TakeIdleDevices(); // released with the last feature
        CHECK(idle.size() == 1 && idle[0].device == dev && r.TakeIdleDevices().empty() && r.TakeDevices().empty());
        // noted again while the caller held it: the caller drops its own reference
        void* b = CreateOn(r, 1, dev);
        const auto again = r.TakeDevices();
        CHECK(again.size() == 1);
        void* c = CreateOn(r, 1, dev); // noted again (a new reference is taken)
        CHECK(!r.GiveBackDevice(again[0]));
        r.Release(b);
        r.Release(c);
    }
    // A ticket for set-aside buffers carries a reference on its device (the device may be destroyed before it is freed)
    {
        Reset();
        Router r;
        Setup(r);
        g_retireTicket = 7;
        const int refsBefore = g_addRefs;
        void* a = CreateOn(r, 1, dev); // one for the device, one for the ticket the create's retire call made
        CHECK(g_addRefs == refsBefore + 2);
        const auto tickets = r.TakeRetired();
        CHECK(tickets.size() == 1 && tickets[0].ticket == 7 && tickets[0].device == dev);
        g_retireTicket = 0;
        r.Release(a);
    }
    // When a device's engine objects are released, its tickets go with them: each one's reference is dropped by the
    // caller, and the tickets are not handed out again
    {
        Reset();
        Router r;
        Setup(r);
        g_retireTicket = 9;
        void* a = CreateOn(r, 1, dev); // makes one ticket on dev
        CHECK(r.DropRetiredFor(dev, 0) == 1);
        CHECK(r.DropRetiredFor(dev, 0) == 0 && r.TakeRetired().empty());
        g_retireTicket = 0;
        r.Release(a);
    }
    // A failed create asks the engine to set aside the buffers of its size at once
    {
        Reset();
        Router r;
        Setup(r);
        void* a = CreateOn(r, 1, dev);
        const int before = g_retireCalls;
        g_engineCreateFails = true;
        void* f = CreateOn(r, 1, dev);
        CHECK(!r.Owns(f) && g_retireCalls > before);
        g_engineCreateFails = false;
        r.Release(a);
        r.Release(f);
    }
    // A failed create: Base for that pass and for every one after it until the player tries again
    {
        Reset();
        Router r;
        Setup(r);
        g_engineCreateFails = true;
        g_error = "no memory. Nothing was shown.";
        void* f = CreateOn(r, 1, dev);
        CHECK(!r.Owns(f) && g_engineCreates == 1 && g_fwdCreates == 1);
        CHECK(r.FailedEarlier() && r.FailureReason() == g_error);
        g_engineCreateFails = false;
        void* g = CreateOn(r, 1, dev);
        CHECK(!r.Owns(g) && g_engineCreates == 1); // not tried again
        r.Retry();
        r.SetState(true, true, L"C:\\pack\\nvfp4"); // the page's try again
        void* h = CreateOn(r, 1, dev);
        CHECK(r.Owns(h) && g_engineCreates == 2 && !r.FailedEarlier());
        r.Release(h);
        r.Release(f);
        r.Release(g);
    }
    // Configure failing counts as a failed create
    {
        Reset();
        Router r;
        Setup(r);
        g_configureFails = true;
        void* f = CreateOn(r, 1, dev);
        CHECK(!r.Owns(f) && g_engineCreates == 0 && r.FailedEarlier());
        r.Release(f);
    }
    // Reuse cadence, VitEvery = 2: save (slot 0), reuse (slot 1), save (slot 2)...
    {
        Reset();
        Router r;
        Setup(r);
        void* f = CreateOn(r, 1, dev);
        for (long long slot = 0; slot < 6; ++slot)
        {
            r.SetHints({ 2, slot, false });
            CHECK(Eval(r, f) == 1);
        }
        // 2 = save, 1 = reuse
        CHECK((g_modes == std::vector<int> { 2, 1, 2, 1, 2, 1 }));
        CHECK(g_reuseMode == 0); // nothing leaks into the next call
        const auto c = r.GetCounters();
        CHECK(c.saves == 3 && c.reuses == 3 && c.plain == 0);
        r.Release(f);
    }
    // VitEvery = 1: never saves, never reuses, no watcher work at all
    {
        Reset();
        Router r;
        Setup(r);
        void* f = CreateOn(r, 1, dev);
        for (long long slot = 0; slot < 4; ++slot)
        {
            r.SetHints({ 1, slot, false });
            Eval(r, f);
        }
        CHECK((g_modes == std::vector<int> { 0, 0, 0, 0 }));
        CHECK(!g_watched && r.GetCounters().saves == 0);
        r.Release(f);
    }
    // A saved result whose list was discarded is not reused: the next evaluation computes and saves again
    {
        Reset();
        Router r;
        Setup(r);
        void* f = CreateOn(r, 1, dev);
        r.SetHints({ 2, 0, false });
        Eval(r, f); // save
        auto first = g_watched;
        CHECK(first && first->load() == (int) SaveState::Pending);
        first->store((int) SaveState::Discarded); // the list was reset without being executed
        r.SetHints({ 2, 1, false });
        Eval(r, f); // would be a reuse; must save instead
        CHECK((g_modes == std::vector<int> { 2, 2 }));
        // and when the list did execute, the next one reuses
        g_watched->store((int) SaveState::Done);
        r.SetHints({ 2, 3, false });
        Eval(r, f);
        CHECK(g_modes.back() == 1);
        r.Release(f);
    }
    // No watcher (the list hooks are off): saved results are never reused
    {
        Reset();
        Router r;
        Setup(r);
        g_watcherWorks = false;
        void* f = CreateOn(r, 1, dev);
        for (long long slot = 0; slot < 4; ++slot)
        {
            r.SetHints({ 2, slot, false });
            Eval(r, f);
        }
        CHECK((g_modes == std::vector<int> { 2, 2, 2, 2 }));
        r.Release(f);
    }
    // A forced full frame (Reuse detail, edit cache) and a reset frame
    {
        Reset();
        Router r;
        Setup(r);
        void* f = CreateOn(r, 1, dev);
        r.SetHints({ 2, 0, false });
        Eval(r, f); // save
        r.SetHints({ 2, 1, true });
        Eval(r, f); // forced: compute, keep nothing
        r.SetHints({ 2, 3, false });
        Eval(r, f, 1); // reset: save
        CHECK((g_modes == std::vector<int> { 2, 0, 2 }));
        r.Release(f);
    }
    // A failed evaluation forgets the saved result
    {
        Reset();
        Router r;
        Setup(r);
        void* f = CreateOn(r, 1, dev);
        r.SetHints({ 2, 0, false });
        Eval(r, f);
        g_engineEvalFails = true;
        g_error = "device lost";
        r.SetHints({ 2, 1, false });
        CHECK(Eval(r, f) == 0 && r.LastError() == "device lost");
        g_engineEvalFails = false;
        r.SetHints({ 2, 3, false });
        Eval(r, f);
        CHECK(g_modes.back() == 2); // saves again instead of reusing what was lost
        r.ClearLastEngineCall();
        CHECK(r.LastError().empty());
        r.Release(f);
    }
    // A Base call after an engine failure shows its own text, not the engine's old one (and the failure reason stays)
    {
        Reset();
        Router r;
        Setup(r);
        void* f = CreateOn(r, 1, dev);
        void* base = CreateOn(r, 2, dev); // Preset B: the forwarder
        g_engineEvalFails = true;
        g_error = "engine words";
        CHECK(Eval(r, f) == 0 && r.LastError() == "engine words");
        g_engineEvalFails = false;
        CHECK(Eval(r, base) == 1);
        CHECK(r.LastError().empty()); // the forwarder reports nothing here: no stale engine text
        CHECK(r.FailureReason() == "engine words");
        r.Release(f);
        r.Release(base);
    }
    // An engine evaluation that fails is said once (TakeEvalFailure), the engine stops being used (WouldRun false) and the
    // next create goes to the forwarder; the session is not marked failed
    {
        Reset();
        Router r;
        Setup(r);
        void* f = CreateOn(r, 1, dev);
        CHECK(r.WouldRun() && !r.TakeEvalFailure());
        r.ClearEvalFailure();
        g_engineEvalFails = true;
        g_error = "device lost";
        CHECK(Eval(r, f) == 0);
        CHECK(r.TakeEvalFailure() && !r.TakeEvalFailure());
        CHECK(!r.WouldRun());
        g_engineEvalFails = false;
        r.Release(f);
        const int engineBefore = g_engineCreates;
        void* g = CreateOn(r, 1, dev);
        CHECK(g_engineCreates == engineBefore && !r.Owns(g)); // the DLL's own kernels now
        r.Release(g);
    }
    // The hook before an engine create runs only for a create the engine takes, and the device is already counted
    {
        Reset();
        Router r;
        Setup(r);
        static int hooks = 0;
        hooks = 0;
        r.SetBeforeEngine(+[]() { ++hooks; });
        void* base = CreateOn(r, 2, dev); // Preset B: the forwarder
        CHECK(hooks == 0);
        void* f = CreateOn(r, 1, dev);
        CHECK(hooks == 1 && r.Owns(f));
        r.Release(f);
        r.Release(base);
        // retired buffers are handed over once
        CHECK(r.TakeRetired().empty());
    }
    // Ten set switches: engine -> Base -> engine ..., every feature released by the backend that made it
    {
        Reset();
        Router r;
        Setup(r);
        for (int i = 0; i < 10; ++i)
        {
            const bool engine = (i % 2) == 0;
            r.SetState(engine, engine, L"C:\\pack\\nvfp4");
            void* f = CreateOn(r, 1, dev);
            CHECK(r.Owns(f) == engine);
            r.SetHints({ 2, 0, false });
            Eval(r, f);
            r.Release(f);
        }
        CHECK(g_engineCreates == 5 && g_fwdCreates == 5 && g_engineReleases == 5 && g_fwdReleases == 5);
        CHECK(r.EngineFeatures() == 0 && g_addRefs == 1);
    }

    printf(failures ? "nr_engine_router_smoke: %d FAILED\n" : "nr_engine_router_smoke: OK\n", failures);
    return failures ? 1 : 0;
}
