#pragma once
// Live kernel sets: [DlssNr] KernelSet, the folders in OptiScaler\nr_kernels. The forwarder
// (nvngx.dll_dlssnr.dll) applies a set around our own create; this says which one and keeps what it answered for the
// menu. The rules are in DlssNr_KernelSetRules.h.
//
// The set is changed only with Neural Rendering off. What the creates use is the LATCHED set: it follows the setting
// whenever the render path sees Neural Rendering off or the player flipped the switch since it last looked, and stays
// put while it is on, so a profile load or an ini edit cannot give one pass another set.
#include <Config.h>
#include <dlssnr/DlssNr_KernelSetRules.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>

namespace DlssNr::KernelSet
{
// OptiScaler\nr_kernels, beside the other OptiScaler folders
inline std::filesystem::path Root()
{
    return std::filesystem::path(Config::Instance()->MainDllPath.value()) / L"nr_kernels";
}

using SelectFn = int (*)(const wchar_t*);
using StateFn = int (*)();
using ReasonFn = int (*)(char*, int);
using WeightsFn = int (*)(int);
using RetryFn = void (*)();
using SmFn = int (*)();

struct Exports
{
    SelectFn select = nullptr;
    StateFn state = nullptr;
    ReasonFn reason = nullptr;
    WeightsFn weights =
        nullptr;             // what a create read for Model A / Model B (optional: only needed for the weights notes)
    RetryFn retry = nullptr; // read a refused set again (optional)
    SmFn sm = nullptr;       // the GPU architecture the forwarder checked (optional)
    bool Available() const { return select != nullptr && state != nullptr && reason != nullptr; }
};

// What the last create did, for the menu (the render thread writes it, the menu thread reads it)
struct Snapshot
{
    int state = 0;
    std::string reason;
    std::string builtWith; // kernel set the last create was asked for, empty = Base
    bool featureBuilt = false;
    bool createFailed = false; // the last create returned no feature
    int sm = 0;
    // What the last creates served under the applied set, per model (A, B): 0 nothing read, 1 the kernel set's own
    // weights, 2 a chosen Model weights set, 3 the kernel set's own because the chosen set has no usable file for it
    int weights[2] = { 0, 0 };
};

inline std::mutex g_mutex;
inline Snapshot g_snapshot;
inline Exports g_exports; // set by Load; stays empty with an older forwarder
inline KernelSetRules::Latch g_latch;
inline std::atomic<unsigned> g_switchEpoch { 0 };

inline void Load(HMODULE forwarder)
{
    Exports e;
    e.select = (SelectFn) GetProcAddress(forwarder, "dlssnr_kernels_select");
    e.state = (StateFn) GetProcAddress(forwarder, "dlssnr_kernels_state");
    e.reason = (ReasonFn) GetProcAddress(forwarder, "dlssnr_kernels_reason");
    e.weights = (WeightsFn) GetProcAddress(forwarder, "dlssnr_kernels_weights");
    e.retry = (RetryFn) GetProcAddress(forwarder, "dlssnr_kernels_retry");
    e.sm = (SmFn) GetProcAddress(forwarder, "dlssnr_kernels_sm");
    std::lock_guard<std::mutex> lock(g_mutex);
    g_exports = e;
}

inline Exports CurrentExports()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_exports;
}

// "Base" in the ini means Base unless the player has an ordinary set folder called Base: the pack of the DLL's own
// kernels (host_kernels=1 in its set.txt) is not one. Looked at again at most every two seconds, only when the setting
// says Base.
inline void NoteBaseFolder(const std::string& configured)
{
    static ULONGLONG at = 0;
    if (!KernelSetRules::EqualsNoCase(configured, "Base"))
        return;
    const ULONGLONG now = GetTickCount64();
    if (at != 0 && now - at < 2000)
        return;
    at = now;
    bool ordinary = false;
    std::error_code ec;
    const auto path = Root() / L"Base" / L"set.txt";
    if (std::filesystem::is_regular_file(path, ec))
    {
        std::ifstream in(path, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (text.size() > 64 * 1024)
            text.resize(64 * 1024);
        ordinary = text.find("host_kernels=1") == std::string::npos && text.find("format=1") != std::string::npos;
    }
    KernelSetRules::g_baseNameMeansBase = !ordinary;
}

// The player flipped the Neural Rendering switch (the menu's checkbox, its toggle key, a preset). The next look at the
// setting latches it, even when on and off came within one frame.
inline void NoteSwitch() { g_switchEpoch.fetch_add(1, std::memory_order_relaxed); }

using KernelSetRules::LatchResult;

// True when a look at the setting would do something (see Latch): the caller reads the set's recipe only then
inline bool LatchDue(bool nrOn)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return KernelSetRules::LatchDue(g_latch, nrOn, g_switchEpoch.load(std::memory_order_relaxed));
}

// Called by the render path wherever it builds or runs Neural Rendering. `nrOn` is the player's switch; `recipeHash` is
// the hash of the set's set.txt as read now (a second edit of the same set is another set).
inline LatchResult Latch(bool nrOn, const std::string& configured, const std::string& recipeHash = std::string())
{
    NoteBaseFolder(configured);
    std::lock_guard<std::mutex> lock(g_mutex);
    return KernelSetRules::LatchStep(g_latch, nrOn, g_switchEpoch.load(std::memory_order_relaxed), configured,
                                     recipeHash);
}

// The recipe the latched set had when it was latched
inline std::string LatchedHash()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_latch.valid ? g_latch.hash : std::string();
}

// The set Neural Rendering is latched to (empty = Base). Before the first look: what the setting says.
inline std::string Latched(const std::string& configured)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_latch.valid ? g_latch.set : KernelSetRules::Effective(configured);
}

// Hands the forwarder the set the next feature creates use (before every create, like the weights). `latched` is the
// effective set name, empty for Base. An older forwarder has no kernel sets: nothing is selected.
inline std::string Select(const std::string& latched)
{
    const Exports e = CurrentExports();
    if (!e.Available())
    {
        static bool said = false;
        if (!latched.empty() && !said)
        {
            said = true;
            LOG_WARN("DLSS-NR: Kernel sets need the forwarder from this build (nvngx.dll_dlssnr.dll); Base is used");
        }
        return latched;
    }
    const auto dir = latched.empty() ? std::wstring() : (Root() / string_to_wstring(latched)).wstring();
    e.select(dir.c_str());
    return latched;
}

// After a create: what the forwarder did with the set, for the menu. createOk false = no feature came back.
inline void Refresh(const std::string& builtWith, bool createOk)
{
    const Exports e = CurrentExports();
    if (!e.Available())
        return;
    Snapshot s;
    s.state = e.state();
    char text[512] {};
    if (e.reason(text, (int) sizeof(text)) > 0)
        s.reason = text;
    if (e.weights)
        for (int m = 0; m < 2; m++)
            s.weights[m] = e.weights(m);
    if (e.sm)
        s.sm = e.sm();
    s.builtWith = builtWith;
    s.featureBuilt = true;
    s.createFailed = !createOk;
    std::lock_guard<std::mutex> lock(g_mutex);
    g_snapshot = std::move(s);
}

inline Snapshot Current()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_snapshot;
}

// How many times the player asked for a set to be tried again (part of the rebuild key: see KernelSetRules::BuiltKey)
inline std::atomic<unsigned> g_retries { 0 };
inline unsigned RetryCount() { return g_retries.load(std::memory_order_relaxed); }

// The player asked for a refused set to be read again
inline void Retry()
{
    g_retries.fetch_add(1, std::memory_order_relaxed);
    const Exports e = CurrentExports();
    if (e.retry)
        e.retry();
}

// Where kernel sets do not apply (native Vulkan, DirectX 11 without DirectX 12): said once in the log
inline void NoteUnsupportedApi(const char* api, const std::string& latched)
{
    static std::string said;
    if (latched.empty() || said == api)
        return;
    said = api;
    LOG_WARN("DLSS-NR: Kernel set '{}' is not applied: kernel sets work in DirectX 12 games only ({}); Base runs",
             latched, api);
}

// Loads the forwarder's exports for the menu when the model has not been started yet (defined in DlssNr_Dx12.cpp)
bool ProbeForwarder();

// The model DLL in use, from its PE header (size of image, time stamp, checksum), read once; known = false when the
// file is not there or cannot be read (defined in DlssNr_Dx12.cpp)
struct ModelId
{
    bool known = false;
    unsigned long long size = 0, stamp = 0, checksum = 0;
};
ModelId ModelDllId();
} // namespace DlssNr::KernelSet
