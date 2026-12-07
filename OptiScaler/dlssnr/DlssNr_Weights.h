#pragma once
// [DlssNr] WeightsSetA / WeightsSetB: weight set folders for the two Neural Rendering models (Preset A, Preset B).
// The forwarder (nvngx.dll_dlssnr.dll) serves the files; this only says where they are.
#include <Config.h>
#include <dlssnr/DlssNr_WeightsOutcome.h>
#include <dlssnr/DlssNr_WeightsRules.h>
#include <misc/CustomProviders.h>

#include <atomic>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>

namespace DlssNr::Weights
{
// OptiScaler\nr_weights, beside the other OptiScaler folders (custom, plugins)
inline std::filesystem::path Root()
{
    return std::filesystem::path(Config::Instance()->MainDllPath.value()) / L"nr_weights";
}

// The chosen set's folder, or empty for the DLL's own weights. A name that is not a plain folder name is ignored.
inline std::filesystem::path Folder(const std::string& name)
{
    if (name.empty() || !CustomProviders::IsValidName(name))
        return {};
    return Root() / string_to_wstring(name);
}

// The forwarder's exports (dlssnr_weights_select2, dlssnr_weights_select, dlssnr_weights_take_log); null with an
// older forwarder. select = the first version, one folder for both models.
using SelectFn = void (*)(const wchar_t*);
using Select2Fn = void (*)(const wchar_t*, const wchar_t*);
using TakeLogFn = int (*)(char*, int);

struct Exports
{
    Select2Fn select2 = nullptr;
    SelectFn select = nullptr;
    bool Available() const { return select2 != nullptr || select != nullptr; }
};

// dlssnr_weights_outcome(model B?) of the forwarder, null with an older one. Both graphics paths load the same
// forwarder file, so one pointer serves the menu; forwarderLoaded tells "an older forwarder" from "no forwarder yet".
using OutcomeFn = int (*)(int);
inline std::atomic<OutcomeFn> g_outcomeFn { nullptr };
inline std::atomic<bool> g_forwarderLoaded { false };
inline std::atomic<bool> g_selectAvailable { false }; // the forwarder has dlssnr_weights_select2 or _select
inline std::atomic<bool> g_isPort { false };          // the vendor-neutral DLL (exports dlssnr_backend_id): no sets

// The sets last handed to the forwarder (Select), by model. The forwarder's outcome belongs to those; the setting may
// have moved on since (Neural Rendering off or paused), and then the outcome says nothing about it.
inline std::mutex g_handedMutex;
inline std::string g_handedA, g_handedB;

// What the last read of a model's set got, as the menu and the Status page say it: only for the set the setting names
// now and the forwarder was given (otherwise None).
inline WeightsOutcome::Kind Outcome(bool modelA, const std::string& currentSet)
{
    {
        std::lock_guard<std::mutex> lock(g_handedMutex);
        if (currentSet.empty() || currentSet != (modelA ? g_handedA : g_handedB))
            return WeightsOutcome::Kind::None;
    }
    const OutcomeFn fn = g_outcomeFn.load();
    return fn != nullptr ? (WeightsOutcome::Kind) fn(modelA ? 0 : 1) : WeightsOutcome::Kind::None;
}

// A set that has only a difference file for this model, with a forwarder that has the select export but not the outcome
// one (it cannot read the file either): the menu says the forwarder from this release is needed.
inline bool NeedsNewerForwarderFor(bool setHasFullFile, bool setHasAnyFile)
{
    return g_forwarderLoaded.load() && g_selectAvailable.load() && !g_isPort.load() && g_outcomeFn.load() == nullptr &&
           setHasAnyFile && !setHasFullFile;
}

// Set by Select: the chosen sets cannot be served (old forwarder, or none); the menu says so
inline std::atomic<bool> g_needsNewForwarder { false };

inline void Load(Exports& exports, HMODULE forwarder)
{
    exports.select2 = (Select2Fn) GetProcAddress(forwarder, "dlssnr_weights_select2");
    exports.select = (SelectFn) GetProcAddress(forwarder, "dlssnr_weights_select");
    g_outcomeFn = (OutcomeFn) GetProcAddress(forwarder, "dlssnr_weights_outcome");
    g_forwarderLoaded = true;
    g_selectAvailable = exports.Available();
    g_isPort = GetProcAddress(forwarder, "dlssnr_backend_id") != nullptr;
    if (!exports.Available()) // no weights exports: a set chosen later cannot be served; the card says so at once
        g_needsNewForwarder = true;
}

inline std::wstring Dir(const std::string& set, const char* api)
{
    const auto dir = Folder(set).wstring();
    if (!set.empty() && dir.empty())
        LOG_WARN("DLSS-NR{}: Model weights '{}' is not a folder name; the DLL's own weights are used", api, set);
    return dir;
}

// Hands the forwarder the sets the next feature create reads, one per model (both APIs: it watches the model DLL
// either way). An older forwarder has one folder for both models (WeightsRules::OldForwarderCanServe); sets it cannot
// serve are not selected at all, both models run stock, and g_needsNewForwarder says so.
inline void Select(const Exports& exports, const std::string& setA, const std::string& setB, const char* api)
{
    {
        std::lock_guard<std::mutex> lock(g_handedMutex);
        g_handedA = setA;
        g_handedB = setB;
    }
    g_needsNewForwarder = !exports.Available(); // stays set without exports; the card shows it only with a set
    if (exports.select2 != nullptr)
    {
        const auto dirA = Dir(setA, api);
        const auto dirB = Dir(setB, api);
        exports.select2(dirA.c_str(), dirB.c_str());
        return;
    }
    if (exports.select == nullptr)
    {
        if (!setA.empty() || !setB.empty())
        {
            LOG_WARN("DLSS-NR{}: Model weights need the forwarder from this release (nvngx.dll_dlssnr.dll); "
                     "the DLL's own weights are used",
                     api);
        }
        return;
    }

    WeightsRules::Models onlySet;
    const std::string& single = setA.empty() ? setB : setA;
    if (setA.empty() != setB.empty() && !Folder(single).empty())
    {
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(Folder(single), ec))
            WeightsRules::NoteFile(onlySet, wstring_to_string(entry.path().filename().wstring()));
    }
    std::string set;
    if (!WeightsRules::OldForwarderCanServe(setA, setB, onlySet, set))
    {
        g_needsNewForwarder = true;
        LOG_WARN("DLSS-NR{}: This forwarder (nvngx.dll_dlssnr.dll) is too old for these Model A and Model B weights "
                 "('{}', '{}'); both models run the DLL's own weights. Use the forwarder from this release.",
                 api, setA, setB);
        exports.select(L"");
        return;
    }
    const auto dir = Dir(set, api);
    exports.select(dir.c_str());
}

// The forwarder's account of what each weights read got (stock or which file), into OptiScaler.log
inline void LogReads(TakeLogFn takeLog, const char* api)
{
    if (takeLog == nullptr)
        return;
    char text[4096] {};
    if (takeLog(text, (int) sizeof(text)) <= 0)
        return;
    std::string_view rest(text);
    while (!rest.empty())
    {
        const auto end = rest.find('\n');
        const auto line = rest.substr(0, end);
        if (!line.empty())
            LOG_INFO("DLSS-NR{} weights: {}", api, line);
        if (end == std::string_view::npos)
            break;
        rest.remove_prefix(end + 1);
    }
}
} // namespace DlssNr::Weights
