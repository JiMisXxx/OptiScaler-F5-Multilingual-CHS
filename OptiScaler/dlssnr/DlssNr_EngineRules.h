#pragma once
// Engine sets: a folder in OptiScaler\nr_kernels whose set.txt says engine=nvfp4, engine=int8 or engine=fp8 is not
// applied to the model DLL by the forwarder. It holds its own plugin DLL that runs Model A for the passes on Preset A.
// The kind (what the engine computes in) decides which GPU may run it, whether the ViT bottleneck can be reused and the
// words the player reads. Plain rules, no config and no ImGui, so tests/nr_engine_rules_smoke.cpp runs them: the
// manifest, which weights names it offers, which GPU it refuses, which pass the engine runs, how often the ViT
// bottleneck is reused, and the words of the status lines.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace DlssNr::EngineRules
{
struct File
{
    std::string path; // relative to the set's folder, forward slashes
    unsigned long long size = 0;
    uint32_t crc = 0;
};

// What an engine set computes in. The pack folder inside the set is named like the kind.
enum class Kind
{
    Nvfp4 = 0, // 4-bit weights, RTX 50
    Int8 = 1,  // 8-bit integer, RTX 30 and newer
    Fp8 = 2    // 8-bit float, RTX 30 and newer
};

inline const char* KindName(Kind k) { return k == Kind::Int8 ? "int8" : k == Kind::Fp8 ? "fp8" : "nvfp4"; }
inline const char* KindLabel(Kind k) { return k == Kind::Int8 ? "INT8" : k == Kind::Fp8 ? "FP8" : "NVFP4"; }
inline const char* KindGpuNeed(Kind k) { return k == Kind::Nvfp4 ? "an RTX 50 GPU" : "an RTX 30 or newer GPU"; }
// Only the 4-bit plan hands the plugin its ViT launches by name, so only it can skip them
inline bool KindHasReuse(Kind k) { return k == Kind::Nvfp4; }

inline bool KindFromName(std::string_view name, Kind& out)
{
    if (name == "nvfp4")
        out = Kind::Nvfp4;
    else if (name == "int8")
        out = Kind::Int8;
    else if (name == "fp8")
        out = Kind::Fp8;
    else
        return false;
    return true;
}

struct Manifest
{
    bool valid = false;
    std::string error; // why not valid, in plain words
    std::string name;
    std::string engine; // "nvfp4", "int8" or "fp8"
    Kind kind = Kind::Nvfp4;
    std::string dll;    // plain file name of the plugin, one of the listed files
    std::string source;
    std::vector<std::pair<std::string, int>>
        weights; // the names the weights combo lists, and the set number each means
    std::vector<File> files;
};

inline std::string_view Trim(std::string_view s)
{
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r'))
        s.remove_suffix(1);
    return s;
}

inline bool EqualsNoCase(std::string_view a, std::string_view b)
{
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](char l, char r)
                      { return std::tolower((unsigned char) l) == std::tolower((unsigned char) r); });
}

// A relative path inside the set's folder: no drive, no leading separator, no ".." or "." part, no control characters.
// Returns the path with forward slashes, empty if it is not acceptable.
inline std::string SafeRelativePath(std::string_view raw)
{
    std::string path(raw);
    std::replace(path.begin(), path.end(), '\\', '/');
    if (path.empty() || path.size() > 200 || path.front() == '/' || path.back() == '/' ||
        path.find(':') != std::string::npos || path.find_first_of("*?\"<>|") != std::string::npos)
        return {};
    for (char c : path)
        if ((unsigned char) c < 32)
            return {};
    size_t at = 0;
    while (at <= path.size())
    {
        const size_t next = path.find('/', at);
        const std::string_view part = std::string_view(path).substr(at, next == std::string::npos ? next : next - at);
        if (part.empty() || part == "." || part == ".." || part.back() == ' ' || part.back() == '.')
            return {};
        if (next == std::string::npos)
            break;
        at = next + 1;
    }
    return path;
}

// A plain name: letters, digits, space, '-', '_', '+', '(' , ')' and '.' (not at the end), nothing a path could be
// built from
inline bool PlainName(std::string_view name)
{
    if (name.empty() || name.size() > 40 || name.front() == ' ' || name.back() == ' ' || name.back() == '.' ||
        name.find("..") != std::string_view::npos)
        return false;
    return std::all_of(name.begin(), name.end(),
                       [](char c)
                       {
                           return std::isalnum((unsigned char) c) || c == ' ' || c == '-' || c == '_' || c == '.' ||
                                  c == '(' || c == ')' || c == '+';
                       });
}

inline bool ParseUnsigned(std::string_view text, unsigned long long& out, int base = 10)
{
    text = Trim(text);
    if (text.empty())
        return false;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), out, base);
    return r.ec == std::errc() && r.ptr == text.data() + text.size();
}

// True when the manifest asks for an engine (the forwarder never sees such a set)
inline bool IsEngineManifest(std::string_view text)
{
    size_t at = 0;
    while (at < text.size())
    {
        size_t end = text.find('\n', at);
        if (end == std::string_view::npos)
            end = text.size();
        const std::string_view line = Trim(text.substr(at, end - at));
        at = end + 1;
        const size_t eq = line.find('=');
        if (eq != std::string_view::npos && EqualsNoCase(Trim(line.substr(0, eq)), "engine") &&
            !Trim(line.substr(eq + 1)).empty())
            return true;
    }
    return false;
}

// set.txt of an engine set: key=value lines, '#' starts a comment line.
//   format=1  name=...  engine=nvfp4|int8|fp8  engine_dll=<plugin DLL file name>  source=...
//   weights.<Name>=<set number>     the names the weights combo lists while this set is chosen
//   file.<n>=<relative path>|<size>|<CRC32 in hex>   every file of the set, the plugin DLL included
inline Manifest ParseManifest(std::string_view text)
{
    Manifest m;
    auto fail = [&](const std::string& why)
    {
        m.valid = false;
        m.error = why;
        return m;
    };
    int format = 0;
    size_t at = 0;
    while (at < text.size())
    {
        size_t end = text.find('\n', at);
        if (end == std::string_view::npos)
            end = text.size();
        const std::string_view line = Trim(text.substr(at, end - at));
        at = end + 1;
        if (line.empty() || line.front() == '#')
            continue;
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos)
            return fail("a line without '='");
        const std::string key(Trim(line.substr(0, eq)));
        const std::string value(Trim(line.substr(eq + 1)));
        if (key == "format")
        {
            unsigned long long v = 0;
            if (!ParseUnsigned(value, v) || v != 1)
                return fail("unknown manifest format");
            format = 1;
        }
        else if (key == "name")
            m.name = value;
        else if (key == "engine")
            m.engine = value;
        else if (key == "engine_dll")
            m.dll = value;
        else if (key == "source")
            m.source = value;
        else if (key.rfind("weights.", 0) == 0)
        {
            const std::string label = key.substr(8);
            unsigned long long number = 0;
            if (!PlainName(label) || !ParseUnsigned(value, number) || number > 13)
                return fail("a weights line that is not usable");
            m.weights.emplace_back(label, (int) number);
        }
        else if (key.rfind("file.", 0) == 0)
        {
            const size_t bar1 = value.find('|');
            const size_t bar2 = bar1 == std::string::npos ? bar1 : value.find('|', bar1 + 1);
            if (bar2 == std::string::npos)
                return fail("a file line that is not usable");
            File f;
            f.path = SafeRelativePath(value.substr(0, bar1));
            unsigned long long crc = 0;
            if (f.path.empty() || !ParseUnsigned(value.substr(bar1 + 1, bar2 - bar1 - 1), f.size) ||
                !ParseUnsigned(value.substr(bar2 + 1), crc, 16) || crc > 0xFFFFFFFFull)
                return fail("a file line that is not usable");
            f.crc = (uint32_t) crc;
            m.files.push_back(std::move(f));
        }
        // other keys (format notes, gpu, ...) are for people
    }
    if (format != 1)
        return fail("no manifest format");
    if (!KindFromName(m.engine, m.kind))
        return fail("unknown engine");
    if (!PlainName(m.name) || m.dll.empty() || m.dll.find_first_of("\\/:") != std::string::npos ||
        SafeRelativePath(m.dll).empty() ||
        !EqualsNoCase(m.dll.substr(m.dll.size() >= 4 ? m.dll.size() - 4 : 0), ".dll"))
        return fail("the engine DLL name is not usable");
    if (m.weights.empty() || m.files.empty())
        return fail("no weights or no files");
    for (size_t i = 0; i < m.weights.size(); ++i)
        for (size_t j = i + 1; j < m.weights.size(); ++j)
            if (EqualsNoCase(m.weights[i].first, m.weights[j].first))
                return fail("a weights name twice");
    bool dllListed = false;
    for (size_t i = 0; i < m.files.size(); ++i)
    {
        dllListed = dllListed || EqualsNoCase(m.files[i].path, m.dll);
        for (size_t j = i + 1; j < m.files.size(); ++j)
            if (EqualsNoCase(m.files[i].path, m.files[j].path))
                return fail("a file twice");
    }
    if (!dllListed)
        return fail("the engine DLL is not among the files");
    m.valid = true;
    return m;
}

// The weights set number a [DlssNr] WeightsSetA value means in this set. An empty or unknown value runs the first
// listed name (Original); `known` is false for an unknown non-empty one so the menu can say so.
inline int WeightsNumber(const Manifest& m, const std::string& chosen, bool* known = nullptr)
{
    if (known)
        *known = true;
    for (const auto& w : m.weights)
        if (EqualsNoCase(w.first, chosen))
            return w.second;
    if (known && !chosen.empty())
        *known = false;
    for (const auto& w : m.weights)
        if (EqualsNoCase(w.first, "Original"))
            return w.second;
    return m.weights.empty() ? 0 : m.weights.front().second;
}

// The name of the entry the combo shows as chosen ("" when the value is not one of them)
inline std::string WeightsListed(const Manifest& m, const std::string& chosen)
{
    for (const auto& w : m.weights)
        if (EqualsNoCase(w.first, chosen))
            return w.first;
    return {};
}

// The generation of a GPU the engine cannot run on, by its name: "RTX 20" / "RTX 30" / "RTX 40" / "GTX". NVFP4 needs an
// RTX 50; INT8 and FP8 run on RTX 30, 40 and 50 (code for compute capability 8.6 runs on 30 and 40, 12.0 on 50). Empty
// for a GPU that may run it (workstation cards, names this does not know), so an unknown name is still tried.
inline std::string GpuRefusal(const std::string& adapterName, Kind kind = Kind::Nvfp4)
{
    std::string n;
    for (char c : adapterName)
        n += (char) std::toupper((unsigned char) c);
    if (n.find("GTX") != std::string::npos)
        return "GTX";
    size_t at = n.find("RTX ");
    if (at == std::string::npos)
        return {};
    at += 4;
    // "RTX 2000 Ada", "RTX 4000 Ada" ...: the number is the model, the generation is Ada (RTX 40)
    if (n.find(" ADA") != std::string::npos)
        return kind == Kind::Nvfp4 ? "RTX 40" : std::string();
    if (at + 4 <= n.size() && std::isdigit((unsigned char) n[at]) && std::isdigit((unsigned char) n[at + 1]) &&
        std::isdigit((unsigned char) n[at + 2]) && std::isdigit((unsigned char) n[at + 3]))
    {
        const int family = (n[at] - '0') * 10 + (n[at + 1] - '0');
        if (family == 20 || (kind == Kind::Nvfp4 && (family == 30 || family == 40)))
            return "RTX " + std::to_string(family);
    }
    return {};
}

// What the engine plugin or the host says when a feature could not be made, in plain words (after "Base is running: ")
inline std::string ReasonText(const std::string& raw, Kind kind = Kind::Nvfp4)
{
    const std::string label = KindLabel(kind);
    auto has = [&](const char* text)
    {
        std::string low;
        for (char c : raw)
            low += (char) std::tolower((unsigned char) c);
        return low.find(text) != std::string::npos;
    };
    // The driver's own entry points missing is an old driver; an NVAPI call that failed is not (it could be anything),
    // and a decimal HRESULT 2147942414 is 0x8007000E, out of memory
    if (has("entry points") || has("cuda-on-d3d12"))
        return "the GPU driver is too old for " + label + ". Update the driver";
    if (has("memory") || has("e_outofmemory") || has("0x8007000e") || has("2147942414"))
        return "not enough free GPU memory for " + label;
    if (has("allocation limit"))
        return "too many different Model resolutions were tried for " + label;
    if (has("nvapi status"))
        return "the GPU driver refused an " + label + " call (" + std::string(Trim(raw.substr(0, 120))) + ")";
    if (has("no kernels") || has("sm_") || has("architecture"))
        return "this GPU has no " + label + " kernels";
    std::string text = raw;
    const std::string tail = " Nothing was shown.";
    const size_t cut = text.find(tail);
    if (cut != std::string::npos)
        text.erase(cut, tail.size());
    while (!text.empty() && (text.back() == ' ' || text.back() == '\n' || text.back() == '\r'))
        text.pop_back();
    return text.empty() ? label + " could not start" : text;
}

// Which passes the engine runs: Preset A (1) of a set that is latched and ready. Every other pass runs the DLL's own
// kernels through the forwarder.
inline bool PassUsesEngine(bool engineSetLatched, bool engineReady, unsigned preset)
{
    return engineSetLatched && engineReady && preset == 1;
}

// Does any of the first `passes` passes run on the engine (the surfaces are shared by every pass: they must be readable
// by the engine when one of them is on Preset A, not only the first). presetOf(pass) is that pass's preset.
template <class PresetFn>
inline bool AnyPassUsesEngine(bool engineSetLatched, bool engineReady, unsigned passes, PresetFn presetOf)
{
    for (unsigned pass = 0; pass < passes; ++pass)
        if (PassUsesEngine(engineSetLatched, engineReady, (unsigned) presetOf(pass)))
            return true;
    return false;
}

inline std::string PresetName(unsigned preset)
{
    if (preset == 0)
        return "Default";
    if (preset == 1)
        return "Preset A";
    if (preset == 2)
        return "Preset B";
    return "Preset " + std::to_string(preset);
}

// One line per pass that does not run on the engine ("Pass 2 uses Preset B: the DLL's own kernels run for it")
inline std::vector<std::string> PassLines(const std::vector<unsigned>& presets)
{
    std::vector<std::string> lines;
    for (size_t i = 0; i < presets.size(); ++i)
        if (presets[i] != 1)
            lines.push_back("Pass " + std::to_string(i + 1) + " uses " + PresetName(presets[i]) +
                            ": the DLL's own kernels run for it");
    return lines;
}

// Reuse bottleneck, per evaluation, for an engine feature: what the plugin is asked (nr_engine_set_reuse)
enum class ReuseMode
{
    Off = 0,   // compute, keep nothing (VitEvery = 1, or a frame that must be a full one)
    Reuse = 1, // skip the ViT run, restore the kept result
    Save = 2   // compute and keep the result for the next evaluation
};

// `every` is [DlssNr] VitEvery (1 or 2), `slot` the frame number shared by every pass of a frame (the same cadence as
// the DLL's own Reuse bottleneck: a pass computes when slot % every == 0), `forcedFull` a frame that must compute and
// keep nothing (Reuse detail or the edit cache runs), `saveUsable` the last saved result was recorded on a list that
// was submitted (or is still pending), and `skipsInARow` how many evaluations in a row reused already. A reset frame
// always computes and saves; the plugin repeats these checks itself.
inline ReuseMode ChooseReuse(unsigned every, long long slot, bool reset, bool forcedFull, bool saveUsable,
                             unsigned skipsInARow)
{
    if (every < 1)
        every = 1;
    if (every > 2)
        every = 2;
    if (forcedFull || every <= 1)
        return ReuseMode::Off;
    const bool due = slot >= 0 && slot % every == 0;
    if (reset || due || !saveUsable || skipsInARow + 1 >= every)
        return ReuseMode::Save;
    return ReuseMode::Reuse;
}

// Where a saved result stands: the list it was recorded on is pending, was submitted, or was discarded (reset without
// being executed) -- a discarded one is never restored
enum class SaveState
{
    None = 0,
    Pending = 1,
    Done = 2,
    Discarded = 3
};
inline bool SaveUsable(SaveState s) { return s == SaveState::Pending || s == SaveState::Done; }

inline uint32_t Crc32Update(uint32_t crc, const uint8_t* data, size_t size)
{
    static const auto table = []
    {
        std::array<uint32_t, 256> t {};
        for (uint32_t i = 0; i < 256; ++i)
        {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    for (size_t i = 0; i < size; ++i)
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return crc;
}

// Reads a file once and checks its size and CRC32 against the manifest. Returns false (and why) when it does not match.
inline bool CheckFile(const std::filesystem::path& file, const File& entry, std::atomic<bool>& cancel)
{
    std::error_code ec;
    if (std::filesystem::file_size(file, ec) != entry.size || ec)
        return false;
    std::ifstream in(file, std::ios::binary);
    if (!in)
        return false;
    std::vector<uint8_t> buffer(1u << 20);
    uint32_t crc = 0xFFFFFFFFu;
    while (in && !cancel)
    {
        in.read(reinterpret_cast<char*>(buffer.data()), (std::streamsize) buffer.size());
        const auto got = (size_t) in.gcount();
        if (got == 0)
            break;
        crc = Crc32Update(crc, buffer.data(), got);
    }
    return !cancel && (crc ^ 0xFFFFFFFFu) == entry.crc;
}

// What the page shows for an engine set. The generic lines (not DirectX 12, Neural Rendering off, set changed while on)
// are KernelSetRules::StatusFor's.
struct EngineInput
{
    Kind kind = Kind::Nvfp4;
    std::string dllName = "nr_engine_nvfp4.dll"; // the set's plugin, for "is missing or would not load"
    std::string name;                            // the latched set, "NVFP4 (RTX 50)"
    bool manifestOk = true;
    std::string gpuName;    // the adapter, for "Active: ... on RTX 5070 Ti"
    std::string gpuRefusal; // GpuRefusal(adapter)
    bool checking = false;  // the files are being read
    int checkedFiles = 0;
    int totalFiles = 0;
    std::string damagedFile;  // the first file that does not match the manifest
    bool dllFailed = false;   // the plugin is missing or would not load
    std::string createReason; // the plugin's reason when the last create failed
    bool failedEarlier = false;
    bool featureBuilt = false;
    bool engineRunning = false;  // the last create of an engine pass came back
    bool anyPassOnEngine = true; // at least one pass is on Preset A
};

// The Reuse bottleneck line of the page for the kind of the set
inline std::string ReuseLine(Kind kind)
{
    if (KindHasReuse(kind))
        return "Reuse bottleneck: follows Performance > Reuse (every 2nd frame at most), with this set too.";
    return std::string("Reuse bottleneck: not available with ") + KindLabel(kind) +
           " (every frame runs the whole model).";
}

struct EngineStatus
{
    std::string text;
    int severity = 0; // 0 normal, 1 good, 2 warning, 3 error (the same order as KernelSetRules::Severity)
    bool retry = false;
};

inline EngineStatus StatusFor(const EngineInput& in)
{
    if (!in.manifestOk)
        return { "Base is running: the set's files are damaged. Copy the nr_kernels folder again", 2, true };
    if (!in.gpuRefusal.empty())
        return { std::string("Base is running: ") + KindLabel(in.kind) + " needs " + KindGpuNeed(in.kind) +
                     " (this is " + in.gpuRefusal + ")",
                 2, false };
    if (in.checking)
        return { "Checking files: " + std::to_string(in.checkedFiles) + " of " + std::to_string(in.totalFiles), 0,
                 false };
    if (!in.damagedFile.empty())
        return { "Base is running: " + in.damagedFile + " is damaged. Copy the nr_kernels folder again", 2, true };
    if (in.dllFailed)
        return { "Base is running: " + in.dllName + " is missing or would not load. Copy the nr_kernels folder again",
                 2, true };
    // A create that failed is not tried again until the player asks (the status keeps the reason; an unreadable one
    // falls back to the generic words)
    if (in.failedEarlier)
        return { in.createReason.empty()
                     ? std::string("Base is running: ") + KindLabel(in.kind) + " did not start properly last time."
                     : "Base is running: " + ReasonText(in.createReason, in.kind),
                 2, true };
    if (in.featureBuilt && !in.anyPassOnEngine)
        return { std::string("No pass runs Preset A: ") + KindLabel(in.kind) + " is not used", 2, false };
    if (!in.featureBuilt || !in.engineRunning)
        return { "Restarting Neural Rendering", 0, false };
    return { "Active: " + in.name + (in.gpuName.empty() ? std::string() : " on " + in.gpuName), 1, false };
}
} // namespace DlssNr::EngineRules
