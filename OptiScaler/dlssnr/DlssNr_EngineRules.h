#pragma once

#include "DlssNr_Tr.h"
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
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace DlssNr::EngineRules
{
struct File
{
    std::string path; // relative to the set's folder (or to the files_from folder), forward slashes
    unsigned long long size = 0;
    uint32_t crc = 0;
    std::vector<int> weights; // needed only by these weights numbers; empty = every weights name needs it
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
// INT8 and FP8 keep the records of every weights name they ran on the GPU (hundreds of MB each) until their objects of
// the device are released, so a change of weights waits for the old ones to go (EngineRouter::Router::HoldCreate)
inline bool KindHoldsWeights(Kind k) { return k != Kind::Nvfp4; }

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
    std::string error;       // why not valid, in plain words
    bool needsNewer = false; // an engine kind or manifest format this OptiScaler does not know (not a damaged set)
    std::string name;
    std::string engine; // "nvfp4", "int8" or "fp8"
    Kind kind = Kind::Nvfp4;
    std::string dll;    // plain file name of the plugin, one of the listed files
    std::string source;
    std::string
        filesFrom; // a plain folder name in the OptiScaler folder that holds the set's files; empty = the set's own
    std::string hostVersion; // the host release the set's list and plugin were made for ("v0.10.3.2")
    std::vector<std::pair<std::string, int>>
        weights; // the names the weights combo lists, and the set number each means
    std::vector<File> files;

    unsigned long long TotalBytes() const
    {
        unsigned long long total = 0;
        for (const File& f : files)
            total += f.size;
        return total;
    }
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

// The "w=1,2" tag of a file line: the weights numbers (0 to 13, the same limit as the weights lines) that need the file
inline bool ParseWeightsTag(std::string_view tag, std::vector<int>& out)
{
    tag = Trim(tag);
    if (tag.rfind("w=", 0) != 0)
        return false;
    tag.remove_prefix(2);
    size_t at = 0;
    while (true)
    {
        const size_t comma = tag.find(',', at);
        unsigned long long n = 0;
        if (!ParseUnsigned(tag.substr(at, comma == std::string_view::npos ? comma : comma - at), n) || n > 13)
            return false;
        out.push_back((int) n);
        if (comma == std::string_view::npos)
            return true;
        at = comma + 1;
    }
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
//   format=1 or 2  name=...  engine=nvfp4|int8|fp8  engine_dll=<plugin DLL file name>  source=...
//   weights.<Name>=<set number>     the names the weights combo lists while this set is chosen
//   file.<n>=<relative path>|<size>|<CRC32 in hex>[|w=<n>,<n>]
//       every file of the set, the plugin DLL included. w= says which weights numbers need the file (none: all).
//   files_from=<folder>  host_version=<release>   the files are not in the set's folder but in this one folder of the
//       OptiScaler folder (a third party's, put there by the player); the plugin DLL stays in the set's folder and is
//       not listed. The DLL must answer the same host release (nr_engine_host_version).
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
            // 1 = the set holds its own files, 2 = the files are in a folder of the OptiScaler folder (files_from). An
            // OptiScaler from before files_from answers format 2 with "needs a newer OptiScaler" instead of calling the
            // set damaged; both are read here.
            if (!ParseUnsigned(value, v) || (v != 1 && v != 2))
            {
                fail("unknown manifest format");
                m.needsNewer = v > 2; // a later format of the same file: an older OptiScaler cannot read it
                return m;
            }
            format = (int) v;
        }
        else if (key == "name")
            m.name = value;
        else if (key == "engine")
            m.engine = value;
        else if (key == "engine_dll")
            m.dll = value;
        else if (key == "source")
            m.source = value;
        else if (key == "files_from")
        {
            if (!PlainName(value))
                return fail("the files_from folder is not a plain folder name");
            m.filesFrom = value;
        }
        else if (key == "host_version")
        {
            if (!PlainName(value))
                return fail("the host_version is not usable");
            m.hostVersion = value;
        }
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
            const size_t bar3 = value.find('|', bar2 + 1);
            File f;
            f.path = SafeRelativePath(value.substr(0, bar1));
            unsigned long long crc = 0;
            if (f.path.empty() || !ParseUnsigned(value.substr(bar1 + 1, bar2 - bar1 - 1), f.size) ||
                !ParseUnsigned(bar3 == std::string::npos ? value.substr(bar2 + 1)
                                                         : value.substr(bar2 + 1, bar3 - bar2 - 1),
                               crc, 16) ||
                crc > 0xFFFFFFFFull)
                return fail("a file line that is not usable");
            f.crc = (uint32_t) crc;
            if (bar3 != std::string::npos && !ParseWeightsTag(value.substr(bar3 + 1), f.weights))
                return fail("a file line that is not usable");
            m.files.push_back(std::move(f));
        }
        // other keys (format notes, gpu, ...) are for people
    }
    if (format == 0)
        return fail("no manifest format");
    if (!KindFromName(m.engine, m.kind))
    {
        fail("unknown engine");
        m.needsNewer = true; // a kind a newer OptiScaler may run
        return m;
    }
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
    // A set with its files in another folder names the host release it was made for and does not list its own plugin
    if (!m.filesFrom.empty() && m.hostVersion.empty())
        return fail("files_from without host_version");
    bool dllListed = !m.filesFrom.empty();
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

// What the saved [DlssNr] WeightsSetA value means in this set, one rule for the combo, its help and the lines under it.
// A listed name runs itself. An empty or unknown value runs the set's default entry: "Original" when the set lists it
// (a set of one weights family such as the FP8 pack has none), else the first listed one.
struct WeightsPick
{
    std::string name;          // the entry that runs (the manifest's spelling)
    int number = 0;            // its set number
    bool chosenListed = false; // the saved value names an entry of this set
    bool isDefault = false;    // the entry is the set's default, not asked for by name
    bool original = false;     // the entry is called Original
};

inline WeightsPick ResolveWeights(const Manifest& m, const std::string& chosen)
{
    WeightsPick pick;
    if (m.weights.empty())
        return pick;
    for (const auto& w : m.weights)
        if (!chosen.empty() && EqualsNoCase(w.first, chosen))
        {
            pick.name = w.first;
            pick.number = w.second;
            pick.chosenListed = true;
            pick.original = EqualsNoCase(w.first, "Original");
            return pick;
        }
    const std::pair<std::string, int>* fallback = &m.weights.front();
    for (const auto& w : m.weights)
        if (EqualsNoCase(w.first, "Original"))
            fallback = &w;
    pick.name = fallback->first;
    pick.number = fallback->second;
    pick.isDefault = true;
    pick.original = EqualsNoCase(fallback->first, "Original");
    return pick;
}

// The weights set number a [DlssNr] WeightsSetA value means in this set; `known` is false for an unknown non-empty one
// so the menu can say so.
inline int WeightsNumber(const Manifest& m, const std::string& chosen, bool* known = nullptr)
{
    const WeightsPick pick = ResolveWeights(m, chosen);
    if (known)
        *known = pick.chosenListed || chosen.empty();
    return pick.number;
}

// The name of the entry the combo shows as chosen ("" when the value is not one of them)
inline std::string WeightsListed(const Manifest& m, const std::string& chosen)
{
    for (const auto& w : m.weights)
        if (EqualsNoCase(w.first, chosen))
            return w.first;
    return {};
}

// The combo's first entry: the one that means "the set's default" (the empty value)
inline std::string WeightsDefaultLabel(const Manifest& m)
{
    const WeightsPick pick = ResolveWeights(m, std::string());
    if (pick.name.empty())
        return "The set's own";
    return pick.original ? "Original (the set's own)" : pick.name + " (this set's default)";
}

// What the combo shows for the saved value
inline std::string WeightsShown(const Manifest& m, const std::string& chosen)
{
    if (chosen.empty())
        return WeightsDefaultLabel(m);
    const std::string listed = WeightsListed(m, chosen);
    return listed.empty() ? chosen + " (not offered by this set)" : listed;
}

// 2xPass / 3xPass (and their variants, "2xPass Alt") hold two / three passes in one: 2 or 3, else 0
inline unsigned MultiPassOf(std::string_view name)
{
    if (name.size() >= 6 && EqualsNoCase(name.substr(1, 5), "xPass") && (name[0] == '2' || name[0] == '3'))
        return (unsigned) (name[0] - '0');
    return 0;
}

// The lines under the weights combo: the saved name is not in this set (and which weights run instead), and several
// passes on top of weights that already hold several
inline std::vector<std::string> WeightsLines(const Manifest& m, const std::string& chosen, unsigned passCount)
{
    std::vector<std::string> lines;
    const WeightsPick pick = ResolveWeights(m, chosen);
    if (pick.name.empty())
        return lines;
    if (!chosen.empty() && !pick.chosenListed)
        lines.push_back("The saved weights \"" + chosen + "\" are not in this set: " + pick.name + " runs instead.");
    if (MultiPassOf(pick.name) != 0 && passCount > 1)
        lines.push_back(pick.name + " already runs several passes in one: set Passes to 1.");
    return lines;
}

// The files a weights number needs: the untagged ones and the ones tagged with it. Only these are looked at and read
// for a weights name (the INT8 weights files are 300 MB each; a player runs one).
inline std::vector<File> NeededFiles(const Manifest& m, int weightsNumber)
{
    std::vector<File> needed;
    for (const File& f : m.files)
        if (f.weights.empty() || std::find(f.weights.begin(), f.weights.end(), weightsNumber) != f.weights.end())
            needed.push_back(f);
    return needed;
}

// The folder a set's files_from names, as the files look from outside (names and sizes only, no content read)
enum class FilesState
{
    Ok = 0,
    MissingFolder = 1, // the folder is not in the OptiScaler folder
    OtherVersion = 2   // it is there, but a needed file is missing or has another size
};

struct FilesProbe
{
    FilesState state = FilesState::Ok;
    std::string file; // the first needed file that is not as listed (OtherVersion)
};

// `osFolder` is the OptiScaler folder. A set with its own files (no files_from) is always Ok here: its files are
// checked by content when it is chosen.
inline FilesProbe ProbeFilesFrom(const std::filesystem::path& osFolder, const Manifest& m, int weightsNumber)
{
    FilesProbe probe;
    if (m.filesFrom.empty())
        return probe;
    std::error_code ec;
    const std::filesystem::path dir = osFolder / std::filesystem::path(m.filesFrom);
    if (!std::filesystem::is_directory(dir, ec))
    {
        probe.state = FilesState::MissingFolder;
        return probe;
    }
    for (const File& f : NeededFiles(m, weightsNumber))
    {
        std::error_code ec2;
        const auto size = std::filesystem::file_size(dir / std::filesystem::path(f.path).make_preferred(), ec2);
        if (ec2 || size != f.size)
        {
            probe.state = FilesState::OtherVersion;
            probe.file =
                f.path.substr(f.path.find_last_of('/') == std::string::npos ? 0 : f.path.find_last_of('/') + 1);
            return probe;
        }
    }
    return probe;
}

// Where a set's files, its plugin and the pack folder it hands the plugin are. A set with its own files keeps them in a
// folder named like its kind; one with files_from reads the folder of the OptiScaler folder (the NVFP4 pack is that
// folder itself, INT8 and FP8 keep theirs in a folder named like the kind inside it).
struct SetPaths
{
    std::filesystem::path filesRoot; // the files of the list are relative to this
    std::filesystem::path dll;       // the plugin, always in the set's own folder
    std::filesystem::path pack;
};

inline SetPaths PathsFor(const Manifest& m, const std::filesystem::path& setDir, const std::filesystem::path& osFolder)
{
    SetPaths p;
    const bool own = m.filesFrom.empty();
    p.filesRoot = own ? setDir : osFolder / std::filesystem::path(m.filesFrom);
    p.dll = setDir / m.dll;
    p.pack = (own || m.kind != Kind::Nvfp4) ? p.filesRoot / KindName(m.kind) : p.filesRoot;
    return p;
}

inline std::string HostRelease(const Manifest& m) { return Tr::Fmt("wilsjo2's OptiScaler NR %s", m.hostVersion.c_str()); }

// What the Kernels page says about a folder set whose folder is not right (empty when it is, or for a set with its own
// files)
inline std::string FilesFromLine(const Manifest& m, FilesState state)
{
    if (m.filesFrom.empty() || state == FilesState::Ok)
        return {};
    // His zip also holds OptiScaler.dll, OptiScaler.ini and libxess_fg.dll: unzipped over the game it would replace
    // this build, so the line says to copy the one folder only
    if (state == FilesState::MissingFolder)
        return Tr::Fmt("Needs %s: copy only its OptiScaler\\%s folder into your OptiScaler folder",
                       HostRelease(m).c_str(), m.filesFrom.c_str());
    return Tr::Fmt("The %s folder is another version: this set needs %s (copy only its OptiScaler\\%s folder)",
                   m.filesFrom.c_str(), HostRelease(m).c_str(), m.filesFrom.c_str());
}

// Why the engine cannot run on this GPU, by its name and vendor ("RTX 20", "RTX 30", "RTX 40", "GTX", "a non-NVIDIA
// GPU"), or empty when it may. NVFP4 needs an RTX 50; INT8 and FP8 run on RTX 30, 40 and 50 (the lists name the code:
// sm86 for RTX 30, sm89 for RTX 40, where the shared helper file falls back to sm86, sm120 for RTX 50). A vendor id of
// 0 means unknown. A name this does not know is tried (workstation cards such as "RTX A4000" are Ampere). Turing cards
// named "Quadro RTX nnnn" and "TITAN RTX" are RTX 20, the mobile "RTX 2050" is Ampere (RTX 30), and "RTX 2000 Ada"
// style names are Ada (RTX 40).
inline std::string GpuRefusal(const std::string& adapterName, Kind kind = Kind::Nvfp4, unsigned vendorId = 0)
{
    if (vendorId != 0 && vendorId != 0x10DE)
        return "a non-NVIDIA GPU";
    std::string n;
    for (char c : adapterName)
        n += (char) std::toupper((unsigned char) c);
    if (n.find("GTX") != std::string::npos)
        return "GTX";
    if (n.find("QUADRO RTX") != std::string::npos || n.find("TITAN RTX") != std::string::npos)
        return "RTX 20";
    size_t at = n.find("RTX ");
    if (at == std::string::npos)
        return {};
    at += 4;
    if (n.find(" ADA") != std::string::npos)
        return kind == Kind::Nvfp4 ? "RTX 40" : std::string();
    if (at + 4 <= n.size() && std::isdigit((unsigned char) n[at]) && std::isdigit((unsigned char) n[at + 1]) &&
        std::isdigit((unsigned char) n[at + 2]) && std::isdigit((unsigned char) n[at + 3]))
    {
        int family = (n[at] - '0') * 10 + (n[at + 1] - '0');
        if (family == 20 && n[at + 2] == '5' && n[at + 3] == '0')
            family = 30; // RTX 2050 (mobile) is an Ampere part
        if (family == 20 || (kind == Kind::Nvfp4 && (family == 30 || family == 40)))
            return "RTX " + std::to_string(family);
    }
    return {};
}

// The card reason of a set that can never run on this GPU, as the Kernels page says it (grey reason and status line)
inline std::string GpuLine(Kind kind, const std::string& refusal)
{
    return Tr::Fmt("%s needs %s (this is %s)", Tr::Text(KindLabel(kind)), Tr::Text(KindGpuNeed(kind)), refusal.c_str());
}

// The plugin of a set was loaded: does it know its kind? `setKind` is its nr_engine_set_kind (null = the plugin has
// none: an NVFP4 plugin from before the kinds), `error` its last error text. Returns the reason in plain words, empty
// when the plugin can run this kind. Never reads the system's last error.
inline std::string CheckPluginKind(Kind kind, int (*setKind)(int), const char* (*error)(), const std::string& dllName)
{
    if (setKind == nullptr)
        return kind == Kind::Nvfp4
                   ? std::string()
                   : Tr::Fmt("%s is too old for %s. Copy the nr_kernels folder again", dllName.c_str(),
                             Tr::Text(KindLabel(kind)));
    if (setKind((int) kind) != 0)
        return {};
    const char* text = error ? error() : nullptr;
    return text != nullptr && *text != 0
               ? Tr::Fmt("%s: %s", dllName.c_str(), text)
               : Tr::Fmt("%s cannot run %s", dllName.c_str(), Tr::Text(KindLabel(kind)));
}

// The plugin of a set that names a host release must answer the same one: a list from one release with a plugin from
// another (a zip copied over an older pack by halves) is refused: the plugin is loaded to ask, then not used. `version`
// is its nr_engine_host_version (null = the plugin has none). Empty = fine, also for a set that names no release (the
// packs with their own files).
inline std::string CheckHostVersion(const std::string& wanted, const char* (*version)(), const std::string& dllName)
{
    if (wanted.empty())
        return {};
    const char* have = version ? version() : nullptr;
    if (have != nullptr && wanted == have)
        return {};
    return Tr::Fmt("%s is not the build this set was made for. Copy the nr_kernels folder again", dllName.c_str());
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
        return Tr::Fmt("the GPU driver is too old for %s. Update the driver", label.c_str());
    if (has("memory") || has("e_outofmemory") || has("0x8007000e") || has("2147942414"))
        return Tr::Fmt("not enough free GPU memory for %s", label.c_str());
    if (has("allocation limit"))
        return Tr::Fmt("too many different Model resolutions were tried for %s", label.c_str());
    if (has("nvapi status"))
        return Tr::Fmt("the GPU driver refused an %s call (%s)", label.c_str(),
                       std::string(Trim(raw.substr(0, 120))).c_str());
    if (has("no kernels") || has("sm_") || has("architecture"))
        return Tr::Fmt("this GPU has no %s kernels", label.c_str());
    std::string text = raw;
    const std::string tail = " Nothing was shown.";
    const size_t cut = text.find(tail);
    if (cut != std::string::npos)
        text.erase(cut, tail.size());
    while (!text.empty() && (text.back() == ' ' || text.back() == '\n' || text.back() == '\r'))
        text.pop_back();
    return text.empty() ? Tr::Fmt("%s could not start", label.c_str()) : text;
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
        return Tr::Text("Default");
    if (preset == 1)
        return Tr::Text("Preset A");
    if (preset == 2)
        return Tr::Text("Preset B");
    return Tr::Fmt("Preset %s", std::to_string(preset).c_str());
}

// One line per pass that does not run on the engine ("Pass 2 uses Preset B: the DLL's own kernels run for it")
inline std::vector<std::string> PassLines(const std::vector<unsigned>& presets)
{
    std::vector<std::string> lines;
    for (size_t i = 0; i < presets.size(); ++i)
        if (presets[i] != 1)
            lines.push_back(Tr::Fmt("Pass %s uses %s: the DLL's own kernels run for it",
                                    std::to_string(i + 1).c_str(), PresetName(presets[i]).c_str()));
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

// CRC32 over a block, continuing from `crc` (start with 0xFFFFFFFF, finish with ^ 0xFFFFFFFF). Slicing by eight: the
// packs are hundreds of MB and are checked once per set and session.
inline uint32_t Crc32Update(uint32_t crc, const uint8_t* data, size_t size)
{
    static const auto table = []
    {
        std::array<std::array<uint32_t, 256>, 8> t {};
        for (uint32_t i = 0; i < 256; ++i)
        {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i)
            for (int s = 1; s < 8; ++s)
                t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFFu];
        return t;
    }();
    while (size >= 8)
    {
        const uint32_t a =
            (uint32_t) data[0] | (uint32_t) data[1] << 8 | (uint32_t) data[2] << 16 | (uint32_t) data[3] << 24;
        const uint32_t b =
            (uint32_t) data[4] | (uint32_t) data[5] << 8 | (uint32_t) data[6] << 16 | (uint32_t) data[7] << 24;
        const uint32_t x = a ^ crc;
        crc = table[7][x & 0xFFu] ^ table[6][(x >> 8) & 0xFFu] ^ table[5][(x >> 16) & 0xFFu] ^ table[4][x >> 24] ^
              table[3][b & 0xFFu] ^ table[2][(b >> 8) & 0xFFu] ^ table[1][(b >> 16) & 0xFFu] ^ table[0][b >> 24];
        data += 8;
        size -= 8;
    }
    while (size--)
        crc = table[0][(crc ^ *data++) & 0xFFu] ^ (crc >> 8);
    return crc;
}

// Reads a file once and checks its size and CRC32 against the manifest. Returns false when it does not match. `done`,
// when given, grows by the bytes read (the menu shows MB checked of MB in all).
inline bool CheckFile(const std::filesystem::path& file, const File& entry, std::atomic<bool>& cancel,
                      std::atomic<unsigned long long>* done = nullptr)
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
        if (done)
            done->fetch_add(got);
    }
    return !cancel && (crc ^ 0xFFFFFFFFu) == entry.crc;
}

// A path as UTF-8 text for stamps and log lines. path::string() throws for a folder name outside the system code page,
// and these run on the render thread and on the check's worker thread.
inline std::string PathText(const std::filesystem::path& p)
{
    try
    {
        const auto u8 = p.generic_u8string();
        return std::string(u8.begin(), u8.end());
    }
    catch (...)
    {
        return "(a folder whose name cannot be written out)";
    }
}

// A set that was checked this session is not read again at every switch: what identifies it is the folder, the
// manifest's text and every listed file's size and write time. Any difference, or a file that cannot be looked at,
// gives no stamp (empty) and the whole set is read.
// `files` are the ones the chosen weights name needs; `tag` tells weights names apart (the same folder and manifest,
// other files).
inline std::string FolderStamp(const std::filesystem::path& dir, const std::vector<File>& files,
                               const std::string& manifestText, const std::string& tag = std::string())
{
    uint32_t crc = 0xFFFFFFFFu;
    crc = Crc32Update(crc, reinterpret_cast<const uint8_t*>(manifestText.data()), manifestText.size()) ^ 0xFFFFFFFFu;
    std::string stamp = PathText(dir) + "|" + std::to_string(crc) + "|" + tag;
    for (const File& f : files)
    {
        std::error_code ec;
        const auto path = dir / std::filesystem::path(f.path).make_preferred();
        const auto size = std::filesystem::file_size(path, ec);
        if (ec || size != f.size)
            return {};
        const auto time = std::filesystem::last_write_time(path, ec);
        if (ec)
            return {};
        stamp += "|" + std::to_string((long long) time.time_since_epoch().count());
    }
    return stamp;
}

inline std::string FolderStamp(const std::filesystem::path& dir, const Manifest& m, const std::string& manifestText)
{
    return FolderStamp(dir, m.files, manifestText);
}

class VerifiedSets
{
  public:
    bool Has(const std::string& stamp)
    {
        std::lock_guard<std::mutex> lock(_m);
        return !stamp.empty() && _stamps.count(stamp) != 0;
    }
    void Add(const std::string& stamp)
    {
        if (stamp.empty())
            return;
        std::lock_guard<std::mutex> lock(_m);
        _stamps.insert(stamp);
    }
    void Clear()
    {
        std::lock_guard<std::mutex> lock(_m);
        _stamps.clear();
    }

  private:
    std::mutex _m;
    std::set<std::string> _stamps;
};

// What the page shows for an engine set. The generic lines (not DirectX 12, Neural Rendering off, set changed while on)
// are KernelSetRules::StatusFor's.
struct EngineInput
{
    Kind kind = Kind::Nvfp4;
    std::string dllName = "nr_engine.dll";       // the set's plugin, for "is missing or would not load"
    std::string name;                            // the latched set, "NVFP4 (RTX 50)"
    bool manifestOk = true;
    bool manifestNewer = false; // the manifest asks for something only a newer OptiScaler runs
    std::string gpuName;    // the adapter, for "Active: ... on RTX 5070 Ti"
    std::string gpuRefusal; // GpuRefusal(adapter)
    bool checking = false;  // the files are being read
    unsigned long long checkedBytes = 0;
    unsigned long long totalBytes = 0;
    std::string damagedFile;  // the first file that does not match the manifest
    std::string filesFrom;    // the set's files_from folder ("" = its own files)
    std::string hostVersion;  // the host release the set was made for
    std::string filesRefusal; // FilesFromLine: the folder is missing or another version ("" = fine)
    bool dllFailed = false;   // the plugin is missing or would not load
    std::string dllReason;    // why, when the plugin said (too old for the kind, ...); empty = the generic words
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
        return Tr::Text(
            "Reuse bottleneck: follows Performance > Reuse (every 2nd frame at most), with this set too.");
    return Tr::Fmt("Reuse bottleneck: not available with %s (every frame runs the whole model).",
                   Tr::Text(KindLabel(kind)));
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
    {
        if (in.manifestNewer)
            return { Tr::Text("Base is running: this set needs a newer OptiScaler"), 2, false };
        return { Tr::Text("Base is running: the set's files are damaged. Copy the nr_kernels folder again"), 2, true };
    }
    if (!in.gpuRefusal.empty())
        return { Tr::Fmt("Base is running: %s", GpuLine(in.kind, in.gpuRefusal).c_str()), 2, false };
    if (!in.filesRefusal.empty())
        return { Tr::Fmt("%s. Base is running.", in.filesRefusal.c_str()), 2, true };
    if (in.checking)
        return { Tr::Fmt("Checking files: %s of %s MB",
                         std::to_string(in.checkedBytes >> 20).c_str(),
                         std::to_string((in.totalBytes + (1u << 20) - 1) >> 20).c_str()),
                 0, false };
    if (!in.damagedFile.empty() && !in.filesFrom.empty())
        return { Tr::Fmt("Base is running: %s is not the one this set expects (another version, or damaged). Put the %s "
                         "folder from wilsjo2's OptiScaler NR %s there again (copy only that folder)",
                         in.damagedFile.c_str(), in.filesFrom.c_str(), in.hostVersion.c_str()),
                 2, true };
    if (!in.damagedFile.empty())
        return { Tr::Fmt("Base is running: %s is damaged. Copy the nr_kernels folder again", in.damagedFile.c_str()),
                 2, true };
    if (in.dllFailed && !in.dllReason.empty())
        return { Tr::Fmt("Base is running: %s", in.dllReason.c_str()), 2, true };
    if (in.dllFailed)
        return { Tr::Fmt("Base is running: %s is missing or would not load. Copy the nr_kernels folder again",
                         in.dllName.c_str()),
                 2, true };
    // A create that failed is not tried again until the player asks (the status keeps the reason; an unreadable one
    // falls back to the generic words)
    if (in.failedEarlier)
        return { in.createReason.empty()
                     ? Tr::Fmt("Base is running: %s did not start properly last time.", KindLabel(in.kind))
                     : Tr::Fmt("Base is running: %s", ReasonText(in.createReason, in.kind).c_str()),
                 2, true };
    if (in.featureBuilt && !in.anyPassOnEngine)
        return { Tr::Fmt("No pass runs Preset A: %s is not used", KindLabel(in.kind)), 2, false };
    if (!in.featureBuilt || !in.engineRunning)
        return { Tr::Text("Restarting Neural Rendering"), 0, false };
    return { in.gpuName.empty() ? Tr::Fmt("Active: %s", in.name.c_str())
                                : Tr::Fmt("Active: %s on %s", in.name.c_str(), in.gpuName.c_str()),
             1, false };
}
} // namespace DlssNr::EngineRules
