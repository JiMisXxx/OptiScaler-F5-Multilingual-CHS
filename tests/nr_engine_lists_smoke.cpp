// x64 MSVC: cl /std:c++20 /EHsc /W4 /O2 /I. /IOptiScaler tests/nr_engine_lists_smoke.cpp
// The three engine set lists the release ships (OptiScaler/dlssnr/engine_sets/*/set.txt): each parses, names the same
// host release as the plugin source (kHostVersion in engine_nvfp4/shim.cpp), points at the nvfp4 folder, and has files
// for every weights number it offers. Run from the repository root (the host test runner does).
#include "../OptiScaler/dlssnr/DlssNr_EngineRules.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace fs = std::filesystem;
using namespace DlssNr::EngineRules;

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

static std::string ReadAll(const fs::path& p)
{
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int main()
{
    // The repository root: the working directory, or three levels above this file
    fs::path repo = fs::current_path();
    if (!fs::is_directory(repo / "OptiScaler" / "dlssnr" / "engine_sets"))
        repo = fs::path(__FILE__).parent_path().parent_path();
    const fs::path sets = repo / "OptiScaler" / "dlssnr" / "engine_sets";
    CHECK(fs::is_directory(sets));

    // The host release of the plugin source
    std::string hostVersion;
    {
        const std::string shim = ReadAll(repo / "OptiScaler" / "dlssnr" / "engine_nvfp4" / "shim.cpp");
        const std::string key = "kHostVersion = \"";
        const size_t at = shim.find(key);
        if (at != std::string::npos)
            hostVersion = shim.substr(at + key.size(), shim.find('"', at + key.size()) - at - key.size());
    }
    CHECK(!hostVersion.empty());

    struct Expect
    {
        const char* folder;
        Kind kind;
        std::vector<int> weights; // the numbers the set must offer, each with its own weights file
    };
    const Expect expected[] = { { "NVFP4 (RTX 50)", Kind::Nvfp4, { 0, 10, 11 } },
                                { "INT8 (RTX 30+)", Kind::Int8, { 1, 2 } },
                                { "FP8 (RTX 30+)", Kind::Fp8, { 5, 6 } } };
    int found = 0;
    for (const Expect& e : expected)
    {
        const fs::path file = sets / e.folder / "set.txt";
        const std::string text = ReadAll(file);
        CHECK(!text.empty());
        CHECK(IsEngineManifest(text));
        const Manifest m = ParseManifest(text);
        CHECK(m.valid);
        if (!m.valid)
        {
            printf("  %s: %s\n", e.folder, m.error.c_str());
            continue;
        }
        ++found;
        CHECK(m.name == e.folder && m.kind == e.kind && m.dll == "nr_engine.dll");
        CHECK(m.filesFrom == "nvfp4"); // never a path
        CHECK(m.hostVersion == hostVersion);
        CHECK(!m.files.empty() && m.TotalBytes() > 0);
        // No licence label on files that are not ours
        CHECK(m.source.find("GPL") == std::string::npos);
        // Every weights number it offers has the files it needs, and its own weights file when it has one
        CHECK(m.weights.size() == e.weights.size());
        for (const int number : e.weights)
        {
            bool offered = false;
            for (const auto& w : m.weights)
                offered = offered || w.second == number;
            CHECK(offered);
            const auto needed = NeededFiles(m, number);
            CHECK(!needed.empty());
            if (number != 0)
            {
                const std::string tag = "set" + std::to_string(number);
                bool own = false;
                for (const File& f : needed)
                    own = own ||
                          (f.path.find(tag + ".") != std::string::npos || f.path.find(tag + "_") != std::string::npos);
                CHECK(own);
            }
        }
        // NVFP4 loads every weights set it finds at its first create: its list carries no w= tags, so a choice of
        // 2xPass or 3xPass checks the same files as Original
        if (e.kind == Kind::Nvfp4)
        {
            for (const File& f : m.files)
                CHECK(f.weights.empty());
            CHECK(NeededFiles(m, WeightsNumber(m, "2xPass")).size() == m.files.size());
            CHECK(NeededFiles(m, WeightsNumber(m, "3xPass")).size() == m.files.size());
            CHECK(WeightsNumber(m, "2xPass") == 10 && WeightsNumber(m, "3xPass") == 11 && WeightsNumber(m, "") == 0);
        }
        // The files of a set are in the folder of its kind (INT8 / FP8) or outside the other kinds' folders (NVFP4)
        for (const File& f : m.files)
        {
            if (e.kind == Kind::Int8)
                CHECK(f.path.rfind("int8/", 0) == 0);
            else if (e.kind == Kind::Fp8)
                CHECK(f.path.rfind("fp8/", 0) == 0);
            else
                CHECK(f.path.rfind("int8/", 0) != 0 && f.path.rfind("fp8/", 0) != 0);
        }
    }
    CHECK(found == 3);
    // No folder next to them that the test does not know
    int folders = 0;
    for (const auto& entry : fs::directory_iterator(sets))
        folders += entry.is_directory() ? 1 : 0;
    CHECK(folders == 3);

    printf(failures ? "nr_engine_lists_smoke: %d FAILED\n" : "nr_engine_lists_smoke: OK\n", failures);
    return failures ? 1 : 0;
}
