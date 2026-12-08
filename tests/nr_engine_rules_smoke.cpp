// x64 MSVC: cl /std:c++20 /EHsc /W4 /WX /O2 tests/nr_engine_rules_smoke.cpp
// Engine sets (OptiScaler/dlssnr/DlssNr_EngineRules.h): the manifest, safe paths, weights names, GPU refusal, which pass
// runs the engine, the Reuse choice per evaluation and the words of every status the page shows. Includes the saved ViT
// result whose list was never executed (never restored).
#include "../OptiScaler/dlssnr/DlssNr_EngineRules.h"
#include "../OptiScaler/dlssnr/DlssNr_KernelSetRules.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>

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

static const char* kGood =
    "# a comment\r\nformat=1\r\nname=NVFP4 (RTX 50)\r\nengine=nvfp4\r\nengine_dll=nr_engine_nvfp4.dll\r\n"
    "weights.Original=0\r\nweights.2xPass=10\r\nweights.3xPass=11\r\n"
    "file.1=nr_engine_nvfp4.dll|1000|DEADBEEF\r\nfile.2=nvfp4/a.bin|42|0\r\n";

static std::string With(const std::string& extra, const char* base = kGood) { return std::string(base) + extra; }

int main()
{
    // Manifest
    CHECK(IsEngineManifest(kGood));
    CHECK(!IsEngineManifest("format=1\nname=V7b\n"));
    CHECK(!IsEngineManifest("engine=\n"));
    const Manifest m = ParseManifest(kGood);
    CHECK(m.valid);
    CHECK(m.files.size() == 2 && m.files[0].crc == 0xDEADBEEFu && m.files[0].size == 1000);
    CHECK(m.weights.size() == 3);
    CHECK(!ParseManifest(With("file.3=../x.bin|1|0\n")).valid);          // path out of the folder
    CHECK(!ParseManifest(With("file.3=C:/x.bin|1|0\n")).valid);          // drive
    CHECK(!ParseManifest(With("file.3=nvfp4/a.bin|1|0\n")).valid);       // twice
    CHECK(!ParseManifest(With("file.3=nvfp4/b.bin|x|0\n")).valid);       // size not a number
    CHECK(!ParseManifest(With("weights.2xPASS=10\n")).valid);            // name twice
    CHECK(!ParseManifest(With("weights.Bad/Name=1\n")).valid);
    CHECK(!ParseManifest(With("weights.Big=14\n")).valid);
    CHECK(!ParseManifest("format=2\nengine=nvfp4\n").valid);
    CHECK(!ParseManifest("format=1\nname=x\nengine=other\nengine_dll=a.dll\nweights.A=0\nfile.1=a.dll|1|0\n").valid);
    CHECK(!ParseManifest("format=1\nname=x\nengine=nvfp4\nengine_dll=a.dll\nweights.A=0\nfile.1=b.dll|1|0\n").valid);
    CHECK(!ParseManifest("format=1\nname=x\nengine=nvfp4\nengine_dll=..\\a.dll\nweights.A=0\nfile.1=a.dll|1|0\n").valid);
    CHECK(!ParseManifest("not a manifest").valid);
    CHECK(SafeRelativePath("nvfp4\\a\\b.bin") == "nvfp4/a/b.bin");
    CHECK(SafeRelativePath("a/./b").empty() && SafeRelativePath("/a").empty() && SafeRelativePath("a/").empty());
    CHECK(PlainName("NVFP4 (RTX 50)"));
    CHECK(PlainName("2xPass") && !PlainName("a/b") && !PlainName("") && !PlainName("end."));
    CHECK(PlainName("INT8 (RTX 30+)") && PlainName("FP8 (RTX 30+)") && !PlainName("a+/b") && !PlainName("x:y"));
    CHECK(m.kind == Kind::Nvfp4);

    // Kinds: the manifest says which one, the pack folder and the words follow it
    {
        const auto kindManifest = [](const char* engine, const char* name, const char* dll)
        {
            return std::string("format=1\nname=") + name + "\nengine=" + engine + "\nengine_dll=" + dll +
                   "\nweights.Original=1\nweights.2xPass=2\nfile.1=" + dll + "|1|0\n";
        };
        const Manifest i8 = ParseManifest(kindManifest("int8", "INT8 (RTX 30+)", "nr_engine_int8.dll"));
        const Manifest f8 = ParseManifest(kindManifest("fp8", "FP8 (RTX 30+)", "nr_engine_fp8.dll"));
        CHECK(i8.valid && i8.kind == Kind::Int8 && f8.valid && f8.kind == Kind::Fp8);
        CHECK(WeightsNumber(i8, "2xPass") == 2 && WeightsNumber(i8, "") == 1);
        CHECK(std::string(KindName(Kind::Nvfp4)) == "nvfp4" && std::string(KindName(Kind::Int8)) == "int8" &&
              std::string(KindName(Kind::Fp8)) == "fp8");
        CHECK(std::string(KindLabel(Kind::Int8)) == "INT8" && std::string(KindLabel(Kind::Fp8)) == "FP8");
        Kind k = Kind::Nvfp4;
        CHECK(KindFromName("fp8", k) && k == Kind::Fp8 && !KindFromName("FP8", k) && !KindFromName("", k));
        CHECK(!ParseManifest(kindManifest("int4", "x", "a.dll")).valid);
        // only the 4-bit plan can reuse the bottleneck
        CHECK(KindHasReuse(Kind::Nvfp4) && !KindHasReuse(Kind::Int8) && !KindHasReuse(Kind::Fp8));
        CHECK(ReuseLine(Kind::Nvfp4).find("follows Performance") != std::string::npos);
        CHECK(ReuseLine(Kind::Int8) == "Reuse bottleneck: not available with INT8 (every frame runs the whole model).");
        CHECK(ReuseLine(Kind::Fp8).find("FP8") != std::string::npos);

        // GPU rule per kind: NVFP4 needs RTX 50; INT8 and FP8 run on RTX 30, 40 and 50; RTX 20 and GTX never
        for (const Kind kind : { Kind::Int8, Kind::Fp8 })
        {
            CHECK(GpuRefusal("NVIDIA GeForce RTX 5070 Ti", kind).empty());
            CHECK(GpuRefusal("NVIDIA GeForce RTX 4090", kind).empty());
            CHECK(GpuRefusal("NVIDIA GeForce RTX 3060", kind).empty());
            CHECK(GpuRefusal("NVIDIA GeForce RTX 2080", kind) == "RTX 20");
            CHECK(GpuRefusal("NVIDIA GeForce GTX 1080", kind) == "GTX");
            CHECK(GpuRefusal("NVIDIA RTX 2000 Ada Generation", kind).empty()); // the number is the model, the card is RTX 40
        }
        CHECK(GpuRefusal("NVIDIA RTX 2000 Ada Generation") == "RTX 40");
        CHECK(GpuRefusal("NVIDIA GeForce RTX 3060", Kind::Nvfp4) == "RTX 30");

        // The words follow the kind
        EngineInput e;
        e.kind = Kind::Int8;
        e.dllName = "nr_engine_int8.dll";
        e.name = "INT8 (RTX 30+)";
        e.gpuName = "RTX 3060";
        e.featureBuilt = true;
        e.engineRunning = true;
        CHECK(StatusFor(e).text == "Active: INT8 (RTX 30+) on RTX 3060" && StatusFor(e).severity == 1);
        EngineInput b = e;
        b.gpuRefusal = "RTX 20";
        CHECK(StatusFor(b).text == "Base is running: INT8 needs an RTX 30 or newer GPU (this is RTX 20)");
        b = e;
        b.kind = Kind::Fp8;
        b.gpuRefusal = "GTX";
        CHECK(StatusFor(b).text == "Base is running: FP8 needs an RTX 30 or newer GPU (this is GTX)");
        b = e;
        b.dllFailed = true;
        CHECK(StatusFor(b).text ==
              "Base is running: nr_engine_int8.dll is missing or would not load. Copy the nr_kernels folder again");
        b = e;
        b.failedEarlier = true;
        CHECK(StatusFor(b).text == "Base is running: INT8 did not start properly last time.");
        b.createReason = "not enough memory. Nothing was shown.";
        CHECK(StatusFor(b).text == "Base is running: not enough free GPU memory for INT8");
        b.createReason = "this GPU (architecture 0x140) is not an RTX 30, 40 or 50 series GPU";
        CHECK(StatusFor(b).text == "Base is running: this GPU has no INT8 kernels");
        b.createReason = "nvapi status -5 at create";
        CHECK(StatusFor(b).text.find("refused an INT8 call") != std::string::npos);
        b.createReason = "";
        b.kind = Kind::Fp8;
        CHECK(StatusFor(b).text == "Base is running: FP8 did not start properly last time.");
        b = e;
        b.anyPassOnEngine = false;
        CHECK(StatusFor(b).text == "No pass runs Preset A: INT8 is not used");
        CHECK(ReasonText("", Kind::Fp8) == "FP8 could not start");
        // none of the words of another kind leak in
        CHECK(StatusFor(e).text.find("NVFP4") == std::string::npos && StatusFor(e).text.find("RTX 50") == std::string::npos);
    }

    // Weights names
    bool known = false;
    CHECK(WeightsNumber(m, "") == 0);
    CHECK(WeightsNumber(m, "2xpass", &known) == 10 && known);
    CHECK(WeightsNumber(m, "V7 trained", &known) == 0 && !known); // an unknown name runs Original
    CHECK(WeightsListed(m, "3XPASS") == "3xPass" && WeightsListed(m, "x").empty());

    // GPU
    CHECK(GpuRefusal("NVIDIA GeForce RTX 5070 Ti").empty());
    CHECK(GpuRefusal("NVIDIA GeForce RTX 4090") == "RTX 40");
    CHECK(GpuRefusal("NVIDIA GeForce RTX 3060") == "RTX 30");
    CHECK(GpuRefusal("NVIDIA GeForce RTX 2080") == "RTX 20");
    CHECK(GpuRefusal("NVIDIA GeForce GTX 1080") == "GTX");
    CHECK(GpuRefusal("AMD Radeon").empty() && GpuRefusal("").empty());

    // Which pass runs the engine: Preset A of a latched, ready set; everything else keeps the DLL's own kernels
    CHECK(PassUsesEngine(true, true, 1));
    CHECK(!PassUsesEngine(true, true, 0) && !PassUsesEngine(true, true, 2));
    CHECK(!PassUsesEngine(true, false, 1) && !PassUsesEngine(false, true, 1));
    // Surfaces are shared: they are made for the engine when ANY pass runs on it
    {
        const unsigned presets[3] = { 2, 1, 0 }; // pass 1 on Preset B, pass 2 on Preset A
        const auto of = [&](unsigned pass) { return presets[pass]; };
        CHECK(!AnyPassUsesEngine(true, true, 1, of));  // only pass 1 runs: not the engine
        CHECK(AnyPassUsesEngine(true, true, 2, of));   // pass 2 is on it
        CHECK(!AnyPassUsesEngine(true, true, 3, [&](unsigned) { return 2u; }));
        CHECK(!AnyPassUsesEngine(false, true, 2, of) && !AnyPassUsesEngine(true, false, 2, of));
    }
    CHECK(PassLines({ 1, 1, 1 }).empty());
    const auto lines = PassLines({ 1, 2, 0 });
    CHECK(lines.size() == 2 && lines[0] == "Pass 2 uses Preset B: the DLL's own kernels run for it" &&
          lines[1] == "Pass 3 uses Default: the DLL's own kernels run for it");

    // Reuse: VitEvery = 1 costs nothing (never asks for a save), 2 alternates, and nothing is restored from a list that
    // was discarded
    CHECK(ChooseReuse(1, 0, false, false, true, 0) == ReuseMode::Off);
    CHECK(ChooseReuse(1, 7, false, false, true, 0) == ReuseMode::Off);
    CHECK(ChooseReuse(2, 0, false, false, true, 0) == ReuseMode::Save);   // due
    CHECK(ChooseReuse(2, 1, false, false, true, 0) == ReuseMode::Reuse);  // not due, valid save
    CHECK(ChooseReuse(2, 1, true, false, true, 0) == ReuseMode::Save);    // reset frame
    CHECK(ChooseReuse(2, 1, false, true, true, 0) == ReuseMode::Off);     // Reuse detail / edit cache runs
    CHECK(ChooseReuse(2, 1, false, false, false, 0) == ReuseMode::Save);  // the saved list never ran: compute again
    CHECK(ChooseReuse(2, 3, false, false, true, 1) == ReuseMode::Save);   // never two skips in a row at every=2
    CHECK(ChooseReuse(9, 1, false, false, true, 0) == ReuseMode::Reuse);  // clamped to 2
    CHECK(ChooseReuse(0, 1, false, false, true, 0) == ReuseMode::Off);    // clamped to 1
    CHECK(ChooseReuse(2, -1, false, false, true, 0) == ReuseMode::Reuse); // no frame number: alternates by skips
    CHECK(SaveUsable(SaveState::Pending) && SaveUsable(SaveState::Done));
    CHECK(!SaveUsable(SaveState::Discarded) && !SaveUsable(SaveState::None));

    // Status lines
    EngineInput in;
    in.name = "NVFP4 (RTX 50)";
    in.gpuName = "RTX 5070 Ti";
    in.featureBuilt = true;
    in.engineRunning = true;
    CHECK(StatusFor(in).text == "Active: NVFP4 (RTX 50) on RTX 5070 Ti" && StatusFor(in).severity == 1);
    EngineInput bad = in;
    bad.manifestOk = false;
    CHECK(StatusFor(bad).text.find("damaged") != std::string::npos && StatusFor(bad).retry);
    bad = in;
    bad.gpuRefusal = "RTX 40";
    CHECK(StatusFor(bad).text == "Base is running: NVFP4 needs an RTX 50 GPU (this is RTX 40)" && !StatusFor(bad).retry);
    bad = in;
    bad.checking = true;
    bad.checkedBytes = 120ull << 20;
    bad.totalBytes = (1210ull << 20) + 1; // a partial MB counts as a whole one
    CHECK(StatusFor(bad).text == "Checking files: 120 of 1211 MB" && StatusFor(bad).severity == 0);
    bad = in;
    bad.damagedFile = "weights_2x.bin";
    CHECK(StatusFor(bad).text == "Base is running: weights_2x.bin is damaged. Copy the nr_kernels folder again");
    CHECK(StatusFor(bad).retry && StatusFor(bad).severity == 2);
    bad = in;
    bad.dllFailed = true;
    CHECK(StatusFor(bad).text.find("would not load") != std::string::npos && StatusFor(bad).retry);
    bad = in;
    bad.failedEarlier = true;
    CHECK(StatusFor(bad).text == "Base is running: NVFP4 did not start properly last time." && StatusFor(bad).retry);
    bad.createReason = "not enough memory. Nothing was shown.";
    CHECK(StatusFor(bad).text == "Base is running: not enough free GPU memory for NVFP4");
    bad.createReason = "cuda-on-d3d12 entry points missing";
    CHECK(StatusFor(bad).text == "Base is running: the GPU driver is too old for NVFP4. Update the driver");
    bad = in;
    bad.anyPassOnEngine = false;
    CHECK(StatusFor(bad).text == "No pass runs Preset A: NVFP4 is not used");
    bad = in;
    bad.engineRunning = false;
    CHECK(StatusFor(bad).text == "Restarting Neural Rendering");
    bad = in;
    bad.featureBuilt = false;
    CHECK(StatusFor(bad).text == "Restarting Neural Rendering");

    // Through the page's own status (the generic lines come first; the engine set needs no forwarder kernel exports)
    {
        namespace K = DlssNr::KernelSetRules;
        K::StatusInput page;
        page.configured = "NVFP4 (RTX 50)";
        page.latched = "NVFP4 (RTX 50)";
        page.nrOn = true;
        page.reachesModel = true;
        page.forwarderOld = true; // an old forwarder: an engine set does not need its exports
        page.engineSet = true;
        page.engine = in;
        CHECK(K::StatusFor(page).text == "Active: NVFP4 (RTX 50) on RTX 5070 Ti" && K::StatusFor(page).severity == K::Severity::Good);
        page.engine.failedEarlier = true;
        CHECK(K::StatusFor(page).retry && K::StatusFor(page).severity == K::Severity::Warning);
        page.nrOn = false;
        CHECK(K::StatusFor(page).text.rfind("Chosen:", 0) == 0);
        page.nrOn = true;
        page.reachesModel = false;
        CHECK(K::StatusFor(page).text.find("DirectX 12") != std::string::npos);
        page.reachesModel = true;
        page.latched = "";
        CHECK(K::StatusFor(page).text.find("Turn Neural Rendering off and on") != std::string::npos);
    }

    // F2 / F3: which weights run. A set without an Original entry (the FP8 pack) shows and runs its first entry
    {
        const std::string fp8 =
            "format=1\nname=FP8 (RTX 30+)\nengine=fp8\nengine_dll=nr_engine_fp8.dll\nweights.2xPass=5\nweights.3xPass=6\n"
            "file.1=nr_engine_fp8.dll|1|0\n";
        const Manifest f8 = ParseManifest(fp8);
        CHECK(f8.valid);
        CHECK(WeightsNumber(f8, "") == 5 && ResolveWeights(f8, "").name == "2xPass" && ResolveWeights(f8, "").isDefault);
        CHECK(!ResolveWeights(f8, "").original);
        CHECK(WeightsDefaultLabel(f8) == "2xPass (this set's default)");
        CHECK(WeightsShown(f8, "") == "2xPass (this set's default)");
        CHECK(WeightsShown(f8, "3xpass") == "3xPass" && WeightsNumber(f8, "3xpass") == 6);
        CHECK(WeightsShown(f8, "Original") == "Original (not offered by this set)");
        CHECK(WeightsNumber(f8, "Original", &known) == 5 && !known); // not offered: the default runs
        // the saved name is not in the set: one line, which weights run instead
        auto lines = WeightsLines(f8, "Original", 1);
        CHECK(lines.size() == 1 && lines[0] == "The saved weights \"Original\" are not in this set: 2xPass runs instead.");
        // several passes follow what runs, not the saved text
        lines = WeightsLines(f8, "", 2);
        CHECK(lines.size() == 1 && lines[0] == "2xPass already runs several passes in one: set Passes to 1.");
        CHECK(WeightsLines(f8, "", 1).empty());
        lines = WeightsLines(f8, "Original", 2); // not in the set, the default 2xPass runs: both lines
        CHECK(lines.size() == 2);
        // a set that lists Original: empty = Original, "2xPass Alt" and "3xPass" are several-pass names too
        const Manifest i8 = ParseManifest("format=1\nname=INT8 (RTX 30+)\nengine=int8\nengine_dll=a.dll\nweights.2xPass=2\n"
                                          "weights.Original=1\nweights.2xPass Alt=4\nfile.1=a.dll|1|0\n");
        CHECK(i8.valid && ResolveWeights(i8, "").name == "Original" && WeightsNumber(i8, "") == 1); // Original wins over order
        CHECK(WeightsDefaultLabel(i8) == "Original (the set's own)");
        CHECK(WeightsLines(i8, "", 3).empty());
        CHECK(WeightsLines(i8, "2xpass alt", 2).size() == 1 && WeightsLines(i8, "2xpass alt", 1).empty());
        CHECK(MultiPassOf("2xPass") == 2 && MultiPassOf("3XPASS") == 3 && MultiPassOf("2xPass Alt") == 2);
        CHECK(MultiPassOf("Original") == 0 && MultiPassOf("2x") == 0 && MultiPassOf("4xPass") == 0 && MultiPassOf("") == 0);
        CHECK(WeightsShown(i8, "V7 trained") == "V7 trained (not offered by this set)");
    }

    // F4: GPU names. RTX 2050 is Ampere; Quadro RTX / TITAN RTX are Turing; another vendor is refused before the files
    {
        CHECK(GpuRefusal("NVIDIA GeForce RTX 2050", Kind::Int8).empty() && GpuRefusal("NVIDIA GeForce RTX 2050", Kind::Fp8).empty());
        CHECK(GpuRefusal("NVIDIA GeForce RTX 2050", Kind::Nvfp4) == "RTX 30");
        CHECK(GpuRefusal("NVIDIA GeForce RTX 2060", Kind::Int8) == "RTX 20" && GpuRefusal("NVIDIA GeForce RTX 2070 SUPER", Kind::Fp8) == "RTX 20");
        CHECK(GpuRefusal("Quadro RTX 4000", Kind::Int8) == "RTX 20" && GpuRefusal("NVIDIA Quadro RTX 5000", Kind::Fp8) == "RTX 20");
        CHECK(GpuRefusal("NVIDIA TITAN RTX", Kind::Int8) == "RTX 20");
        CHECK(GpuRefusal("NVIDIA RTX A4000", Kind::Int8).empty() && GpuRefusal("NVIDIA RTX 2000 Ada Generation", Kind::Fp8).empty());
        CHECK(GpuRefusal("AMD Radeon RX 7900", Kind::Int8, 0x1002) == "a non-NVIDIA GPU");
        CHECK(GpuRefusal("Intel(R) Arc(TM) B580", Kind::Nvfp4, 0x8086) == "a non-NVIDIA GPU");
        CHECK(GpuRefusal("NVIDIA GeForce RTX 3060", Kind::Int8, 0x10DE).empty());
        CHECK(GpuRefusal("Something", Kind::Int8, 0).empty()); // vendor unknown: by name only
        EngineInput e;
        e.kind = Kind::Int8;
        e.gpuRefusal = "a non-NVIDIA GPU";
        CHECK(StatusFor(e).text == "Base is running: INT8 needs an RTX 30 or newer GPU (this is a non-NVIDIA GPU)");
    }

    // F8: an engine this OptiScaler does not know is "needs a newer OptiScaler", not "damaged"
    {
        const Manifest unk = ParseManifest("format=1\nname=x\nengine=int4\nengine_dll=a.dll\nweights.A=0\nfile.1=a.dll|1|0\n");
        CHECK(!unk.valid && unk.needsNewer);
        CHECK(ParseManifest("format=3\nengine=nvfp4\n").needsNewer);
        // format 2 (files_from sets) and format 1 both load; an OptiScaler from before format 2 says "needs a newer
        // one"
        CHECK(!ParseManifest("format=2\nengine=nvfp4\n").needsNewer);
        {
            const char* two = "format=2\nname=S (RTX 50)\nengine=int8\nengine_dll=nr_engine.dll\nfiles_from=nvfp4\n"
                              "host_version=v0.10.3.2\nweights.Original=1\nfile.1=int8/a.bin|1|0\n";
            CHECK(ParseManifest(two).valid);
        }
        CHECK(!ParseManifest("format=1\nname=x\nengine=nvfp4\nengine_dll=..\\a.dll\nweights.A=0\nfile.1=a.dll|1|0\n").needsNewer);
        CHECK(!ParseManifest("not a manifest").needsNewer);
        EngineInput e;
        e.manifestOk = false;
        e.manifestNewer = true;
        CHECK(StatusFor(e).text == "Base is running: this set needs a newer OptiScaler" && !StatusFor(e).retry);
        e.manifestNewer = false;
        CHECK(StatusFor(e).text.find("damaged") != std::string::npos && StatusFor(e).retry);
    }

    // F6: the plugin is asked for its kind and the answer is read (stub plugins)
    {
        static int asked = -1;
        static int answer = 1;
        static const char* said = "";
        const auto setKind = [](int kind) -> int { asked = kind; return answer; };
        const auto error = []() -> const char* { return said; };
        answer = 1;
        CHECK(CheckPluginKind(Kind::Int8, +setKind, +error, "nr_engine_int8.dll").empty() && asked == 1);
        answer = 0;
        said = "this plugin runs FP8 only";
        CHECK(CheckPluginKind(Kind::Int8, +setKind, +error, "nr_engine_int8.dll") ==
              "nr_engine_int8.dll: this plugin runs FP8 only");
        said = "";
        CHECK(CheckPluginKind(Kind::Fp8, +setKind, +error, "nr_engine_fp8.dll") == "nr_engine_fp8.dll cannot run FP8");
        CHECK(CheckPluginKind(Kind::Fp8, +setKind, nullptr, "nr_engine_fp8.dll") == "nr_engine_fp8.dll cannot run FP8");
        // no such export: an old NVFP4 plugin is fine for NVFP4 only, with its own words for the others
        CHECK(CheckPluginKind(Kind::Nvfp4, nullptr, nullptr, "nr_engine_nvfp4.dll").empty());
        CHECK(CheckPluginKind(Kind::Int8, nullptr, nullptr, "nr_engine_int8.dll") ==
              "nr_engine_int8.dll is too old for INT8. Copy the nr_kernels folder again");
        EngineInput e;
        e.kind = Kind::Int8;
        e.dllFailed = true;
        e.dllName = "nr_engine_int8.dll";
        e.dllReason = "nr_engine_int8.dll is too old for INT8. Copy the nr_kernels folder again";
        CHECK(StatusFor(e).text == "Base is running: nr_engine_int8.dll is too old for INT8. Copy the nr_kernels folder again");
        e.dllReason.clear();
        CHECK(StatusFor(e).text.find("is missing or would not load") != std::string::npos);
    }

    // F7: a set checked this session is not read again unless a file or the manifest changed
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / "nr_engine_rules_verified";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir / "sub", ec);
        const auto put = [&](const char* name, const std::string& text)
        {
            std::ofstream out(dir / name, std::ios::binary);
            out << text;
        };
        put("a.bin", "12345");
        put("sub/b.bin", "abcdefgh");
        Manifest m;
        m.files.push_back({ "a.bin", 5, 0 });
        m.files.push_back({ "sub/b.bin", 8, 0 });
        const std::string text = "manifest text";
        const std::string stamp = FolderStamp(dir, m, text);
        CHECK(!stamp.empty() && stamp == FolderStamp(dir, m, text));
        VerifiedSets memory;
        CHECK(!memory.Has(stamp));
        memory.Add(stamp);
        CHECK(memory.Has(stamp) && memory.Has(FolderStamp(dir, m, text)));
        CHECK(FolderStamp(dir, m, "manifest text 2") != stamp);   // the manifest changed
        CHECK(!memory.Has(FolderStamp(dir, m, "manifest text 2")));
        put("a.bin", "123456");                                   // size changed
        CHECK(FolderStamp(dir, m, text).empty());
        put("a.bin", "12345");
        fs::last_write_time(dir / "a.bin", fs::last_write_time(dir / "a.bin") + std::chrono::hours(1)); // same size, written again
        CHECK(FolderStamp(dir, m, text) != stamp && !memory.Has(FolderStamp(dir, m, text)));
        fs::remove(dir / "sub/b.bin", ec);
        CHECK(FolderStamp(dir, m, text).empty());                 // a file is gone: no stamp, so the set is read
        CHECK(!memory.Has(""));                                   // an empty stamp is never "known"
        memory.Clear();
        CHECK(!memory.Has(stamp));
        fs::remove_all(dir, ec);
        // the sliced CRC agrees with the bytewise one on odd lengths
        std::vector<uint8_t> blob(1000);
        for (size_t i = 0; i < blob.size(); ++i)
            blob[i] = (uint8_t) (i * 31 + 7);
        uint32_t whole = Crc32Update(0xFFFFFFFFu, blob.data(), blob.size());
        uint32_t split = 0xFFFFFFFFu;
        for (size_t at = 0; at < blob.size(); at += 13)
            split = Crc32Update(split, blob.data() + at, std::min<size_t>(13, blob.size() - at));
        CHECK(whole == split);
    }

    // File check: the CRC32 of the standard test string, a matching file passes, one flipped byte is "damaged"
    {
        const uint8_t text[] = { '1', '2', '3', '4', '5', '6', '7', '8', '9' };
        CHECK((Crc32Update(0xFFFFFFFFu, text, sizeof(text)) ^ 0xFFFFFFFFu) == 0xCBF43926u);
        const auto file = std::filesystem::temp_directory_path() / "nr_engine_rules_smoke.bin";
        {
            std::ofstream out(file, std::ios::binary);
            out.write(reinterpret_cast<const char*>(text), sizeof(text));
        }
        File entry;
        entry.path = "x.bin";
        entry.size = sizeof(text);
        entry.crc = 0xCBF43926u;
        std::atomic<bool> cancel { false };
        CHECK(CheckFile(file, entry, cancel));
        {
            std::fstream io(file, std::ios::in | std::ios::out | std::ios::binary);
            io.seekp(4);
            io.put('X'); // one byte flipped
        }
        CHECK(!CheckFile(file, entry, cancel));
        entry.size = sizeof(text) + 1; // wrong size
        CHECK(!CheckFile(file, entry, cancel));
        std::error_code ec;
        std::filesystem::remove(file, ec);
        CHECK(!CheckFile(file, entry, cancel)); // missing
    }

    // Folder sets: set.txt says files_from=<folder> and host_version=<release>; the files live in that folder of the
    // OptiScaler folder (wilsjo2's nvfp4 folder), the plugin DLL in the set's own folder
    {
        namespace fs = std::filesystem;
        const std::string head = "format=1\nname=INT8 (RTX 30+)\nengine=int8\nengine_dll=nr_engine.dll\n"
                                 "files_from=nvfp4\nhost_version=v0.10.3.2\nweights.Original=1\nweights.2xPass=2\n";
        const std::string files = "file.1=int8/modelA_i8.plan|10|0\nfile.2=int8/int8_set1.bin|20|1|w=1\n"
                                  "file.3=int8/int8_set2.bin|30|2|w=2\nfile.4=int8/shared.txt|5|3|w=1,2\n";
        const Manifest f = ParseManifest(head + files);
        CHECK(f.valid && f.filesFrom == "nvfp4" && f.hostVersion == "v0.10.3.2" && f.files.size() == 4);
        const std::vector<int> one { 1 }, oneTwo { 1, 2 };
        CHECK(f.files[0].weights.empty() && f.files[1].weights == one && f.files[3].weights == oneTwo);
        // the plugin DLL is the set's own file: it is not in the list
        CHECK(std::none_of(f.files.begin(), f.files.end(), [](const File& x) { return x.path == "nr_engine.dll"; }));

        // Which files a weights name needs: the untagged ones and the ones tagged with its number
        auto names = [](const std::vector<File>& v)
        {
            std::string s;
            for (const File& x : v)
                s += x.path.substr(x.path.rfind('/') + 1) + ",";
            return s;
        };
        CHECK(names(NeededFiles(f, 1)) == "modelA_i8.plan,int8_set1.bin,shared.txt,");
        CHECK(names(NeededFiles(f, 2)) == "modelA_i8.plan,int8_set2.bin,shared.txt,");
        CHECK(NeededFiles(f, 99).size() == 1); // a number nothing is tagged with: the untagged ones only
        unsigned long long total = 0;
        for (const File& x : NeededFiles(f, 2))
            total += x.size;
        CHECK(total == 45);

        // The folder name is one plain name: no path, no drive, no "..", host_version needed with it
        for (const char* bad : { "a/b", "a\\b", "..", ".", "C:", "C:\\x", "\\\\server\\share", "../nvfp4", "nv:fp4",
                                 "nvfp4.", "nv fp4 .." })
        {
            std::string t = head;
            t.replace(t.find("files_from=nvfp4"), 16, std::string("files_from=") + bad);
            CHECK(!ParseManifest(t + files).valid);
        }
        {
            std::string t = head;
            t.replace(t.find("files_from=nvfp4\n"), 17, "files_from=\n");
            CHECK(!ParseManifest(t + files).valid); // empty value
            t = head;
            t.erase(t.find("host_version=v0.10.3.2\n"), 23);
            CHECK(!ParseManifest(t + files).valid); // a folder set must name the host it was made for
            t = head;
            t.replace(t.find("v0.10.3.2"), 9, "v0/../3");
            CHECK(!ParseManifest(t + files).valid);
        }
        CHECK(!ParseManifest(head + "file.1=int8/a|1|0|w=x\n").valid);  // tag is not numbers
        CHECK(!ParseManifest(head + "file.1=int8/a|1|0|w=14\n").valid); // above the weights limit
        CHECK(!ParseManifest(head + "file.1=int8/a|1|0|w=\n").valid);
        CHECK(!ParseManifest(head + "file.1=int8/a|1|0|q=1\n").valid); // unknown tag
        CHECK(!ParseManifest(head + "file.1=../a|1|0\n").valid);       // a path out of the folder
        CHECK(!ParseManifest(head + "file.1=C:/a|1|0\n").valid);
        // An old pack with its own files keeps parsing as before: no files_from, DLL listed
        const Manifest old = ParseManifest(kGood);
        CHECK(old.valid && old.filesFrom.empty() && old.hostVersion.empty());
        CHECK(NeededFiles(old, 10).size() == 2);
        CHECK(ParseManifest(std::string(kGood) + "host_version=v0.10.3.2\n").valid); // allowed with own files
        // Without files_from the DLL must be listed (the rule of the old packs)
        CHECK(
            !ParseManifest("format=1\nname=x\nengine=int8\nengine_dll=nr_engine.dll\nweights.A=1\nfile.1=int8/a|1|0\n")
                 .valid);

        // The state of the folder, by looking at names and sizes only
        const fs::path os = fs::temp_directory_path() / "nr_engine_folder_sets";
        std::error_code ec;
        fs::remove_all(os, ec);
        fs::create_directories(os, ec);
        const auto put = [&](const char* rel, size_t size)
        {
            fs::create_directories((os / "nvfp4" / rel).parent_path(), ec);
            std::ofstream out(os / "nvfp4" / rel, std::ios::binary);
            out << std::string(size, 'x');
        };
        CHECK(ProbeFilesFrom(os, f, 1).state == FilesState::MissingFolder);
        fs::create_directories(os / "nvfp4", ec);
        CHECK(ProbeFilesFrom(os, f, 1).state == FilesState::OtherVersion); // folder there, files not
        put("int8/modelA_i8.plan", 10);
        put("int8/int8_set1.bin", 20);
        put("int8/shared.txt", 5);
        CHECK(ProbeFilesFrom(os, f, 1).state == FilesState::Ok);
        CHECK(ProbeFilesFrom(os, f, 2).state == FilesState::OtherVersion); // set 2's file is missing
        CHECK(ProbeFilesFrom(os, f, 2).file == "int8_set2.bin");
        put("int8/int8_set2.bin", 31); // wrong size
        CHECK(ProbeFilesFrom(os, f, 2).state == FilesState::OtherVersion);
        CHECK(ProbeFilesFrom(os, f, 1).state == FilesState::Ok); // set 1 does not look at set 2's file
        put("int8/int8_set2.bin", 30);
        CHECK(ProbeFilesFrom(os, f, 2).state == FilesState::Ok);
        // A folder that is a file, and a set with its own files
        fs::remove_all(os / "nvfp4", ec);
        {
            std::ofstream out(os / "nvfp4", std::ios::binary);
            out << "x";
        }
        CHECK(ProbeFilesFrom(os, f, 1).state == FilesState::MissingFolder);
        CHECK(ProbeFilesFrom(os, old, 10).state == FilesState::Ok); // old pack: nothing outside the set is needed
        fs::remove_all(os, ec);

        // Where the files, the plugin and the pack are
        {
            const fs::path setDir = "C:/game/OptiScaler/nr_kernels/INT8 (RTX 30+)", osDir = "C:/game/OptiScaler";
            const SetPaths i8 = PathsFor(f, setDir, osDir);
            CHECK(i8.filesRoot == osDir / "nvfp4" && i8.pack == osDir / "nvfp4" / "int8" &&
                  i8.dll == setDir / "nr_engine.dll");
            Manifest fp4 = f;
            fp4.kind = Kind::Nvfp4;
            CHECK(PathsFor(fp4, setDir, osDir).pack == osDir / "nvfp4"); // the NVFP4 pack is the folder itself
            const SetPaths own = PathsFor(old, setDir, osDir); // old pack: its own folder, pack named like the kind
            CHECK(own.filesRoot == setDir && own.pack == setDir / "nvfp4" && own.dll == setDir / "nr_engine_nvfp4.dll");
        }

        // The words
        CHECK(FilesFromLine(f, FilesState::MissingFolder) ==
              "Needs wilsjo2's OptiScaler NR v0.10.3.2: copy only its OptiScaler\\nvfp4 folder into your OptiScaler "
              "folder");
        CHECK(FilesFromLine(f, FilesState::OtherVersion) ==
              "The nvfp4 folder is another version: this set needs wilsjo2's OptiScaler NR v0.10.3.2 (copy only its "
              "OptiScaler\\nvfp4 folder)");
        CHECK(FilesFromLine(f, FilesState::Ok).empty() && FilesFromLine(old, FilesState::MissingFolder).empty());
        EngineInput e;
        e.kind = Kind::Int8;
        e.filesRefusal = FilesFromLine(f, FilesState::MissingFolder);
        e.filesFrom = "nvfp4";
        e.hostVersion = "v0.10.3.2";
        CHECK(StatusFor(e).text == e.filesRefusal + ". Base is running." && StatusFor(e).severity == 2 &&
              StatusFor(e).retry);
        e.filesRefusal.clear();
        e.damagedFile = "int8_set1.bin";
        CHECK(StatusFor(e).text ==
              "Base is running: int8_set1.bin is not the one this set expects (another version, or "
              "damaged). Put the nvfp4 folder from wilsjo2's OptiScaler NR v0.10.3.2 there again (copy only that "
              "folder)");
        e.filesFrom.clear();
        CHECK(StatusFor(e).text == "Base is running: int8_set1.bin is damaged. Copy the nr_kernels folder again");

        // The plugin answers which host release it was built from
        static const char* version = "v0.10.3.2";
        const auto answer = []() -> const char* { return version; };
        CHECK(CheckHostVersion("v0.10.3.2", +answer, "nr_engine.dll").empty());
        CHECK(CheckHostVersion("", nullptr, "nr_engine.dll").empty()); // a list that names no host: nothing to compare
        version = "v0.10.1";
        CHECK(CheckHostVersion("v0.10.3.2", +answer, "nr_engine.dll") ==
              "nr_engine.dll is not the build this set was made for. Copy the nr_kernels folder again");
        // A plugin from before the handshake (no export) with a list that names a host: refused the same way
        CHECK(CheckHostVersion("v0.10.3.2", nullptr, "nr_engine.dll") ==
              "nr_engine.dll is not the build this set was made for. Copy the nr_kernels folder again");
        version = nullptr;
        CHECK(!CheckHostVersion("v0.10.3.2", +answer, "nr_engine.dll").empty());

        // D5: the stamp covers the files given; another weights name has another stamp, and a file of another weights
        // that changes does not move it
        put("int8/modelA_i8.plan", 10);
        put("int8/int8_set1.bin", 20);
        put("int8/int8_set2.bin", 30);
        put("int8/shared.txt", 5);
        const std::string s1 = FolderStamp(os / "nvfp4", NeededFiles(f, 1), "text", "w=1");
        const std::string s2 = FolderStamp(os / "nvfp4", NeededFiles(f, 2), "text", "w=2");
        CHECK(!s1.empty() && !s2.empty() && s1 != s2);
        fs::last_write_time(os / "nvfp4/int8/int8_set2.bin",
                            fs::last_write_time(os / "nvfp4/int8/int8_set2.bin") + std::chrono::hours(2));
        CHECK(FolderStamp(os / "nvfp4", NeededFiles(f, 1), "text", "w=1") == s1);
        CHECK(FolderStamp(os / "nvfp4", NeededFiles(f, 2), "text", "w=2") != s2);
        fs::remove_all(os, ec);
    }

    // The INT8 list offers Original and 2xPass. The names of the old pack ("Original Alt", "2xPass Alt") that a player
    // may have saved are not in it: the default runs and one line says so
    {
        const Manifest i8 =
            ParseManifest("format=1\nname=INT8 (RTX 30+)\nengine=int8\nengine_dll=nr_engine.dll\n"
                          "files_from=nvfp4\nhost_version=v0.10.3.2\nweights.Original=1\nweights.2xPass=2\n"
                          "file.1=int8/a.plan|1|0\n");
        CHECK(i8.valid && i8.weights.size() == 2);
        for (const char* saved : { "Original Alt", "2xPass Alt" })
        {
            CHECK(WeightsListed(i8, saved).empty() && WeightsNumber(i8, saved) == 1);
            CHECK(WeightsShown(i8, saved) == std::string(saved) + " (not offered by this set)");
            const auto lines = WeightsLines(i8, saved, 1);
            CHECK(lines.size() == 1 && lines[0] == std::string("The saved weights \"") + saved +
                                                       "\" are not in this set: Original runs instead.");
        }
        CHECK(WeightsNumber(i8, "2xpass") == 2 && WeightsNumber(i8, "") == 1);
    }

    // The card's own words, used as the grey reason of a set and in the status line
    CHECK(GpuLine(Kind::Nvfp4, "RTX 40") == "NVFP4 needs an RTX 50 GPU (this is RTX 40)");
    CHECK(GpuLine(Kind::Int8, "RTX 20") == "INT8 needs an RTX 30 or newer GPU (this is RTX 20)");

    // A folder name outside the system code page must not throw in the stamp or the log text (render thread)
    {
        const std::filesystem::path dir =
            std::filesystem::temp_directory_path() / L"nr_engine_stamp_\u65e5\u672c\u8a9e_\u0416";
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        {
            std::ofstream out(dir / L"a.bin", std::ios::binary);
            out << "12345";
        }
        std::vector<File> files { { "a.bin", 5, 0 } };
        bool threw = false;
        std::string stamp, text;
        try
        {
            stamp = FolderStamp(dir, files, "manifest");
            text = PathText(dir);
        }
        catch (...)
        {
            threw = true;
        }
        CHECK(!threw && !stamp.empty() && text.find("nr_engine_stamp_") != std::string::npos);
        CHECK(stamp == FolderStamp(dir, files, "manifest"));
        std::filesystem::remove_all(dir, ec);
    }

    // ReasonText: only missing entry points mean an old driver; a failed NVAPI call is its own text
    CHECK(ReasonText("driver entry points missing").find("too old") != std::string::npos);
    CHECK(ReasonText("NvAPI call failed").find("too old") == std::string::npos);
    CHECK(ReasonText("nvapi status -5 at create").find("refused an NVFP4 call") != std::string::npos);
    CHECK(ReasonText("create failed hr=2147942414").find("free GPU memory") != std::string::npos);
    CHECK(ReasonText("size allocation limit reached").find("resolutions") != std::string::npos);

    printf(failures ? "nr_engine_rules_smoke: %d FAILED\n" : "nr_engine_rules_smoke: OK\n", failures);
    return failures ? 1 : 0;
}
