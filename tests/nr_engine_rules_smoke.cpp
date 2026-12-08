// x64 MSVC: cl /std:c++20 /EHsc /W4 /WX /O2 tests/nr_engine_rules_smoke.cpp
// Engine sets (OptiScaler/dlssnr/DlssNr_EngineRules.h): the manifest, safe paths, weights names, GPU refusal, which pass
// runs the engine, the Reuse choice per evaluation and the words of every status the page shows. Includes the saved ViT
// result whose list was never executed (never restored).
#include "../OptiScaler/dlssnr/DlssNr_EngineRules.h"
#include "../OptiScaler/dlssnr/DlssNr_KernelSetRules.h"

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
    bad.checkedFiles = 3;
    bad.totalFiles = 9;
    CHECK(StatusFor(bad).text == "Checking files: 3 of 9" && StatusFor(bad).severity == 0);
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

    // ReasonText: only missing entry points mean an old driver; a failed NVAPI call is its own text
    CHECK(ReasonText("driver entry points missing").find("too old") != std::string::npos);
    CHECK(ReasonText("NvAPI call failed").find("too old") == std::string::npos);
    CHECK(ReasonText("nvapi status -5 at create").find("refused an NVFP4 call") != std::string::npos);
    CHECK(ReasonText("create failed hr=2147942414").find("free GPU memory") != std::string::npos);
    CHECK(ReasonText("size allocation limit reached").find("resolutions") != std::string::npos);

    printf(failures ? "nr_engine_rules_smoke: %d FAILED\n" : "nr_engine_rules_smoke: OK\n", failures);
    return failures ? 1 : 0;
}
