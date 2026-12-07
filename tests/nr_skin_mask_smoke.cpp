// Host test for the model skin mask's rules (shaders/dlssnr/DlssNr_SkinMask.h): the source key's clamp, the ramp, the
// edge-aware weights, the temporal blend, the grid check and every fallback of the decision (the colour test is what
// runs unless the model's mask is chosen AND there is a fresh, fitting map). No GPU.
//
// Build: cl /nologo /std:c++20 /EHsc /W4 /I. /IOptiScaler tests\nr_skin_mask_smoke.cpp
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

#include "../OptiScaler/shaders/dlssnr/DlssNr_SkinMask.h"

using namespace DlssNrSkinMask;

static int fails = 0;
static void expect(bool ok, const std::string& what)
{
    if (!ok)
    {
        std::printf("FAIL: %s\n", what.c_str());
        ++fails;
    }
}
static bool near(float a, float b, float e = 1e-5f) { return std::fabs(a - b) <= e; }

static Facts Good(uint32_t source = kAuto)
{
    Facts f;
    f.source = source;
    f.tapRunning = f.freshMap = f.gridFits = true;
    return f;
}

int main()
{
    // The key is clamped at every reader: anything out of range is auto
    expect(ClampSource(0) == kAuto && ClampSource(1) == kColour && ClampSource(2) == kModel, "in-range sources");
    expect(ClampSource(3) == kAuto && ClampSource(99) == kAuto && ClampSource(0xFFFFFFFFu) == kAuto,
           "out-of-range source reads as auto");

    // Ramp: smoothstep over centre +- width / 2
    expect(near(Ramp(kRampCentre - 0.5f * kRampWidth), 0.0f) && near(Ramp(kRampCentre + 0.5f * kRampWidth), 1.0f),
           "ramp ends");
    expect(near(Ramp(kRampCentre), 0.5f), "ramp middle");
    expect(Ramp(-0.3f) == 0.0f && Ramp(1.2f) == 1.0f, "ramp outside");
    expect(Ramp(std::numeric_limits<float>::quiet_NaN()) == 0.0f && Ramp(std::numeric_limits<float>::infinity()) == 0.0f,
           "ramp of a bad score is not skin");
    float last = -1.0f;
    bool monotonic = true;
    for (float s = -0.4f; s < 1.3f; s += 0.01f)
    {
        monotonic &= Ramp(s) >= last;
        last = Ramp(s);
    }
    expect(monotonic, "ramp is monotonic");

    // Token weights: nearer and more alike weigh more, never zero
    expect(TokenWeight(0.5f, 0.0f) > TokenWeight(0.5f, 0.3f), "alike token weighs more");
    expect(TokenWeight(0.5f, 5.0f) > 0.0f, "a very different token still has a floor");
    expect(near(TokenWeight(1.0f, 0.0f), 1.0f), "full bilinear, same colour = 1");
    expect(TokenWeight(0.0f, 0.0f) == 0.0f, "no bilinear share, no weight");

    // Temporal blend: half way, the old value held within the clamp, never leaves 0..1
    expect(near(BlendHistory(0.5f, 0.5f), 0.5f), "steady stays");
    expect(near(BlendHistory(0.0f, 1.0f), kHistoryWeight * kHistoryClamp), "a moving face is never smeared beyond the clamp");
    expect(near(BlendHistory(1.0f, 0.0f), 1.0f - kHistoryWeight * kHistoryClamp), "and a mask going away likewise");
    expect(BlendHistory(0.9f, 5.0f) <= 1.0f && BlendHistory(0.1f, -5.0f) >= 0.0f, "result stays in 0..1");

    // Grid check
    expect(GridFits(168, 96, 2534, 1426), "the captured grid fits its picture");
    expect(!GridFits(100, 96, 2534, 1426) && !GridFits(168, 50, 2534, 1426), "a grid that does not cover the picture");
    expect(!GridFits(400, 96, 2534, 1426), "a grid far larger than the picture");
    expect(!GridFits(0, 0, 100, 100) && !GridFits(10, 10, 0, 0), "empty");

    // Decisions
    {
        Decision d = Decide(Good(kAuto));
        expect(d.model && d.produce && d.why == Why::None, "auto + fresh map = model");
        d = Decide(Good(kModel));
        expect(d.model && d.produce, "model + fresh map = model");
        d = Decide(Good(kColour));
        expect(!d.model && !d.produce && d.why == Why::ChosenColour, "colour chosen = colour even with a fresh map");
        d = Decide(Good(7)); // out of range = auto
        expect(d.model, "an out-of-range source is auto");
    }
    {
        // The default path: nothing running = colour, for every source that is not the colour test too
        Facts f;
        for (uint32_t s : { kAuto, kModel })
        {
            f.source = s;
            const Decision d = Decide(f);
            expect(!d.model && !d.produce && d.why == Why::TapOff, "tap off = colour test");
        }
    }
    {
        Facts f = Good();
        f.d3d12 = false;
        expect(Decide(f).why == Why::UnsupportedApi && !Decide(f).model, "not Direct3D 12");
        f = Good();
        f.pass = false;
        expect(Decide(f).why == Why::PassFailed && !Decide(f).model, "pass unavailable");
        f = Good();
        f.gridFits = false;
        expect(Decide(f).why == Why::WrongGrid && !Decide(f).model, "grid does not fit");
        f = Good();
        f.freshMap = false; // the model did not run: stale
        expect(Decide(f).why == Why::Stale && !Decide(f).model, "no fresh map and nothing held");
        f.heldSize = true;
        f.heldAge = 2;
        Decision d = Decide(f);
        expect(d.model && !d.produce, "held over a call without the model");
        f.heldAge = kMaxHeldEvaluations + 1;
        expect(Decide(f).why == Why::Stale, "held too long");
        f.heldAge = 2;
        f.heldSize = false; // the picture changed size
        expect(Decide(f).why == Why::Stale, "held mask of another size");
    }
    {
        // the reader is on (ModelSkinMask) but has nothing for this model: its own words, not the ini key
        Facts f;
        f.source = kModel;
        f.tapEnabled = true;
        expect(Decide(f).why == Why::NoReading && !Decide(f).model, "reader on, no reading");
        expect(std::string(WhyText(Why::NoReading)).find("ModelSkinMask") == std::string::npos, "no-reading text does not tell to set the key");
        expect(std::string(WhyText(Why::NoReading)).find("reader") != std::string::npos, "no-reading text names the reader");
        expect(std::string(WhyText(Why::NoReading)).find("below") == std::string::npos, "no-reading text points at no line that may not be there");
        // the reader's state, from the box now / the value at start / whether it runs
        expect(ReaderStateOf(true, true, true) == ReaderState::Running, "reader: running");
        expect(ReaderStateOf(false, true, true) == ReaderState::Running, "reader: running with the box unticked since");
        expect(ReaderStateOf(false, false, false) == ReaderState::BoxOff, "reader: box off, off at start");
        expect(ReaderStateOf(true, false, false) == ReaderState::NeedsRestart, "reader: box on, but off at start");
        expect(ReaderStateOf(true, true, false) == ReaderState::GaveUp, "reader: started on and gave up");
        expect(ReaderStateOf(false, true, false) == ReaderState::GaveUp, "reader: gave up, box unticked since");
        expect(std::string(WhyText(Why::TapOff, ReaderState::GaveUp)).find("restart the game to try again") != std::string::npos,
               "reader that gave up: the text says restart to try again");
        expect(std::string(WhyText(Why::TapOff, ReaderState::GaveUp)).find("fault") != std::string::npos, "...and why");
    }
    {
        // The held mask's age: moves once per call whatever the route; a long gap (NR off) forgets it; "Faces only" reads
        // only the mask of the call before, up to kMaxHeldEvaluations calls ago
        uint32_t age = 0;
        uint64_t last = 0;
        auto tick = [&](uint64_t now) { age = AdvanceAge(age, last, now); last = now; };
        tick(1000);
        expect(age == 0 && !StyleMaskUsable(age), "no mask: the age stays 0");
        age = 1; // a mask was made in this call
        expect(!StyleMaskUsable(age), "the mask of this very call is not for the styles");
        tick(1016);
        expect(age == 2 && StyleMaskUsable(age), "the next call: the mask of the call before is usable");
        tick(1033);
        tick(1050);
        expect(age == 4 && StyleMaskUsable(age), "three calls later: still held");
        tick(1066);
        expect(age == 5 && !StyleMaskUsable(age), "older than the limit: expired for the styles, with the skin controls off too");
        age = 1;
        last = 1000;
        tick(1000 + kForgetAfterMs + 1); // Neural Rendering was off for a while
        expect(age == 0 && !StyleMaskUsable(age), "a long gap forgets the mask: the first call after NR returns uses none");
        age = 999;
        last = 0;
        tick(5);
        tick(6);
        expect(age == 1000, "the age stops at its cap");
    }
    for (Why w : { Why::None, Why::ChosenColour, Why::TapOff, Why::NoReading, Why::UnsupportedApi, Why::RouteSkipped, Why::ControlsOff, Why::Stale,
                   Why::WrongGrid, Why::PassFailed })
        expect(WhyText(w) != nullptr && WhyText(w)[0] != 0, "every reason has words");
    expect(std::string(WhyText(Why::UnsupportedApi)).find("Direct3D 12") != std::string::npos, "api text says Direct3D 12");
    // the menu's box, by its label (no ini key); with the box already on the text says restart and does not say to turn it on
    expect(std::string(WhyText(Why::TapOff)).find("Read skin from the model") != std::string::npos &&
               std::string(WhyText(Why::TapOff)).find("turn on") != std::string::npos &&
               std::string(WhyText(Why::TapOff)).find("ModelSkinMask") == std::string::npos,
           "off text names the box");
    expect(std::string(WhyText(Why::TapOff, ReaderState::NeedsRestart)).find("restart") != std::string::npos &&
               std::string(WhyText(Why::TapOff, ReaderState::NeedsRestart)).find("turn on") == std::string::npos,
           "off text with the box on says restart only");

    std::printf(fails ? "nr_skin_mask_smoke: %d FAILED\n" : "nr_skin_mask_smoke: all passed\n", fails);
    return fails ? 1 : 0;
}
