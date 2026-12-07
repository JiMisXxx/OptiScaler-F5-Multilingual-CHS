// Host test for the per-region look's rules (shaders/dlssnr/DlssNr_RegionLook.h): the key clamps, the ratio maths (the
// texture carries value / cap, the model multiplies it back), the per-pixel lerp and its 8-bit storage, and the
// decision (the game's own control mask wins over everything, every other reason is named). No GPU.
//
// Build: cl /nologo /std:c++20 /EHsc /W4 /I. /IOptiScaler tests\nr_region_look_smoke.cpp
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

#include "../OptiScaler/shaders/dlssnr/DlssNr_RegionLook.h"

using namespace DlssNrRegionLook;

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

static Facts Good()
{
    Facts f;
    f.mode = kModeOn;
    f.tapEnabled = true;
    f.forwarderExport = true;
    return f;
}

int main()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // The mode key reads 0 or 1; everything else is off
    expect(ClampMode(0) == kModeOff && ClampMode(1) == kModeOn, "in-range modes");
    expect(ClampMode(2) == kModeOff && ClampMode(0xFFFFFFFFu) == kModeOff, "out-of-range mode reads as off");

    // The multipliers are 0..3, not-a-number reads as 1 (no change)
    expect(ClampMultiplier(0.4f) == 0.4f && ClampMultiplier(0.0f) == 0.0f && ClampMultiplier(1.0f) == 1.0f, "in range");
    expect(ClampMultiplier(-3.0f) == 0.0f && ClampMultiplier(7.0f) == kMultiplierMax && ClampMultiplier(2.5f) == 2.5f,
           "clamped to 0..3");
    expect(kCap == 3.0f && kMultiplierMax == 3.0f, "the cap and the multiplier limit are 3");
    expect(ClampMultiplier(nan) == 1.0f, "nan reads as 1");

    // Ratios: value / cap, so the user's slider is what the model ends up with at multiplier 1
    expect(near(Ratio(1.0f), 1.0f / 3.0f) && near(Ratio(3.0f), 1.0f) && near(Ratio(0.0f), 0.0f), "ratio of a slider value");
    expect(Ratio(5.0f) == 1.0f && Ratio(-1.0f) == 0.0f && Ratio(nan) == 0.0f, "ratio clamps at the cap");
    // one 8-bit step is now 3 / 255 = 0.0118
    expect(std::fabs(Effective(Quantize(Ratio(1.4f))) - 1.4f) <= 0.0125f, "1.4 survives the 8-bit round trip within one step");
    expect(std::fabs(Effective(Quantize(Ratio(1.0f))) - 1.0f) <= 0.0125f, "1.0 survives the 8-bit round trip");
    expect(std::fabs(Effective(Quantize(Ratio(2.6f))) - 2.6f) <= 0.0125f, "2.6 survives the 8-bit round trip");

    // Ratios from the sliders and the four multipliers (all 1: skin = rest = the slider)
    {
        const Ratios r = MakeRatios(1.4f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, kCap);
        expect(near(r.toneRest, 1.4f / 3.0f) && near(r.toneSkin, 1.4f / 3.0f), "tone at multiplier 1");
        expect(near(r.structureRest, 1.0f / 3.0f) && near(r.structureSkin, 1.0f / 3.0f), "structure at multiplier 1");
    }
    {
        // skin softened to 0.25 of the tone, the rest untouched; structure the other way round
        const Ratios r = MakeRatios(1.4f, 1.0f, 0.25f, 1.0f, 1.0f, 0.5f, kCap);
        expect(near(r.toneSkin, 0.35f / 3.0f) && near(r.toneRest, 1.4f / 3.0f), "tone skin / rest multipliers");
        expect(near(r.structureSkin, 1.0f / 3.0f) && near(r.structureRest, 0.5f / 3.0f), "structure skin / rest multipliers");
    }
    {
        // a bad multiplier cannot push a ratio out of 0..1; not-a-number is 1; the product stops at the cap
        const Ratios r = MakeRatios(2.0f, 2.0f, 9.0f, -4.0f, nan, 2.0f, kCap);
        expect(r.toneSkin == 1.0f && r.structureSkin == 0.0f && near(r.toneRest, 2.0f / 3.0f) && r.structureRest == 1.0f,
               "multipliers are clamped inside the maths");
    }
    {
        // skin raised above the rest with multipliers above 1; 1.2 x 2.5 = 3.0 exactly at the cap, 2.0 x 3.0 stops there
        const Ratios r = MakeRatios(1.2f, 2.0f, 2.5f, 3.0f, 1.0f, 1.0f, kCap);
        expect(near(r.toneSkin, 1.0f) && r.toneSkin > r.toneRest && r.structureSkin == 1.0f && r.structureSkin > r.structureRest,
               "skin above the rest, product capped at 3");
    }

    // The texel: R = A = 1, G / B = lerp(rest, skin, mask)
    {
        const Ratios r = MakeRatios(2.0f, 2.0f, 0.5f, 0.25f, 1.0f, 1.0f, kCap); // rest 2/3, skin 1/3 and 1/6
        const Texel none = TexelFor(r, 0.0f), all = TexelFor(r, 1.0f), half = TexelFor(r, 0.5f);
        expect(none.r == 1.0f && none.a == 1.0f && all.r == 1.0f && all.a == 1.0f, "R and A stay at 1");
        expect(near(none.g, 2.0f / 3.0f) && near(none.b, 2.0f / 3.0f), "no mask: the rest values");
        expect(near(all.g, 1.0f / 3.0f) && near(all.b, 1.0f / 6.0f), "full mask: the skin values");
        expect(near(half.g, 0.5f) && near(half.b, 5.0f / 12.0f), "half mask: halfway");
        const Texel outside = TexelFor(r, 3.0f), bad = TexelFor(r, nan), below = TexelFor(r, -2.0f);
        expect(near(outside.g, 1.0f / 3.0f) && near(bad.g, 2.0f / 3.0f) && near(below.g, 2.0f / 3.0f),
               "the mask is clamped, not-a-number = none");
    }

    // The skin / rest gap limit (RegionLookMaxGap): both values move towards each other around their midpoint
    {
        expect(ClampMaxGap(nan) == kMaxGapDefault && kMaxGapDefault == 1.0f, "gap: not a number reads the default 1");
        expect(ClampMaxGap(-2.0f) == 0.0f && ClampMaxGap(9.0f) == 3.0f && ClampMaxGap(0.5f) == 0.5f, "gap: clamped to 0..3");
        // tone: slider 2, skin x0.25 = 0.5, rest x1 = 2.0 (gap 1.5). Structure equal on both sides.
        const auto tone = [&](float gap) { return MakeRatios(2.0f, 1.0f, 0.25f, 1.0f, 1.0f, 1.0f, gap); };
        {
            const Ratios r = tone(3.0f);
            expect(near(r.toneSkinValue, 0.5f) && near(r.toneRestValue, 2.0f) && !r.limited, "gap 3: no change");
        }
        {
            const Ratios r = tone(1.0f); // midpoint 1.25 stays, gap 1.0
            expect(near(r.toneSkinValue, 0.75f) && near(r.toneRestValue, 1.75f) && r.limited, "gap 1: both move, midpoint kept");
            expect(near(r.toneSkin, 0.75f / 3.0f) && near(r.toneRest, 1.75f / 3.0f), "gap 1: ratios follow the limited values");
            expect(near(r.structureSkinValue, 1.0f) && near(r.structureRestValue, 1.0f), "gap: structure that is equal is untouched");
        }
        {
            const Ratios r = tone(0.5f);
            expect(near(r.toneSkinValue, 1.0f) && near(r.toneRestValue, 1.5f), "gap 0.5");
        }
        {
            const Ratios r = tone(0.0f);
            expect(near(r.toneSkinValue, 1.25f) && near(r.toneRestValue, 1.25f), "gap 0: both equal the midpoint");
        }
        {
            // exactly at the limit is not limited
            const Ratios r = MakeRatios(2.0f, 1.0f, 0.5f, 1.0f, 1.0f, 1.0f, 1.0f);
            expect(near(r.toneSkinValue, 1.0f) && near(r.toneRestValue, 2.0f) && !r.limited, "a gap equal to the limit stays");
        }
        {
            // skin above rest works the same way; structure is limited on its own
            const Ratios r = MakeRatios(1.0f, 1.0f, 3.0f, 3.0f, 0.0f, 1.0f, 1.0f);
            expect(near(r.toneSkinValue, 2.0f) && near(r.toneRestValue, 1.0f), "skin above rest: midpoint 1.5 kept, gap 1");
            expect(near(r.structureSkinValue, 2.5f) && near(r.structureRestValue, 1.5f), "structure limited separately (3 and 1 -> 2.5 and 1.5)");
        }
        {
            // range edges: 0 and 3 stay inside 0..3 after the move
            const Ratios r = MakeRatios(1.0f, 1.0f, 3.0f, 0.0f, 0.0f, 3.0f, 1.0f);
            expect(near(r.toneSkinValue, 2.0f) && near(r.toneRestValue, 1.0f), "edge: 3 and 0 -> 2 and 1");
            expect(near(r.structureSkinValue, 1.0f) && near(r.structureRestValue, 2.0f), "edge: 0 and 3 -> 1 and 2");
            for (float v : { r.toneSkin, r.toneRest, r.structureSkin, r.structureRest })
                expect(v >= 0.0f && v <= 1.0f, "edge: ratios inside 0..1");
        }
        {
            float skin = 3.0f, rest = 0.0f;
            LimitGap(skin, rest, nan); // the default 1
            expect(near(skin - rest, 1.0f) && near(skin + rest, 3.0f), "not-a-number limit reads 1");
        }
    }

    // A texel as stored: 8-bit, round to nearest
    expect(Quantize(0.0f) == 0 && Quantize(1.0f) == 255 && Quantize(0.5f) == 128 && Quantize(2.0f) == 255 &&
               Quantize(-1.0f) == 0,
           "quantize");

    // The decision: off unless everything holds, and the game's mask beats every other reason
    expect(Decide(Good()) == Why::None, "the good case runs");
    {
        Facts f = Good();
        f.engineRunsPass0 = true;
        expect(Decide(f) == Why::NvfpEngine, "the NVFP4 engine running pass 1 takes no control texture");
    }

    {
        Facts f = Good();
        f.mode = kModeOff;
        expect(Decide(f) == Why::Off, "mode 0 is off");
        f.mode = 7;
        expect(Decide(f) == Why::Off, "an out-of-range mode is off");
        f = Good();
        f.d3d12 = false;
        expect(Decide(f) == Why::UnsupportedApi, "Vulkan is off");
        f = Good();
        f.tapEnabled = false;
        expect(Decide(f) == Why::TapOff, "no reader, no mask: off");
        f = Good();
        f.forwarderExport = false;
        expect(Decide(f) == Why::NoExport, "an old forwarder is off");
        f = Good();
        f.proxyBackend = true;
        expect(Decide(f) == Why::ProxyBackend, "the driver path is off");
        f = Good();
        f.port = true;
        expect(Decide(f) == Why::Port, "the port is off");
        f = Good();
        f.requestedPasses = 2;
        expect(Decide(f) == Why::MorePasses, "more than one pass is off");
        f = Good();
        f.packed = true;
        expect(Decide(f) == Why::CompressEdges, "Compress screen edges is off");
        f = Good();
        f.passFailed = true;
        expect(Decide(f) == Why::PassFailed, "a failed pass latches it off");
    }
    {
        // the game's own mask wins, whatever else is true; and with the key off it stays quiet (Off, not GameMask)
        Facts f = Good();
        f.gameMask = true;
        expect(Decide(f) == Why::GameMask, "the game's mask is never replaced");
        f.d3d12 = false;
        f.tapEnabled = false;
        f.requestedPasses = 3;
        expect(Decide(f) == Why::GameMask, "the game's mask wins over every other reason");
        f.mode = kModeOff;
        expect(Decide(f) == Why::Off, "key off says only off");
    }

    // Every reason has words; the constants block is the size the root signature's constant buffer expects
    for (uint32_t i = 0; i <= (uint32_t) Why::PassFailed; ++i)
        expect(WhyText((Why) i) != nullptr && WhyText((Why) i)[0] != 0, "reason " + std::to_string(i) + " has text");
    expect(sizeof(Constants) == 256, "constants are 256 bytes");

    if (fails == 0)
        std::printf("nr_region_look_smoke: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
