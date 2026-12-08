// Host test for the per-region look's rules (shaders/dlssnr/DlssNr_RegionLook.h): the key clamps, the ratio maths (the
// texture carries value / cap, the model multiplies it back), the per-pixel lerp and its 8-bit storage, and the
// decision (the game's own control mask wins over everything, every other reason is named), and the pass rule (which of
// several model passes follow the regions, resolved against the requested count) with the texture plan (passes with equal
// values share a texture, at most four different, more is refused). No GPU.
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
        f.engineRunsPass = true;
        expect(Decide(f) == Why::NvfpEngine, "an engine set on a pass the look needs turns it off");

        const auto only = [](unsigned on) { return [on](unsigned pass) { return pass == on; }; };
        expect(EngineBlocks(1, 1, only(0)), "engine on pass 1, look on pass 1");
        expect(EngineBlocks(2, 2, only(0)), "engine on pass 1: no skin readout, also for a look on pass 2");
        expect(!EngineBlocks(1, 2, only(1)), "engine on pass 2 only, look on pass 1: runs");
        expect(EngineBlocks(2, 2, only(1)), "engine on the chosen later pass");
        expect(EngineBlocks(kPassEvery, 3, only(2)), "every pass follows: any engine pass blocks");
        expect(EngineBlocks(kPassLast, 3, only(2)) && !EngineBlocks(kPassLast, 3, only(1)), "last pass");
        expect(!EngineBlocks(1, 1, only(1)), "a pass that does not run does not count");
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
        f.tooManyLooks = true;
        expect(Decide(f) == Why::TooManyLooks, "more than four different looks is off");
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
        f.tooManyLooks = true;
        expect(Decide(f) == Why::GameMask, "the game's mask wins over every other reason");
        f.mode = kModeOff;
        expect(Decide(f) == Why::Off, "key off says only off");
    }

    // The pass setting: 0 every pass, 1..30 that pass, above the requested count the last one; out of range reads as last
    expect(kPassDefault == 1 && kPassLast == 30 && kPassEvery == 0 && kMaxPasses == 30, "pass setting constants");
    expect(ClampPass(0) == 0 && ClampPass(1) == 1 && ClampPass(30) == 30 && ClampPass(31) == 30 &&
               ClampPass(0xFFFFFFFFu) == 30,
           "pass setting clamps to 0..30");
    expect(ResolvedPass(0, 3) == 0 && ResolvedPass(1, 3) == 1 && ResolvedPass(2, 3) == 2 && ResolvedPass(3, 3) == 3,
           "resolved pass: every pass and numbered passes");
    expect(ResolvedPass(5, 3) == 3 && ResolvedPass(30, 3) == 3 && ResolvedPass(30, 30) == 30 && ResolvedPass(99, 2) == 2,
           "resolved pass: a number above the requested count is the last pass");
    expect(ResolvedPass(1, 0) == 1 && ResolvedPass(30, 0) == 1 && ResolvedPass(30, 99) == 30,
           "resolved pass: the requested count is clamped to 1..30 too");
    {
        const auto follows = [](uint32_t setting, unsigned requested)
        {
            std::string s;
            for (unsigned p = 0; p < 6; ++p)
                s += PassFollows(p, setting, requested) ? '1' : '0';
            return s;
        };
        expect(follows(1, 1) == "100000" && follows(0, 1) == "100000" && follows(30, 1) == "100000",
               "one pass: it follows whatever the setting says (as in 0.1.41)");
        expect(follows(1, 3) == "100000", "default (pass 1) of three passes: the first only");
        expect(follows(2, 3) == "010000" && follows(3, 3) == "001000", "a numbered pass");
        expect(follows(0, 3) == "111000", "every pass: all that run");
        expect(follows(30, 3) == "001000" && follows(30, 2) == "010000", "last pass follows the requested count");
        expect(follows(5, 3) == "001000", "a number above the count is the last pass");
        expect(follows(30, 30) == "000000" && PassFollows(29, 30, 30) && !PassFollows(30, 30, 30),
               "pass numbers stop at the requested count");
        // the running pass count never enters: the same answer for a pass whether it is built or not
        expect(PassFollows(2, 30, 3) && !PassFollows(1, 30, 3), "last of three is pass 3 however many run");
    }

    // The texture plan
    {
        const auto local = [](float tone0, float tone1, float tone2, float structure)
        {
            static LocalValues v[kMaxPasses];
            for (unsigned i = 0; i < kMaxPasses; ++i)
                v[i] = { i == 0 ? tone0 : i == 1 ? tone1 : tone2, structure };
            return v;
        };
        // 1 pass: the plan is the one texture MakeRatios gives (what 0.1.41 made)
        {
            const Multipliers m { 0.5f, 0.25f, 1.0f, 1.0f, 1.0f };
            const Plan p = MakePlan(kPassDefault, 1, local(1.4f, 0.0f, 0.0f, 1.0f), m);
            const Ratios r = MakeRatios(1.4f, 1.0f, 0.5f, 0.25f, 1.0f, 1.0f, 1.0f);
            expect(p.textureCount == 1 && !p.tooMany && p.passTexture[0] == 0 && p.passTexture[1] == -1,
                   "plan: one pass, one texture");
            expect(p.textures[0].toneSkin == r.toneSkin && p.textures[0].toneRest == r.toneRest &&
                       p.textures[0].structureSkin == r.structureSkin && p.textures[0].structureRest == r.structureRest &&
                       p.textures[0].limited == r.limited,
                   "plan: the texture is MakeRatios of the pass's own values");
        }
        // 3 default passes, every pass: pass 1 has the Local tone, passes 2 and 3 tone 0: two textures, 2 and 3 share
        {
            const Plan p = MakePlan(kPassEvery, 3, local(1.0f, 0.0f, 0.0f, 1.0f), Multipliers {});
            expect(p.textureCount == 2 && !p.tooMany, "plan: 3 default passes need 2 textures");
            expect(p.passTexture[0] == 0 && p.passTexture[1] == 1 && p.passTexture[2] == 1 && p.passTexture[3] == -1,
                   "plan: passes 2 and 3 share the second texture");
            expect(p.Followers() == 3, "plan: three followers");
            expect(PassesText(p, 0) == "pass 1" && PassesText(p, 1) == "passes 2-3", "plan: log text of the passes");
        }
        // 30 default passes: still 2
        {
            const Plan p = MakePlan(kPassEvery, 30, local(1.0f, 0.0f, 0.0f, 1.0f), Multipliers {});
            expect(p.textureCount == 2 && !p.tooMany && p.Followers() == 30, "plan: 30 default passes need 2 textures");
            expect(PassesText(p, 1) == "passes 2-30", "plan: log text 2-30");
        }
        // the chosen pass alone, and the last one
        {
            const Plan p = MakePlan(2, 3, local(1.0f, 0.0f, 0.0f, 1.0f), Multipliers {});
            expect(p.textureCount == 1 && p.passTexture[0] == -1 && p.passTexture[1] == 0 && p.passTexture[2] == -1,
                   "plan: only the chosen pass follows");
            // pass 2 has Local tone 0: its tone ratio is 0 whatever the multipliers say
            expect(p.textures[0].toneSkin == 0.0f && p.textures[0].toneRest == 0.0f, "plan: a pass's own Local tone 0 stays 0");
            const Plan last = MakePlan(kPassLast, 3, local(1.0f, 0.5f, 0.75f, 1.0f), Multipliers { 2.0f, 1.0f, 1.0f, 1.0f, 3.0f });
            expect(last.textureCount == 1 && last.passTexture[2] == 0 && last.Followers() == 1, "plan: last pass");
            expect(near(last.textures[0].toneSkinValue, 1.5f) && near(last.textures[0].toneRestValue, 0.75f),
                   "plan: the last pass uses its own Local tone times the multipliers");
        }
        // equal values share one texture whatever the pass; five different looks are refused, four are not
        {
            const auto four = [](unsigned passes)
            {
                static LocalValues v[kMaxPasses];
                for (unsigned i = 0; i < kMaxPasses; ++i)
                    v[i] = { 0.3f * (float) i, 1.0f }; // every pass its own tone
                return MakePlan(kPassEvery, passes, v, Multipliers {});
            };
            expect(!four(4).tooMany && four(4).textureCount == 4 && four(4).passTexture[3] == 3, "plan: four different looks are kept");
            const Plan five = four(5);
            expect(five.tooMany, "plan: five different looks are refused");
            expect(MakePlan(kPassEvery, 30, local(1.0f, 0.4f, 0.8f, 1.0f), Multipliers {}).textureCount == 3,
                   "plan: 30 passes with three different values need three textures");
            // two values that store the same 8-bit channel are one texture
            LocalValues v[2] = { { 1.0f, 1.0f }, { 1.0f + 0.001f, 1.0f } };
            expect(MakePlan(kPassEvery, 2, v, Multipliers {}).textureCount == 1, "plan: values equal in 8 bits share");
        }
        // a null list or a bad count never walks off the arrays
        {
            expect(MakePlan(kPassEvery, 3, nullptr, Multipliers {}).textureCount == 0, "plan: no values, no textures");
            const Plan p = MakePlan(kPassEvery, 500, local(1.0f, 0.0f, 0.0f, 1.0f), Multipliers {});
            expect(p.textureCount == 2 && p.Followers() == 30, "plan: a count above 30 reads as 30");
        }
    }

    // Every reason has words; the constants block is the size the root signature's constant buffer expects
    for (uint32_t i = 0; i <= (uint32_t) Why::PassFailed; ++i)
        expect(WhyText((Why) i) != nullptr && WhyText((Why) i)[0] != 0, "reason " + std::to_string(i) + " has text");
    expect(sizeof(Constants) == 256, "constants are 256 bytes");
    // the reader's box in the menu, by its label (no ini key); with the box already on the text says restart only
    expect(std::string(WhyText(Why::TapOff)).find("Read skin from the model") != std::string::npos &&
               std::string(WhyText(Why::TapOff)).find("turn on") != std::string::npos &&
               std::string(WhyText(Why::TapOff)).find("ModelSkinMask") == std::string::npos,
           "tap-off text names the box");
    using DlssNrSkinMask::ReaderState;
    expect(std::string(WhyText(Why::TapOff, ReaderState::NeedsRestart)).find("restart") != std::string::npos &&
               std::string(WhyText(Why::TapOff, ReaderState::NeedsRestart)).find("turn on") == std::string::npos,
           "tap-off text with the box on says restart only");
    expect(std::string(WhyText(Why::TapOff)).find("Save Settings") != std::string::npos, "tap-off text names the button");
    expect(std::string(WhyText(Why::TapOff, ReaderState::GaveUp)).find("stopped after a fault") != std::string::npos &&
               std::string(WhyText(Why::TapOff, ReaderState::GaveUp)).find("turn on") == std::string::npos,
           "a reader that gave up says so, not 'turn on'");
    expect(std::string(WhyText(Why::TooManyLooks)).find("pick one pass in Apply on") != std::string::npos,
           "too-many-looks text says what to do");
    expect(std::string(WhyText(Why::None)).find("pass(es) that follow") != std::string::npos,
           "the running text says the Skin structure control is off on the passes that follow");

    // R6: the pass state, as one pure function
    {
        PassBuild b[6];
        PassFacts f;
        f.requested = 4;
        f.passes = b;
        f.chosen = 3;
        expect(PassStateOf(f) == PassState::Ready, "state: all built");
        b[1].built = false;
        expect(PassStateOf(f) == PassState::NotBuiltYet, "state: an earlier pass is not built yet");
        b[1].failed = true;
        expect(PassStateOf(f) == PassState::BuildFailed, "state: an earlier pass failed");
        b[1] = PassBuild {};
        b[3].built = false;
        b[3].failed = true;
        expect(PassStateOf(f) == PassState::Ready, "state: a failed pass AFTER the chosen one does not count");
        f.chosen = 0;
        expect(PassStateOf(f) == PassState::BuildFailed, "state: with Every pass a failed later pass is reported");
        b[3] = PassBuild {};
        b[2].built = false;
        f.chosen = 0;
        expect(PassStateOf(f) == PassState::NotBuiltYet, "state: with Every pass a pass not built yet is reported");
        b[2] = PassBuild {};
        f.chosen = 1;
        f.scratchFailed = true;
        expect(PassStateOf(f) == PassState::Ready, "state: pass 1 needs no scratch");
        f.chosen = 2;
        expect(PassStateOf(f) == PassState::BuildFailed, "state: passScratch missing for pass 2");
        f.scratchFailed = false;
        f.clampFailed = true;
        expect(PassStateOf(f) == PassState::BuildFailed, "state: passClampScratch missing for pass 2");
        f.clampFailed = false;
        f.clamp2Failed = true;
        expect(PassStateOf(f) == PassState::Ready, "state: passClampScratch2 is for the third pass on");
        f.chosen = 3;
        expect(PassStateOf(f) == PassState::BuildFailed, "state: passClampScratch2 missing for pass 3");
        f.requested = 2;
        f.chosen = 2;
        expect(PassStateOf(f) == PassState::Ready, "state: two passes never use passClampScratch2");
        f.passes = nullptr;
        f.chosen = 0;
        f.requested = 4;
        f.clamp2Failed = false;
        expect(PassStateOf(f) == PassState::Ready, "state: no list reads as all built");
    }

    // R7: only the textures a following pass below the call's pass count uses are written
    {
        LocalValues lv[4] = { { 1.0f, 1.0f }, { 0.0f, 0.5f }, { 0.0f, 0.5f }, { 0.0f, 0.25f } };
        const Plan p = MakePlan(kPassEvery, 4, lv, Multipliers {});
        bool used[kMaxTextures];
        expect(UsedTextures(p, 1, used) == 1 && used[0] && !used[1], "used: the Tune run (1 pass) needs pass 1's texture");
        expect(UsedTextures(p, 3, used) == 2 && used[0] && used[1] && !used[2], "used: three running passes, two looks");
        expect(UsedTextures(p, 4, used) == 3, "used: four running passes, three looks");
        const Plan only3 = MakePlan(3, 4, lv, Multipliers {});
        expect(UsedTextures(only3, 1, used) == 0 && !used[0], "used: chosen pass 3 is not running in a 1-pass call");
        expect(UsedTextures(only3, 2, used) == 0, "used: nor in a 2-pass call (not built yet)");
        expect(UsedTextures(only3, 3, used) == 1 && used[0], "used: it is in a 3-pass call");
        expect(UsedTextures(Plan {}, 4, used) == 0, "used: an empty plan");
    }

    // R4: the look's own age limit and what it reports
    {
        using namespace DlssNrSkinMask;
        expect(!LookMaskUsable(0) && !LookMaskUsable(1), "look mask: none, or this very call's, is not used");
        expect(LookMaskUsable(2) && LookMaskUsable(5), "look mask: age 5 (edit cache interval 4 at a model run) is used");
        expect(!LookMaskUsable(6), "look mask: age 6 is too old");
        expect(StyleMaskUsable(4) && !StyleMaskUsable(5), "Faces only keeps its limit of 4");
        expect(LookMaskUse(kAuto, 5, true) == LookMask::Used, "look mask: used at age 5");
        expect(LookMaskUse(kAuto, 6, true) == LookMask::TooOld, "look mask: too old at 6");
        expect(LookMaskUse(kAuto, 0, false) == LookMask::NoneYet, "look mask: none yet");
        expect(LookMaskUse(kAuto, 3, false) == LookMask::NoneYet, "look mask: not at rest reads as none");
        expect(LookMaskUse(kColour, 3, true) == LookMask::ColourTest, "look mask: Colour test is named");
        expect(std::string(LookMaskText(LookMask::ColourTest)).find("Colour test") != std::string::npos,
               "look mask text names Colour test");
    }

    if (fails == 0)
        std::printf("nr_region_look_smoke: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
