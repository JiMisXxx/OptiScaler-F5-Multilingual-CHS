// Host check of the post-NR stack's picture adjustments (DlssNr_LutCustom.h, PR #370) and how they join the stack
// (DlssNr_LutChain.h), baked off the render thread (DlssNr_LutChainAsync.h). No GPU and no game.
// cl /std:c++20 /EHsc /W4 tests/f5lut_adjust_smoke.cpp
#include "../OptiScaler/dlssnr/DlssNr_LutChainAsync.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <thread>

static int fails = 0;
#define CHECK(c)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            printf("FAIL line %d: %s\n", __LINE__, #c);                                                                \
            ++fails;                                                                                                   \
        }                                                                                                              \
    } while (0)

using namespace DlssNr;

template <typename T> struct Opt
{
    T v;
    T value_or_default() const { return v; }
};

struct FakeConfig
{
    static constexpr int kPostLutLayers = 4;
    Opt<std::string> DlssNrPostLutFile[4] { { "" }, { "" }, { "" }, { "" } };
    Opt<float> DlssNrPostLutStrength[4] { { 1.0f }, { 1.0f }, { 1.0f }, { 1.0f } };
    Opt<int> DlssNrPostLutInput[4] { { -1 }, { -1 }, { -1 }, { -1 } };
    Opt<bool> DlssNrPostLutEnabled[4] { { true }, { true }, { true }, { true } };
    Opt<bool> DlssNrPostLutStackEnabled { true };
    Opt<float> DlssNrPostLutExposure { 0.0f }, DlssNrPostLutBrightness { 0.0f }, DlssNrPostLutGamma { 0.0f },
        DlssNrPostLutBlacks { 0.0f }, DlssNrPostLutWhites { 0.0f }, DlssNrPostLutContrast { 0.0f },
        DlssNrPostLutTemperature { 0.0f }, DlssNrPostLutSaturation { 0.0f };
};

static const FrameDecode kDecodes[] = { FrameDecode::Srgb, FrameDecode::Gamma22, FrameDecode::LinearHdr,
                                        FrameDecode::Pq };

static float Luma(const float v[3]) { return 0.2126f * v[0] + 0.7152f * v[1] + 0.0722f * v[2]; }

static bool Finite01(const float v[3])
{
    for (int c = 0; c < 3; ++c)
        if (!std::isfinite(v[c]) || v[c] < 0.0f || v[c] > 1.0f)
            return false;
    return true;
}

// Hue angle in Oklab of a display value decoded for `d`, in radians.
static float Hue(FrameDecode d, const float display[3])
{
    float light[3], lab[3];
    Adjust::DisplayToLight(d, display, light);
    Adjust::LinearToOklab(light, lab);
    return std::atan2(lab[2], lab[1]);
}

static float Chroma(FrameDecode d, const float display[3])
{
    float light[3], lab[3];
    Adjust::DisplayToLight(d, display, light);
    Adjust::LinearToOklab(light, lab);
    return std::hypot(lab[1], lab[2]);
}

static float HueDiff(float a, float b)
{
    float d = std::fabs(a - b);
    return d > 3.14159265f ? 6.2831853f - d : d;
}

// dlssnr_lut.hlsl's Linear HDR path at white 1, ported from the shader (not from DlssNr_LutCustom.h): the light is
// handed to the lattice as sRGB(NeutwoEncode(light)), the graded display goes back through NeutwoDecode, and unless the
// lattice holds light (OutputsLight: written as it is) the near-white guard blends to the result's display-linear value times the input's own
// Neutwo scalar.
static void TailLinearHdr(const Lut3D& lut, const float light[3], float out[3])
{
    const auto srgbToLinear = [](float v)
    {
        v = std::max(v, 0.0f);
        return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
    };
    const auto linearToSrgb = [](float v)
    {
        v = std::clamp(v, 0.0f, 1.0f);
        return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    };
    if (lut.outputsLight)
    {
        // a lattice of light: looked up at the light, written as light
        SampleLatticeOfLight(lut, light, out);
        return;
    }
    float m = 0.0f;
    for (int c = 0; c < 3; ++c)
        m = std::max(m, std::max(light[c], 0.0f));
    const float neutwo = m / std::sqrt(m * m + 1.0f);
    float display[3], graded[3], y[3], ym = 0.0f;
    for (int c = 0; c < 3; ++c)
        display[c] = linearToSrgb(m > 0.0f ? std::max(light[c], 0.0f) * (neutwo / m) : 0.0f);
    SampleLut(lut, display, graded);
    for (int c = 0; c < 3; ++c)
        ym = std::max(ym, y[c] = srgbToLinear(graded[c]));
    const float yc = std::min(ym, 0.999999f);
    const float x = yc / std::sqrt(std::max(1.0f - yc * yc, 1e-8f));
    for (int c = 0; c < 3; ++c)
        out[c] = ym > 0.0f ? y[c] * (x / ym) : y[c];
    if (lut.outputsLight)
        return;
    const float back = m > 1e-6f ? m / neutwo : 1.0f;
    const float nearWhite = std::max({ display[0], display[1], display[2], graded[0], graded[1], graded[2] });
    const float t = std::clamp((nearWhite - 0.80f) / 0.15f, 0.0f, 1.0f);
    const float w = t * t * (3.0f - 2.0f * t);
    for (int c = 0; c < 3; ++c)
        out[c] = out[c] + (y[c] * back - out[c]) * w;
}

using Setter = void (*)(CustomLutParams&, float);
struct ControlCase
{
    const char* name;
    Setter set;
    float limit;
};

static const ControlCase kControls[] = {
    { "exposure", [](CustomLutParams& p, float v) { p.exposure = v; }, kAdjustExposureMax },
    { "brightness", [](CustomLutParams& p, float v) { p.brightness = v; }, kAdjustControlMax },
    { "gamma", [](CustomLutParams& p, float v) { p.gamma = v; }, kAdjustControlMax },
    { "blacks", [](CustomLutParams& p, float v) { p.blacks = v; }, kAdjustControlMax },
    { "whites", [](CustomLutParams& p, float v) { p.whites = v; }, kAdjustControlMax },
    { "contrast", [](CustomLutParams& p, float v) { p.contrast = v; }, kAdjustControlMax },
    { "temperature", [](CustomLutParams& p, float v) { p.temperature = v; }, kAdjustControlMax },
    { "saturation", [](CustomLutParams& p, float v) { p.saturation = v; }, kAdjustControlMax },
};

int main()
{
    // 1. Neutral is the input, bit for bit, and no entry in the stack: nothing is baked or dispatched.
    {
        const CustomLutParams neutral {};
        CHECK(IsNeutralCustomLut(neutral));
        for (FrameDecode d : kDecodes)
            for (float r = 0.0f; r <= 1.0f; r += 0.0625f)
                for (float g = 0.0f; g <= 1.0f; g += 0.125f)
                {
                    const float in[3] = { r, g, 1.0f - r };
                    float out[3];
                    CustomLutApply(neutral, d, in, out);
                    CHECK(std::memcmp(in, out, sizeof(in)) == 0);
                }

        // a neutral lattice, were one baked, is the identity lattice exactly
        const Lut3D id = BuildCustomLut(neutral, FrameDecode::Srgb);
        bool identity = id.size == kAdjustLutSize;
        for (int b = 0; b < id.size && identity; ++b)
            for (int g = 0; g < id.size; ++g)
                for (int r = 0; r < id.size; ++r)
                {
                    const float* v = &id.rgb[(((size_t) b * id.size + g) * id.size + r) * 3];
                    const float n = (float) (id.size - 1);
                    if (v[0] != (float) r / n || v[1] != (float) g / n || v[2] != (float) b / n)
                        identity = false;
                }
        CHECK(identity);

        FakeConfig cfg;
        CHECK(PostLutEntries(cfg).size() == 4);
        DlssNr_LutChainState chain;
        CHECK(!DlssNr_LutChainEnsure(&chain, PostLutEntries(cfg)));
        CHECK(!chain.wanted && !chain.Loaded() && !chain.adjust.Loaded());

        // within float noise of 0 counts as 0 (a slider dragged back), and so does NaN
        cfg.DlssNrPostLutGamma.v = 5e-5f;
        cfg.DlssNrPostLutSaturation.v = std::nanf("");
        CHECK(PostLutEntries(cfg).size() == 4);
    }

    // 2. Each control moves its own way, monotonically, on SDR and on both HDR decodes. Measured on a grey ramp (the
    //    tone controls and exposure: luminance never falls as the input rises, and rises / falls with the control).
    for (FrameDecode d : kDecodes)
        for (const ControlCase& cc : kControls)
            for (float sign : { -1.0f, 1.0f })
                for (float amount : { 0.25f, 1.0f })
                {
                    CustomLutParams p {};
                    cc.set(p, sign * amount * cc.limit);
                    float prev = -1.0f;
                    bool monotonic = true, finite = true;
                    for (int i = 0; i <= 256; ++i)
                    {
                        const float v = (float) i / 256.0f;
                        const float in[3] = { v, v, v };
                        float out[3];
                        CustomLutApply(p, d, in, out);
                        finite = finite && Finite01(out);
                        const float y = Luma(out);
                        if (y < prev - 1e-5f)
                            monotonic = false;
                        prev = y;
                    }
                    if (!monotonic || !finite)
                        printf("  %s %+.2f decode %d: monotonic %d finite %d\n", cc.name, sign * amount * cc.limit,
                               (int) d, monotonic, finite);
                    CHECK(monotonic && finite);
                }

    // Direction on a mid grey (0.46 display, ~0.18 light) and endpoints the tone curves keep.
    for (FrameDecode d : kDecodes)
    {
        const float grey[3] = { 0.46f, 0.46f, 0.46f };
        const float black[3] = { 0.0f, 0.0f, 0.0f };
        const float white[3] = { 1.0f, 1.0f, 1.0f };
        const auto out = [&](const CustomLutParams& p, const float in[3], float o[3]) { CustomLutApply(p, d, in, o); };
        float a[3], b[3];

        for (const char* name : { "exposure", "gamma", "blacks", "whites" })
            for (const ControlCase& cc : kControls)
                if (std::strcmp(cc.name, name) == 0)
                {
                    CustomLutParams up {}, down {};
                    cc.set(up, 0.5f * cc.limit);
                    cc.set(down, -0.5f * cc.limit);
                    out(up, grey, a);
                    out(down, grey, b);
                    if (!(Luma(a) > 0.46f && Luma(b) < 0.46f))
                        printf("  %s on grey decode %d: up %.4f down %.4f\n", name, (int) d, Luma(a), Luma(b));
                    CHECK(Luma(a) > 0.46f && Luma(b) < 0.46f);
                }

        // tone curves keep black and white (brightness moves black only, exposure moves everything)
        for (const char* name : { "gamma", "blacks", "whites", "contrast" })
            for (const ControlCase& cc : kControls)
                if (std::strcmp(cc.name, name) == 0)
                    for (float v : { -1.0f, 1.0f })
                    {
                        CustomLutParams p {};
                        cc.set(p, v);
                        out(p, black, a);
                        out(p, white, b);
                        CHECK(Luma(a) < 1e-4f);
                        CHECK(Luma(b) > 1.0f - 1e-3f);
                    }

        CustomLutParams bright {};
        bright.brightness = 1.0f;
        out(bright, black, a);
        CHECK(a[0] > 0.1f && std::fabs(a[0] - a[1]) < 1e-5f && std::fabs(a[1] - a[2]) < 1e-5f); // a grey black level
        bright.brightness = -1.0f;
        out(bright, grey, b);
        CHECK(Luma(b) < 0.46f);

        // contrast: a dark grey darker and a light grey lighter with more, the other way with less
        CustomLutParams con {};
        con.contrast = 0.5f;
        const float dark[3] = { 0.2f, 0.2f, 0.2f }, light[3] = { 0.8f, 0.8f, 0.8f };
        out(con, dark, a);
        out(con, light, b);
        CHECK(a[0] < 0.2f && b[0] > 0.8f);
        con.contrast = -0.5f;
        out(con, dark, a);
        out(con, light, b);
        CHECK(a[0] > 0.2f && b[0] < 0.8f);

        // temperature: warm puts red over blue on a grey and keeps its luminance (in light)
        CustomLutParams warm {};
        warm.temperature = 1.0f;
        out(warm, grey, a);
        CHECK(a[0] > a[2]);
        {
            float lin[3], linIn[3];
            Adjust::DisplayToLight(d, a, lin);
            Adjust::DisplayToLight(d, grey, linIn);
            CHECK(std::fabs(Luma(lin) / Luma(linIn) - 1.0f) < 0.01f);
        }
        warm.temperature = -1.0f;
        out(warm, grey, a);
        CHECK(a[2] > a[0]);

        // saturation: more chroma / less chroma, hue kept; -1 is grey
        const float orange[3] = { 0.8f, 0.45f, 0.2f };
        CustomLutParams sat {};
        sat.saturation = 0.5f;
        out(sat, orange, a);
        CHECK(Chroma(d, a) > Chroma(d, orange));
        CHECK(HueDiff(Hue(d, a), Hue(d, orange)) < 0.02f);
        sat.saturation = -0.5f;
        out(sat, orange, a);
        CHECK(Chroma(d, a) < Chroma(d, orange));
        CHECK(HueDiff(Hue(d, a), Hue(d, orange)) < 0.02f);
        sat.saturation = -1.0f;
        out(sat, orange, a);
        CHECK(std::fabs(a[0] - a[1]) < 2e-3f && std::fabs(a[1] - a[2]) < 2e-3f);
    }

    // 3. Extremes: every control at both ends together, over the whole cube, gives finite 0..1 values; saturated
    //    colours pushed past the primaries (exposure up on SDR, saturation up) keep their hue (one scalar, no clip).
    for (FrameDecode d : kDecodes)
    {
        for (float s : { -1.0f, 1.0f })
        {
            CustomLutParams p;
            p.exposure = s * 3.0f;
            p.brightness = p.gamma = p.blacks = p.whites = p.contrast = p.temperature = p.saturation = s;
            const Lut3D lut = BuildCustomLut(p, d);
            bool ok = lut.size == (d == FrameDecode::LinearHdr ? kAdjustLutSizeLinearHdr : kAdjustLutSize);
            for (float v : lut.rgb)
                ok = ok && std::isfinite(v) && v >= 0.0f && v <= 1.0f;
            CHECK(ok);
        }
        // out of range and NaN are clamped / neutral, never NaN out
        CustomLutParams wild;
        wild.exposure = 1e9f;
        wild.contrast = -1e9f;
        wild.saturation = std::nanf("");
        float o[3];
        const float in[3] = { 0.3f, 0.6f, 0.9f };
        CustomLutApply(wild, d, in, o);
        CHECK(Finite01(o));

        CustomLutParams exp {};
        exp.exposure = 2.0f;
        const float red[3] = { 0.9f, 0.3f, 0.2f };
        CustomLutApply(exp, d, red, o);
        CHECK(HueDiff(Hue(d, o), Hue(d, red)) < 0.03f);
        CustomLutParams sat {};
        sat.saturation = 1.0f;
        const float blue[3] = { 0.1f, 0.2f, 0.95f };
        CustomLutApply(sat, d, blue, o);
        CHECK(Finite01(o));
        {
            const float turn = HueDiff(Hue(d, o), Hue(d, blue));
            // the white that lifts a channel left just below 0 (within the 2% margin) turns a near-primary blue ~3 deg
            if (turn >= 0.06f)
                printf("   saturation +1 on a near-primary blue, decode %d: hue turns %.3f rad\n", (int) d, turn);
            CHECK(turn < 0.06f);
        }
    }

    // 4. SDR vs HDR: on SDR the top of the range is white and exposure up saturates there; on Linear HDR the top is
    //    open-ended light, so exposure up keeps highlights apart (never two different highlights to one value) and
    //    the lattice is laid out over log light.
    {
        CustomLutParams p {};
        p.exposure = 2.0f;
        const float hi1[3] = { 0.9f, 0.9f, 0.9f }, hi2[3] = { 0.97f, 0.97f, 0.97f };
        float a[3], b[3];
        CustomLutApply(p, FrameDecode::Srgb, hi1, a);
        CustomLutApply(p, FrameDecode::Srgb, hi2, b);
        CHECK(a[0] >= 0.9999f && b[0] >= 0.9999f); // SDR: both over white
        CustomLutApply(p, FrameDecode::LinearHdr, hi1, a);
        CustomLutApply(p, FrameDecode::LinearHdr, hi2, b);
        CHECK(a[0] < b[0] && b[0] < 1.0f && a[0] > 0.9f); // HDR: brighter, still apart, below the top

        // exposure on Linear HDR is a light gain: mid grey light x4 for +2 EV
        const float grey[3] = { 0.46f, 0.46f, 0.46f };
        float lIn[3], lOut[3];
        CustomLutApply(p, FrameDecode::LinearHdr, grey, a);
        Adjust::DisplayToLight(FrameDecode::LinearHdr, grey, lIn);
        Adjust::DisplayToLight(FrameDecode::LinearHdr, a, lOut);
        CHECK(std::fabs(lOut[0] / lIn[0] - 4.0f) < 0.01f);

        CHECK(BuildCustomLut(p, FrameDecode::LinearHdr).latticeCoord == kLatticeLinearHdr);
        CHECK(BuildCustomLut(p, FrameDecode::Srgb).latticeCoord == kLatticeEven);
        CHECK(CustomLutKey(p, FrameDecode::Srgb) != CustomLutKey(p, FrameDecode::LinearHdr));
    }

    // 5. In the stack: the adjustments are one entry after the files while a control is off 0 and the stack is on;
    //    alone they are their own lattice (no resample); after a file they are baked with it, and the bake matches
    //    applying the file then the adjustments.
    {
        FakeConfig cfg;
        cfg.DlssNrPostLutSaturation.v = 0.5f;
        auto e = PostLutEntries(cfg);
        CHECK(e.size() == 5 && e[4].adjustments && e[4].adjust.saturation == 0.5f);
        cfg.DlssNrPostLutStackEnabled.v = false;
        CHECK(PostLutEntries(cfg).size() == 4); // switched off with the stack
        cfg.DlssNrPostLutStackEnabled.v = true;

        DlssNr_LutChainState chain;
        CHECK(DlssNr_LutChainEnsure(&chain, PostLutEntries(cfg), FrameDecode::LinearHdr));
        CHECK(chain.wanted && chain.Loaded() && chain.baked.size == kAdjustLutSizeLinearHdr &&
              chain.baked.latticeCoord == kLatticeLinearHdr && chain.strength == 1.0f);
        CHECK(chain.baked.rgb == chain.adjust.lut.rgb);
        CHECK(chain.description.find(kAdjustmentsName) != std::string::npos);
        const std::string keyHdr = chain.key;

        // the same controls again bake nothing new; a new decode does
        CHECK(DlssNr_LutChainEnsure(&chain, PostLutEntries(cfg), FrameDecode::LinearHdr) && chain.key == keyHdr);
        CHECK(DlssNr_LutChainEnsure(&chain, PostLutEntries(cfg), FrameDecode::Srgb) && chain.key != keyHdr &&
              chain.baked.latticeCoord == kLatticeEven);

        // back to neutral: nothing wanted, everything let go
        cfg.DlssNrPostLutSaturation.v = 0.0f;
        CHECK(!DlssNr_LutChainEnsure(&chain, PostLutEntries(cfg), FrameDecode::Srgb));
        CHECK(!chain.wanted && !chain.Loaded() && !chain.adjust.Loaded() && chain.key.empty());

        // a file layer (a warm grade in a .cube) then the adjustments
        const std::string path =
            (std::filesystem::temp_directory_path() / "f5lut_adjust_smoke_layer.cube").string();
        {
            std::ofstream f(path);
            CHECK(f.good());
            const int n = 9;
            f << "LUT_3D_SIZE " << n << "\n";
            for (int b = 0; b < n; ++b)
                for (int g = 0; g < n; ++g)
                    for (int r = 0; r < n; ++r)
                        f << std::min(1.0f, r / 8.0f * 1.1f) << " " << g / 8.0f << " " << b / 8.0f * 0.9f << "\n";
        }
        cfg.DlssNrPostLutFile[0].v = path;
        cfg.DlssNrPostLutContrast.v = 0.4f;
        cfg.DlssNrPostLutTemperature.v = -0.3f;
        for (FrameDecode d : { FrameDecode::Srgb, FrameDecode::LinearHdr })
        {
            DlssNr_LutChainState both;
            CHECK(DlssNr_LutChainEnsure(&both, PostLutEntries(cfg), d));
            // Linear HDR: laid out over log light at the largest size, as a conversion is; SDR: the largest member's size
            CHECK(both.Loaded() && both.strength == 1.0f &&
                  both.baked.size == (d == FrameDecode::LinearHdr ? kChainMaxSize : kAdjustLutSize));
            CHECK(both.baked.latticeCoord == (d == FrameDecode::LinearHdr ? kLatticeLinearHdr : kLatticeEven));

            float worst = 0.0f;
            for (int i = 0; i < 500; ++i)
            {
                const float in[3] = { (float) ((i * 37) % 101) / 100.0f, (float) ((i * 53) % 97) / 96.0f,
                                      (float) ((i * 71) % 89) / 88.0f };
                float viaFile[3], expect[3], got[3];
                SampleLut(both.layers[0].lut, in, viaFile);
                if (d == FrameDecode::LinearHdr)
                {
                    // the pass's near-white guard on the file's result (baked in, as the pass would have applied it),
                    // then the adjustments; the bake holds light, compared as display values
                    float guarded[3];
                    Adjust::BakeNearWhiteGuard(in, viaFile, guarded);
                    std::copy(guarded, guarded + 3, viaFile);
                }
                CustomLutApply(PostLutAdjustments(cfg), d, viaFile, expect);
                if (both.baked.outputsLight)
                {
                    float light[3], graded[3];
                    Adjust::DisplayToLight(d, in, light);
                    SampleLatticeOfLight(both.baked, light, graded);
                    Adjust::LightToDisplay(d, graded, got);
                }
                else
                    SampleLut(both.baked, in, got);
                for (int c = 0; c < 3; ++c)
                    worst = std::max(worst, std::fabs(expect[c] - got[c]));
            }
            printf("  file + adjustments baked vs one after the other (decode %d): worst %.4f\n", (int) d, worst);
            CHECK(worst < 0.02f);
        }

        // a broken file keeps the last good chain, but a change to the adjustments is still baked
        {
            DlssNr_LutChainState s;
            CHECK(DlssNr_LutChainEnsure(&s, PostLutEntries(cfg)));
            cfg.DlssNrPostLutFile[0].v = path + ".missing.cube";
            DlssNr_LutChainEnsure(&s, PostLutEntries(cfg));
            const std::string keyBroken = s.key;
            cfg.DlssNrPostLutContrast.v = -0.4f;
            CHECK(DlssNr_LutChainEnsure(&s, PostLutEntries(cfg)) && s.key != keyBroken);
        }
        std::filesystem::remove(path);
    }

    // 6. Off the render thread (DlssNr_LutChainAsync.h): Ensure returns at once with the last good lattice, the newest
    //    request ends up shown, a shown lattice always is the bake its key names, results never go back in order, a
    //    clear drops what was in flight, a broken file keeps the last good chain, and destruction mid-bake is clean.
    {
        DlssNr_LutChainAsync::ClearSharedForTest();
        FakeConfig cfg;
        DlssNr_LutChainAsync async;

        // first bake: nothing shown yet, said to be on its way
        cfg.DlssNrPostLutSaturation.v = 0.01f;
        CHECK(!async.Ensure(PostLutEntries(cfg), FrameDecode::Srgb));
        CHECK(async.wanted && async.preparing && !async.Loaded());

        // a burst of 50 changes, one per "frame"
        std::vector<CustomLutParams> asked(1);
        asked[0] = PostLutAdjustments(cfg);
        std::vector<uint64_t> seqOf(1, async.RequestedSeq());
        double worstMs = 0.0;
        uint64_t lastShown = 0;
        bool consistent = true, ordered = true;
        int previews = 0; // results shown while the burst still ran: the live preview
        for (int i = 1; i <= 50; ++i)
        {
            cfg.DlssNrPostLutSaturation.v = 0.01f * (float) (i + 1);
            cfg.DlssNrPostLutContrast.v = 0.005f * (float) i;
            const auto t0 = std::chrono::steady_clock::now();
            async.Ensure(PostLutEntries(cfg), FrameDecode::Srgb);
            worstMs = std::max(worstMs,
                               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            asked.push_back(PostLutAdjustments(cfg));
            seqOf.push_back(async.RequestedSeq());

            if (async.shownSeq < lastShown)
                ordered = false;
            if (async.shownSeq != lastShown)
                ++previews;
            lastShown = async.shownSeq;
            if (async.Loaded())
            {
                // the shown lattice is exactly the bake of the request its result was made for, under that bake's key
                const size_t at = (size_t) (std::find(seqOf.begin(), seqOf.end(), async.shownSeq) - seqOf.begin());
                if (at >= asked.size() ||
                    async.key.find(CustomLutKey(asked[at], FrameDecode::Srgb)) == std::string::npos ||
                    async.baked.rgb != BuildCustomLut(asked[at], FrameDecode::Srgb).rgb)
                    consistent = false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        printf("  async burst: Ensure worst %.3f ms, %llu requests, %d shown on the way\n", worstMs,
               (unsigned long long) async.RequestedSeq(), previews);
        CHECK(consistent && ordered);
        // (timings are printed, not checked: a loaded machine must not fail this; section 8 checks the order exactly)

        async.WaitIdleForTest();
        async.Ensure(PostLutEntries(cfg), FrameDecode::Srgb); // unchanged: nothing new asked for
        CHECK(async.shownSeq == seqOf.back() && async.Loaded() && !async.preparing);
        CHECK(async.baked.rgb == BuildCustomLut(asked.back(), FrameDecode::Srgb).rgb);
        {
            DlssNr_LutChainState sync;
            DlssNr_LutChainEnsure(&sync, PostLutEntries(cfg), FrameDecode::Srgb);
            CHECK(async.key == sync.key && async.description == sync.description && async.strength == sync.strength);
        }

        // a clear is shown at once and drops what was asked for before it
        cfg.DlssNrPostLutGamma.v = 0.3f;
        async.Ensure(PostLutEntries(cfg), FrameDecode::Srgb);
        CustomLutParams none {};
        cfg.DlssNrPostLutSaturation.v = cfg.DlssNrPostLutContrast.v = cfg.DlssNrPostLutGamma.v = 0.0f;
        CHECK(IsNeutralCustomLut(PostLutAdjustments(cfg)) && IsNeutralCustomLut(none));
        CHECK(!async.Ensure(PostLutEntries(cfg), FrameDecode::Srgb));
        CHECK(!async.Loaded() && !async.wanted && async.key.empty());
        async.WaitIdleForTest();
        CHECK(!async.Ensure(PostLutEntries(cfg), FrameDecode::Srgb) && !async.Loaded());

        // used again after the worker ended: started again, shown again
        cfg.DlssNrPostLutTemperature.v = 0.4f;
        async.Ensure(PostLutEntries(cfg), FrameDecode::LinearHdr);
        async.WaitIdleForTest();
        CHECK(async.Ensure(PostLutEntries(cfg), FrameDecode::LinearHdr) && async.baked.latticeCoord == kLatticeLinearHdr);

        // a broken file keeps the last good chain, and its error reaches the state the same way
        const std::string path = (std::filesystem::temp_directory_path() / "f5lut_adjust_async_layer.cube").string();
        {
            std::ofstream f(path);
            f << "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
        }
        cfg.DlssNrPostLutFile[0].v = path;
        async.Ensure(PostLutEntries(cfg), FrameDecode::Srgb);
        async.WaitIdleForTest();
        CHECK(async.Ensure(PostLutEntries(cfg), FrameDecode::Srgb) && async.error.empty());
        const std::vector<float> good = async.baked.rgb;
        const std::string goodKey = async.key;
        cfg.DlssNrPostLutFile[0].v = path + ".missing.cube";
        async.Ensure(PostLutEntries(cfg), FrameDecode::Srgb);
        async.WaitIdleForTest();
        CHECK(async.Ensure(PostLutEntries(cfg), FrameDecode::Srgb));
        CHECK(async.baked.rgb == good && async.key == goodKey && !async.error.empty() && async.failedLayer == 0);
        std::filesystem::remove(path);
    }

    // destruction while a bake runs (or is queued): joined, nothing touched afterwards
    for (int i = 0; i < 20; ++i)
    {
        FakeConfig cfg;
        cfg.DlssNrPostLutSaturation.v = 0.7f;
        cfg.DlssNrPostLutExposure.v = 0.1f * (float) i;
        auto a = std::make_unique<DlssNr_LutChainAsync>();
        a->Ensure(PostLutEntries(cfg), i % 2 ? FrameDecode::LinearHdr : FrameDecode::Srgb);
        cfg.DlssNrPostLutGamma.v = 0.2f;
        a->Ensure(PostLutEntries(cfg), FrameDecode::Srgb);
        if (i % 3 == 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        a.reset();
    }
    // never used: no thread at all
    {
        FakeConfig cfg;
        DlssNr_LutChainAsync idle;
        CHECK(!idle.Ensure(PostLutEntries(cfg)) && idle.RequestedSeq() == 0);
    }

    // 7. Through the LUT pass (dlssnr_lut.hlsl's Linear HDR tail, modelled here as TailLinearHdr): the adjustments'
    //    lattice skips the near-white guard, so Exposure is 2^EV of the light, highlights included; the tone controls
    //    leave light above paper white alone; a file-only stack keeps the guard; a file with the adjustments after it
    //    gets the guard baked for the file, so with an adjustment near 0 it grades as the file alone did.
    {
        printf("  Exposure through the pass tail (Linear HDR, white 1): light in -> out (want)\n");
        bool exact = true;
        for (float ev : { -2.0f, -1.0f, 1.0f, 2.0f })
        {
            CustomLutParams p {};
            p.exposure = ev;
            const Lut3D lut = BuildCustomLut(p, FrameDecode::LinearHdr);
            CHECK(lut.outputsLight);
            printf("   %+.0f EV:", ev);
            for (float m : { 0.1f, 0.3f, 0.5f, 1.0f, 2.0f, 4.0f, 10.0f })
            {
                const float in[3] = { m, m, m };
                float out[3];
                TailLinearHdr(lut, in, out);
                const float want = m * std::exp2(ev);
                printf(" %g->%.3g(%.3g)", m, out[0], want);
                if (std::fabs(out[0] / want - 1.0f) > 0.02f)
                    exact = false;
            }
            printf("\n");
        }
        CHECK(exact);

        // the same adjustment as display values with the guard (what the pass did before OutputsLight): highlights
        // barely move
        {
            CustomLutParams p {};
            p.exposure = -2.0f;
            Lut3D guarded;
            guarded.size = 33;
            guarded.latticeCoord = kLatticeLinearHdr;
            guarded.rgb.resize(33 * 33 * 33 * 3);
            for (int b = 0; b < 33; ++b)
                for (int g = 0; g < 33; ++g)
                    for (int r = 0; r < 33; ++r)
                    {
                        const float in[3] = { DisplayFromLattice(r / 32.0f), DisplayFromLattice(g / 32.0f),
                                              DisplayFromLattice(b / 32.0f) };
                        CustomLutApply(p, FrameDecode::LinearHdr, in, &guarded.rgb[(((size_t) b * 33 + g) * 33 + r) * 3]);
                    }
            const float in[3] = { 10.0f, 10.0f, 10.0f };
            float out[3];
            TailLinearHdr(guarded, in, out);
            CHECK(out[0] > 5.0f); // the review's finding: 10 -> ~9.3 instead of 2.5
        }

        // tone controls on Linear HDR: light above white is left alone, below it they act
        for (int which = 0; which < 5; ++which)
            for (float v : { -1.0f, 1.0f })
            {
                CustomLutParams p {};
                (which == 0 ? p.contrast : which == 1 ? p.gamma : which == 2 ? p.whites : which == 3 ? p.blacks
                                                                                                     : p.brightness) = v;
                const Lut3D lut = BuildCustomLut(p, FrameDecode::LinearHdr);
                float worstAbove = 0.0f;
                for (float m : { 1.0f, 1.05f, 1.1f, 1.2f, 1.5f, 4.0f, 10.0f, 50.0f })
                {
                    const float in[3] = { m, m, m };
                    float out[3];
                    TailLinearHdr(lut, in, out);
                    worstAbove = std::max(worstAbove, std::fabs(out[0] / m - 1.0f));
                }
                if (worstAbove > 0.01f)
                    printf("   tone control %d at %+.0f moves light at or above white by %.3f\n", which, v, worstAbove);
                CHECK(worstAbove <= 0.01f);

                // across white: the exact curve meets the untouched light with slope 1 (no crease, no flat band), and
                // through the lattice the light keeps rising with a slope near 1
                float worstSlope = 0.0f, prevOut = -1.0f;
                bool rising = true;
                for (int i = 0; i <= 40; ++i)
                {
                    const float m = 0.8f + 0.4f * (float) i / 40.0f; // 0.8x .. 1.2x white
                    float a[3] = { m * 0.999f, m * 0.999f, m * 0.999f }, b[3] = { m * 1.001f, m * 1.001f, m * 1.001f };
                    CustomLutAdjustLight(p, FrameDecode::LinearHdr, a);
                    CustomLutAdjustLight(p, FrameDecode::LinearHdr, b);
                    const float slope = (b[0] - a[0]) / (0.002f * m);
                    if (m >= 0.97f && m <= 1.03f)
                        worstSlope = std::max(worstSlope, std::fabs(slope - 1.0f));
                    const float in[3] = { m, m, m };
                    float out[3];
                    TailLinearHdr(lut, in, out);
                    if (out[0] < prevOut)
                        rising = false;
                    prevOut = out[0];
                }
                if (worstSlope > 0.1f || !rising)
                    printf("   tone control %d at %+.0f across white: slope off by %.3f, rising %d\n", which, v,
                           worstSlope, rising);
                CHECK(worstSlope <= 0.1f && rising);
            }
        {
            CustomLutParams p {};
            p.contrast = 1.0f;
            const Lut3D lut = BuildCustomLut(p, FrameDecode::LinearHdr);
            const float in[3] = { 0.05f, 0.05f, 0.05f };
            float out[3];
            TailLinearHdr(lut, in, out);
            CHECK(out[0] < 0.045f); // a dark grey darker with more contrast
        }

        // a file-only stack keeps the guard; with the adjustments after it, the guard is baked for the file
        Lut3D file;
        file.size = 9;
        file.rgb.resize(9 * 9 * 9 * 3);
        for (int b = 0; b < 9; ++b)
            for (int g = 0; g < 9; ++g)
                for (int r = 0; r < 9; ++r)
                {
                    // a warm look that rolls toward white (what the guard was made for)
                    float* v = &file.rgb[(((size_t) b * 9 + g) * 9 + r) * 3];
                    v[0] = std::min(1.0f, r / 8.0f * 1.15f + 0.03f);
                    v[1] = std::min(1.0f, g / 8.0f * 1.05f);
                    v[2] = b / 8.0f * 0.9f;
                }
        Lut3D fileOnly;
        std::string err;
        float ps = 0.0f;
        CHECK(BakeChain({ { &file, 1.0f }, { &file, 0.5f } }, &fileOnly, &err, &ps) && !fileOnly.outputsLight);
        CHECK(BakeChain({ { &file, 1.0f } }, &fileOnly, &err, &ps) && !fileOnly.outputsLight &&
              fileOnly.rgb == file.rgb);

        CustomLutParams tiny {};
        tiny.exposure = 0.001f;
        const Lut3D adjust = BuildCustomLut(tiny, FrameDecode::LinearHdr);
        ChainLayer adjustLayer { &adjust, 1.0f, false, LutSpace::Display, FrameDecode::LinearHdr, LutSpace::Display,
                                 true };
        Lut3D mixed;
        CHECK(BakeChain({ { &file, 1.0f }, adjustLayer }, &mixed, &err, &ps) && mixed.outputsLight &&
              mixed.latticeCoord == kLatticeLinearHdr);
        float worst = 0.0f;
        for (float m : { 0.02f, 0.18f, 0.6f, 1.0f, 2.0f, 5.0f, 20.0f, 100.0f })
            for (const auto& tint : { std::array<float, 3> { 1.0f, 1.0f, 1.0f }, std::array<float, 3> { 1.0f, 0.5f, 0.2f },
                                      std::array<float, 3> { 0.2f, 0.4f, 1.0f } })
            {
                const float in[3] = { m * tint[0], m * tint[1], m * tint[2] };
                float a[3], b[3];
                TailLinearHdr(file, in, a);  // the file alone, guard on (release)
                TailLinearHdr(mixed, in, b); // file + adjustments, guard baked, pass guard off
                float e = 0.0f;
                for (int c = 0; c < 3; ++c)
                    e = std::max(e, std::fabs(a[c] - b[c]) / std::max({ a[0], a[1], a[2], 1e-3f }));
                if (e > 0.02f)
                    printf("   light %g tint (%.1f %.1f %.1f): file %.4f %.4f %.4f, file+adjust %.4f %.4f %.4f\n", m, tint[0],
                           tint[1], tint[2], a[0], a[1], a[2], b[0], b[1], b[2]);
                worst = std::max(worst, e);
            }
        // The guard hands near-white channels back at the PEAK channel's scale, a max() across channels that a lattice
        // cell smears: on this deliberately clipping look a grey highlight comes out up to ~6.5% brighter in one
        // channel. A file-only stack is untouched by this (no bake, the pass's own guard).
        printf("  file + adjustments (+0.001 EV) vs the file alone through the pass: worst %.4f\n", worst);
        CHECK(worst < 0.08f);
    }

    // 8. The lattice against the exact adjustments, near-black chroma, and coloured ramps.
    {
        // one adjustment's 33^3 lattice vs CustomLutApply, each control at both ends
        float worstAll = 0.0f;
        for (FrameDecode d : { FrameDecode::Srgb, FrameDecode::LinearHdr })
            for (const ControlCase& cc : kControls)
                for (float sign : { -1.0f, 1.0f })
                {
                    CustomLutParams p {};
                    cc.set(p, sign * cc.limit);
                    const Lut3D lut = BuildCustomLut(p, d);
                    float worst = 0.0f;
                    for (int i = 0; i < 400; ++i)
                    {
                        const float in[3] = { (float) ((i * 37) % 101) / 100.0f, (float) ((i * 53) % 97) / 96.0f,
                                              (float) ((i * 71) % 89) / 88.0f };
                        float exact[3], got[3];
                        CustomLutApply(p, d, in, exact);
                        if (lut.outputsLight)
                        {
                            float light[3], graded[3], exactLight[3];
                            Adjust::DisplayToLight(d, in, light);
                            CustomLutApplyLight(p, d, in, exactLight);
                            // light near the proxy's ceiling (~707x white, where every lattice clamps): not compared
                            if (std::max({ exactLight[0], exactLight[1], exactLight[2], light[0], light[1], light[2] }) >
                                100.0f)
                                continue;
                            SampleLatticeOfLight(lut, light, graded);
                            Adjust::LightToDisplay(d, graded, got);
                        }
                        else
                            SampleLut(lut, in, got);
                        for (int c = 0; c < 3; ++c)
                            worst = std::max(worst, std::fabs(exact[c] - got[c]));
                    }
                    // Saturation up eases colours into the edge of the primaries: steep there, so its lattice is looser
                    // (measured worst 0.030 SDR at 33^3, 0.081 Linear HDR at 65^3)
                    const bool sat = std::strcmp(cc.name, "saturation") == 0;
                    const float bound = sat ? (d == FrameDecode::LinearHdr ? 0.09f : 0.035f) : 0.04f;
                    CHECK(worst < bound);
                    worstAll = std::max(worstAll, worst);
                    if (worst > 0.03f)
                        printf("   lattice vs exact: %s %+.1f decode %d worst %.4f\n", cc.name, sign * cc.limit,
                               (int) d, worst);
                }
        printf("  33^3 lattice vs the exact adjustments, every control at both ends: worst %.4f (display)\n",
               worstAll);

        // Brightness and Gamma up on faint colour near black: the added light is grey, not the noise blown up
        for (FrameDecode d : { FrameDecode::Srgb, FrameDecode::LinearHdr })
            for (int which = 0; which < 2; ++which)
            {
                CustomLutParams p {};
                (which == 0 ? p.brightness : p.gamma) = 1.0f;
                for (float r : { 0.01f, 0.03125f })
                {
                    const float in[3] = { r, 0.0f, 0.0f };
                    float out[3];
                    CustomLutApply(p, d, in, out);
                    const float spread = std::max({ out[0], out[1], out[2] }) - std::min({ out[0], out[1], out[2] });
                    // Brightness: grey, the colour stays faint. Gamma works from luminance (a dark red is darker than a
                    // grey of the same display value, so it is lifted more, as that grey would be): it stays a dark red
                    const float bound = which == 0 ? 0.05f : 0.25f;
                    if (spread > bound)
                        printf("   %s +1 on (%.3f,0,0) decode %d: (%.3f %.3f %.3f)\n",
                               which == 0 ? "brightness" : "gamma", r, (int) d, out[0], out[1], out[2]);
                    CHECK(spread <= bound);
                }
            }

        // Luminance tone: a colour and a grey of the same luminance get the same ratio unless the cap (no channel past
        // white) holds the colour back; printed as a table.
        printf("  colour vs grey of the same luminance (ratio of light), SDR and Linear HDR:\n");
        const float colours[][3] = { { 0.0f, 0.0f, 0.5f }, { 0.5f, 0.0f, 0.0f }, { 0.0f, 0.25f, 0.0f },
                                     { 0.2f, 0.4f, 0.6f }, { 0.9f, 0.1f, 0.05f } };
        for (FrameDecode d : { FrameDecode::Srgb, FrameDecode::LinearHdr })
            for (int which = 0; which < 3; ++which)
                for (const auto& col : colours)
                {
                    CustomLutParams p {};
                    (which == 0 ? p.contrast : which == 1 ? p.contrast : p.gamma) = which == 1 ? -1.0f : 1.0f;
                    const float y = Luma(col);
                    float c[3] = { col[0], col[1], col[2] }, g[3] = { y, y, y };
                    CustomLutAdjustLight(p, d, c);
                    CustomLutAdjustLight(p, d, g);
                    const float rc = c[2] > 0.0f && col[2] > 0.0f ? c[2] / col[2] : c[0] > 0.0f && col[0] > 0.0f ? c[0] / col[0] : c[1] / col[1];
                    const float rg = g[0] / y;
                    const float peak = std::max({ col[0], col[1], col[2] });
                    const bool capped = rg * peak > 1.0f;
                    printf("   %s %s (%.2f %.2f %.2f) y %.4f: colour x%.3f grey x%.3f%s\n",
                           d == FrameDecode::Srgb ? "SDR" : "HDR", which == 0 ? "contrast +1" : which == 1 ? "contrast -1" : "gamma +1",
                           col[0], col[1], col[2], y, rc, rg, capped ? " (capped: colour held at white)" : "");
                    if (capped)
                        CHECK(std::fabs(rc * peak - 1.0f) < 1e-3f); // held exactly at white
                    else
                        CHECK(std::fabs(rc / rg - 1.0f) < 1e-4f);
                    // one ratio on all channels: the hue holds
                    for (int k = 0; k < 3; ++k)
                        CHECK(std::fabs(c[k] - col[k] * rc) <= 1e-5f + 1e-4f * c[k]);
                }

        // No channel past white from the tone controls (SDR / PQ: out of 0..1; Linear HDR: a channel never brightened past
        // max(its pixel's peak, white))
        for (FrameDecode d : kDecodes)
            for (int which = 0; which < 5; ++which)
                for (float v : { -1.0f, 1.0f })
                {
                    CustomLutParams p {};
                    (which == 0 ? p.contrast : which == 1 ? p.gamma : which == 2 ? p.whites : which == 3 ? p.blacks
                                                                                                         : p.brightness) = v;
                    float worst = 0.0f;
                    for (int i = 0; i < 400; ++i)
                    {
                        float l[3] = { (float) ((i * 37) % 101) / 100.0f, (float) ((i * 53) % 97) / 96.0f,
                                       (float) ((i * 71) % 89) / 88.0f };
                        if (d == FrameDecode::LinearHdr)
                            for (float& c : l)
                                c *= 3.0f;
                        const float bound = d == FrameDecode::LinearHdr ? std::max({ l[0], l[1], l[2], 1.0f }) : 1.0f;
                        CustomLutAdjustLight(p, d, l);
                        worst = std::max(worst, std::max({ l[0], l[1], l[2] }) / bound - 1.0f);
                    }
                    if (worst > 1e-5f)
                        printf("   tone control %d at %+.0f decode %d: a channel goes %.4f past its bound\n", which, v,
                               (int) d, worst);
                    CHECK(worst <= 1e-5f);
                }

        // coloured ramps: every channel's light keeps rising with the input's for every control at both ends
        const float tints[][3] = { { 0.9f, 0.5f, 0.2f }, { 0.1f, 0.3f, 1.0f }, { 1.0f, 0.05f, 0.05f }, { 0.4f, 1.0f, 0.3f } };
        for (FrameDecode d : kDecodes)
            for (const ControlCase& cc : kControls)
                for (float sign : { -1.0f, 1.0f })
                    for (const auto& tint : tints)
                    {
                        CustomLutParams p {};
                        cc.set(p, sign * cc.limit);
                        float prev[3] = { -1.0f, -1.0f, -1.0f }, prevY = -1.0f, worstStep = 0.0f, range = 1e-6f;
                        bool rising = true, yRising = true;
                        for (int i = 0; i <= 128; ++i)
                        {
                            const float k = (float) i / 128.0f;
                            float lightIn[3] = { tint[0] * k, tint[1] * k, tint[2] * k }, in[3], out[3], lightOut[3];
                            if (d == FrameDecode::LinearHdr)
                                for (float& c : lightIn)
                                    c *= 8.0f; // up to 8x white
                            Adjust::LightToDisplay(d, lightIn, in);
                            CustomLutApply(p, d, in, out);
                            Adjust::DisplayToLight(d, out, lightOut);
                            // luminance rises too (no dip where the cap holds the brightest channel at white), and no
                            // channel jumps between neighbouring ramp steps (no cliff at the cap)
                            const float peakOut = std::max({ lightOut[0], lightOut[1], lightOut[2], 1e-2f });
                            const float yOut = Luma(lightOut);
                            if (yOut < prevY - 1e-4f * peakOut)
                                yRising = false;
                            if (prevY >= 0.0f)
                                for (int c = 0; c < 3; ++c)
                                    worstStep = std::max(worstStep, std::fabs(lightOut[c] - prev[c]));
                            range = std::max(range, peakOut);
                            prevY = yOut;
                            for (int c = 0; c < 3; ++c)
                            {
                                // (to float noise of the brightest channel: a channel saturation took to the edge sits at ~0)
                                if (lightOut[c] < prev[c] - 1e-4f * std::max({ lightOut[0], lightOut[1], lightOut[2], 1e-2f }))
                                    rising = false;
                                prev[c] = lightOut[c];
                            }
                        }
                        // a ramp step is 1/128 of the input; one step taking a fifth of the ramp's whole range is a cliff
                        // (the steepest real curve, gamma +1 near black, takes about a tenth)
                        const float worstJump = worstStep / range;
                        if (!rising || !yRising || worstJump > 0.2f)
                            printf("   coloured ramp: %s %+.1f decode %d tint (%.2f %.2f %.2f): channels rise %d, "
                                   "luminance rises %d, largest step %.3f\n",
                                   cc.name, sign * cc.limit, (int) d, tint[0], tint[1], tint[2], rising, yRising,
                                   worstJump);
                        CHECK(rising && yRising && worstJump <= 0.2f);
                    }
    }

    // 9. The worker, step by step (paused, so nothing depends on timing): coalescing, a clear dropping what was in
    //    flight, the same stack again after a clear, a single layer's strength keeping its lattice, results shared with
    //    a new owner, an owner back from standing aside, NaN not read as a change, the idle exit.
    {
        DlssNr_LutChainAsync::ClearSharedForTest();
        FakeConfig cfg;
        const auto entriesAt = [&](float sat)
        {
            cfg.DlssNrPostLutSaturation.v = sat;
            return PostLutEntries(cfg);
        };

        DlssNr_LutChainAsync a;
        a.PauseWorkerForTest(true);
        for (int i = 1; i <= 50; ++i)
            a.Ensure(entriesAt(0.01f * (float) i), FrameDecode::Srgb);
        CHECK(!a.Loaded() && a.preparing && a.shownSeq == 0);
        const uint64_t newest = a.RequestedSeq();
        a.PauseWorkerForTest(false);
        a.WaitIdleForTest();
        a.Ensure(entriesAt(0.5f), FrameDecode::Srgb);
        // 49 positions coalesced away: the first shown is the newest
        CHECK(a.shownSeq == newest && a.Loaded() && !a.preparing);
        CHECK(a.baked.rgb == BuildCustomLut(PostLutAdjustments(cfg), FrameDecode::Srgb).rgb);

        // a clear with a request in flight: the in-flight result is never shown; the same stack again comes back
        DlssNr_LutChainAsync::ClearSharedForTest();
        a.PauseWorkerForTest(true);
        a.Ensure(entriesAt(0.3f), FrameDecode::Srgb); // B, queued
        a.Ensure(entriesAt(0.0f), FrameDecode::Srgb); // clear
        CHECK(!a.Loaded() && !a.wanted);
        a.Ensure(entriesAt(0.5f), FrameDecode::Srgb); // A again, nothing shared: nothing shown until baked
        CHECK(!a.Loaded() && a.preparing);
        a.PauseWorkerForTest(false);
        a.WaitIdleForTest();
        a.Ensure(entriesAt(0.5f), FrameDecode::Srgb);
        CHECK(a.Loaded() && a.baked.rgb == BuildCustomLut(PostLutAdjustments(cfg), FrameDecode::Srgb).rgb);

        // a new owner gets the shared result on its first frame; its own bake follows and agrees
        DlssNr_LutChainAsync b;
        CHECK(b.Ensure(entriesAt(0.5f), FrameDecode::Srgb));
        CHECK(b.key == a.key && b.baked.rgb == a.baked.rgb && !b.preparing);
        b.WaitIdleForTest();
        CHECK(b.Ensure(entriesAt(0.5f), FrameDecode::Srgb) && b.key == a.key);

        // back after standing aside with a stack nobody has baked: nothing until its bake, not the old stack
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        b.PauseWorkerForTest(true);
        CHECK(!b.Ensure(entriesAt(0.8f), FrameDecode::Srgb) && b.preparing);
        b.PauseWorkerForTest(false);
        b.WaitIdleForTest();
        CHECK(b.Ensure(entriesAt(0.8f), FrameDecode::Srgb));

        // NaN in a control is not a new request every frame
        {
            auto e = entriesAt(0.5f);
            a.Ensure(e, FrameDecode::Srgb);
            const uint64_t seq = a.RequestedSeq();
            e.back().adjust.gamma = std::nanf("");
            a.Ensure(e, FrameDecode::Srgb);
            a.Ensure(e, FrameDecode::Srgb);
            CHECK(a.RequestedSeq() == seq);
        }

        // a single file layer's strength: the worker hands back the same bake twice before it is taken in; the lattice
        // stays, the strength follows
        {
            const std::string path = (std::filesystem::temp_directory_path() / "f5lut_adjust_strength.cube").string();
            {
                std::ofstream f(path);
                f << "LUT_3D_SIZE 2\n0 0 0\n0.9 0 0\n0 1 0\n0.9 1 0\n0 0 1\n0.9 0 1\n0 1 1\n0.9 1 1\n";
            }
            FakeConfig fc;
            fc.DlssNrPostLutFile[0].v = path;
            DlssNr_LutChainAsync s;
            fc.DlssNrPostLutStrength[0].v = 1.0f;
            s.SubmitNoTakeForTest(PostLutEntries(fc), FrameDecode::Srgb);
            s.WaitIdleNoTakeForTest();
            fc.DlssNrPostLutStrength[0].v = 0.4f;
            s.SubmitNoTakeForTest(PostLutEntries(fc), FrameDecode::Srgb);
            s.WaitIdleNoTakeForTest();
            CHECK(s.Ensure(PostLutEntries(fc), FrameDecode::Srgb));
            CHECK(s.baked.size == 2 && s.strength == 0.4f && std::fabs(s.baked.rgb[3] - 0.9f) < 1e-6f);
            std::filesystem::remove(path);
        }

        // the idle exit: the worker ends after ~2 s with nothing to do, and starts again on the next change
        a.WaitIdleForTest();
        std::this_thread::sleep_for(std::chrono::milliseconds(2600));
        CHECK(!a.WorkerAliveForTest());
        a.Ensure(entriesAt(0.6f), FrameDecode::Srgb);
        a.WaitIdleForTest();
        CHECK(a.Ensure(entriesAt(0.6f), FrameDecode::Srgb) &&
              a.baked.rgb == BuildCustomLut(PostLutAdjustments(cfg), FrameDecode::Srgb).rgb);
    }

    printf(fails == 0 ? "f5lut_adjust_smoke: PASS\n" : "f5lut_adjust_smoke: %d FAIL\n", fails);
    return fails == 0 ? 0 : 1;
}
