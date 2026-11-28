// Host check of the post-NR stack's picture adjustments (DlssNr_LutCustom.h, PR #370) and how they join the stack
// (DlssNr_LutChain.h). No GPU and no game.
// cl /std:c++20 /EHsc /W4 tests/f5lut_adjust_smoke.cpp
#include "../OptiScaler/dlssnr/DlssNr_LutChain.h"

#include <cstdio>
#include <cstring>
#include <fstream>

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
            bool ok = lut.size == kAdjustLutSize;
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
        CHECK(HueDiff(Hue(d, o), Hue(d, blue)) < 0.03f);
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
        CHECK(chain.wanted && chain.Loaded() && chain.baked.size == kAdjustLutSize &&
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
                CustomLutApply(PostLutAdjustments(cfg), d, viaFile, expect);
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

    printf(fails == 0 ? "f5lut_adjust_smoke: PASS\n" : "f5lut_adjust_smoke: %d FAIL\n", fails);
    return fails == 0 ? 0 : 1;
}
