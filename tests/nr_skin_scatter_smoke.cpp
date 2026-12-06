// Host test for the skin softening's rules (shaders/dlssnr/DlssNr_SkinScatter.h): the clamps every reader applies, the
// radius scaling, the decision and its reasons, the CPU per-pixel maths the shader test compares with, and that the five
// ini keys exist everywhere a setting needs to (Config.h default, Config.cpp reader / writer / profile, the profile name
// list, OptiScaler.ini). No GPU; the kernel is checked in tests/nr_skin_scatter_gpu.cpp.
//
// Build: cl /nologo /std:c++20 /EHsc /W4 /O2 /I. /IOptiScaler tests\nr_skin_scatter_smoke.cpp
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#include "../OptiScaler/shaders/dlssnr/DlssNr_SkinScatter.h"

using namespace DlssNrSkinScatter;

static int fails = 0;
static void expect(bool ok, const std::string& what)
{
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    fails += ok ? 0 : 1;
}

static std::string Slurp(const char* path)
{
    std::ifstream f(path, std::ios::binary);
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

static bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

int main()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    // Clamps: out of range goes to the range, not-a-number to the default
    expect(ClampStrength(-1.0f) == 0.0f && ClampStrength(2.0f) == 1.0f && ClampStrength(0.3f) == 0.3f, "strength 0..1");
    expect(ClampStrength(nan) == kDefaultStrength && ClampStrength(inf) == kDefaultStrength, "strength: NaN / inf = default");
    expect(ClampRadius(0.0f) == kMinRadius && ClampRadius(100.0f) == kMaxRadius && ClampRadius(11.0f) == 11.0f, "radius 2..24");
    expect(ClampRadius(nan) == kDefaultRadius, "radius: NaN = default");
    expect(ClampDetail(-3.0f) == 0.0f && ClampDetail(9.0f) == 1.0f && ClampDetail(nan) == kDefaultDetail, "detail kept 0..1");
    expect(ClampRed(-1.0f) == 0.0f && ClampRed(9.0f) == kMaxRed && ClampRed(nan) == kDefaultRed, "red spread 0..1.5");

    // Radius scales with the output height; 1152 lines is the setting's own unit
    expect(std::fabs(RadiusPixels(11.0f, 1152) - 11.0f) < 1e-5f, "radius at 1152 lines = the setting");
    expect(std::fabs(RadiusPixels(11.0f, 2304) - 22.0f) < 1e-4f, "radius doubles with the height");
    expect(RadiusPixels(11.0f, 0) > 0.0f, "radius with a zero height stays positive");
    expect(RadiusPixels(1000.0f, 1152) == kMaxRadius, "an absurd radius setting is clamped before it scales");

    // Sigma: red widest, blue narrowest; red spread 0 gives all channels the blue width; scales with the radius
    expect(Sigma(0, 1.0f, 14.0f) == kSigmaRed && Sigma(1, 1.0f, 14.0f) == kSigmaGreen && Sigma(2, 1.0f, 14.0f) == kSigmaBlue,
           "sigmas at radius 14 and red spread 1 are the study's 7 / 3.5 / 2");
    expect(Sigma(0, 0.0f, 14.0f) == kSigmaBlue && Sigma(1, 0.0f, 14.0f) == kSigmaBlue, "red spread 0: all channels alike");
    expect(Sigma(0, 1.5f, 14.0f) > Sigma(0, 1.0f, 14.0f), "more red spread, wider red");
    expect(std::fabs(Sigma(0, 1.0f, 7.0f) - 0.5f * kSigmaRed) < 1e-5f, "sigma scales with the radius");

    // The decision and its reasons
    Facts f;
    f.wanted = false;
    expect(Decide(f) == Why::Off, "setting off: off, whatever else");
    f.wanted = true;
    f.d3d12 = false;
    f.modelMask = true;
    expect(Decide(f) == Why::UnsupportedApi, "not Direct3D 12: its own reason, even with a mask");
    f.d3d12 = true;
    f.modelMask = false;
    expect(Decide(f) == Why::NoModelMask, "colour test or no mask: stays off, says why");
    f.modelMask = true;
    f.pass = false;
    expect(Decide(f) == Why::PassFailed, "no pipeline or scratch: pass failed");
    f.pass = true;
    expect(Decide(f) == Why::On, "everything there: on");
    f.preparing = true;
    expect(Decide(f) == Why::Preparing, "shader still being built: preparing");
    f.modelMask = false;
    expect(Decide(f) == Why::Preparing, "preparing wins over no mask: the mask is not asked for yet");
    f.modelMask = true;
    expect(std::string(WhyText(Why::Preparing)) == "preparing the shader",
           "the menu line reads 'Skin softening: preparing the shader'");
    f.d3d12 = false;
    expect(Decide(f) == Why::UnsupportedApi, "another API wins over preparing");
    f.d3d12 = true;
    f.preparing = false;
    f.pipelineFailed = true;
    expect(Decide(f) == Why::PassFailed, "shader build failed: pass failed");
    f.modelMask = false;
    expect(Decide(f) == Why::PassFailed, "shader build failed, no mask asked for: pass failed");
    f.pipelineFailed = false;
    f.modelMask = true;
    for (Why why : { Why::Off, Why::On, Why::UnsupportedApi, Why::NoModelMask, Why::NotRun, Why::PassFailed, Why::Preparing })
        expect(WhyText(why) != nullptr && WhyText(why)[0] != '\0', std::string("a text for reason ") + std::to_string((int) why));

    // The per-pixel maths
    const Rgb skin { 0.62f, 0.45f, 0.38f };
    Rgb taps[kTaps];
    float tapMask[kTaps], tapRadius[kTaps];
    for (int i = 0; i < kTaps; ++i)
    {
        taps[i] = skin;
        tapMask[i] = 1.0f;
        tapRadius[i] = 11.0f * std::sqrt((i + 0.5f) / kTaps);
    }
    Rgb out = Combine(skin, skin, taps, tapMask, tapRadius, 1.0f, 1.0f, 0.5f, 1.0f, 11.0f);
    expect(std::fabs(out.r - skin.r) < 1e-5f && std::fabs(out.g - skin.g) < 1e-5f && std::fabs(out.b - skin.b) < 1e-5f,
           "a flat patch stays as it is");
    out = Combine({ 0.9f, 0.7f, 0.6f }, skin, taps, tapMask, tapRadius, 0.0f, 1.0f, 0.5f, 1.0f, 11.0f);
    expect(out.r == 0.9f && out.g == 0.7f && out.b == 0.6f, "mask 0: the pixel is returned unchanged");
    out = Combine({ 0.9f, 0.7f, 0.6f }, skin, taps, tapMask, tapRadius, 1.0f, 0.0f, 0.5f, 1.0f, 11.0f);
    expect(out.r == 0.9f && out.g == 0.7f && out.b == 0.6f, "strength 0: the pixel is returned unchanged");
    // A bright speckle on skin is pulled towards its surroundings, less with more detail kept
    const Rgb speckle { 0.70f, 0.52f, 0.44f };
    const Rgb soft0 = Combine(speckle, skin, taps, tapMask, tapRadius, 1.0f, 1.0f, 0.0f, 1.0f, 11.0f);
    const Rgb soft1 = Combine(speckle, skin, taps, tapMask, tapRadius, 1.0f, 1.0f, 1.0f, 1.0f, 11.0f);
    expect(std::fabs(soft0.r - skin.r) < std::fabs(speckle.r - skin.r) * 0.1f, "detail kept 0: the speckle is gone");
    expect(std::fabs(soft1.r - speckle.r) < 1e-5f, "detail kept 1: the pixel keeps its own fine detail");
    // A tap across a hard edge (very different lightness) does not pull
    Rgb darkTaps[kTaps];
    for (int i = 0; i < kTaps; ++i)
        darkTaps[i] = { 0.05f, 0.04f, 0.04f };
    out = Combine(skin, skin, darkTaps, tapMask, tapRadius, 1.0f, 1.0f, 0.0f, 1.0f, 11.0f);
    expect(std::fabs(out.r - skin.r) < 0.01f, "taps over a hard edge are stopped");
    // Taps outside the mask do not contribute
    float noMask[kTaps] = {};
    out = Combine(skin, skin, darkTaps, noMask, tapRadius, 1.0f, 1.0f, 0.0f, 1.0f, 11.0f);
    expect(out.r == skin.r, "taps with no mask do not contribute");
    // Red spreads further than blue: the same far tap moves red more than blue
    Rgb nearSkin = { 0.66f, 0.49f, 0.42f };
    for (int i = 0; i < kTaps; ++i)
        taps[i] = nearSkin;
    out = Combine(skin, skin, taps, tapMask, tapRadius, 1.0f, 1.0f, 0.0f, 1.0f, 11.0f);
    expect((out.r - skin.r) / (nearSkin.r - skin.r) > (out.b - skin.b) / (nearSkin.b - skin.b),
           "red follows its neighbours further than blue");

    // The constants block is one 256 byte block (static_assert), the unused tail is zero-able
    expect(sizeof(Constants) == 256, "constants are 256 bytes");

    // The five keys are everywhere a setting must be
    const std::string configH = Slurp("OptiScaler/Config.h"), configCpp = Slurp("OptiScaler/Config.cpp"),
                      profiles = Slurp("OptiScaler/dlssnr/DlssNr_Profiles.h"), ini = Slurp("OptiScaler.ini");
    expect(!configH.empty() && !configCpp.empty() && !profiles.empty() && !ini.empty(), "the source files are readable");
    const char* names[] = { "SkinScatter", "SkinScatterStrength", "SkinScatterRadius", "SkinScatterDetail", "SkinScatterRed" };
    for (const char* name : names)
    {
        const std::string n = name;
        expect(Has(configH, "DlssNr" + n + " {"), n + ": Config.h default");
        expect(Has(configCpp, "readBool(\"DlssNr\", \"" + n + "\")") || Has(configCpp, "readFloat(\"DlssNr\", \"" + n + "\")"),
               n + ": Config.cpp reader");
        expect(Has(configCpp, "out.SetValue(\"DlssNr\", \"" + n + "\""), n + ": Config.cpp writer");
        expect(Has(configCpp, "NR_PROFILE_FIELD(\"" + n + "\""), n + ": Config.cpp profile field");
        expect(Has(profiles, "\"" + n + "\","), n + ": profile name list");
        expect(Has(ini, "\n" + n + "="), n + ": OptiScaler.ini");
    }
    expect(Has(configH, "DlssNrSkinScatter { false }"), "Config.h: off by default");
    expect(Has(configH, "DlssNrSkinScatterStrength { 0.5f }") && Has(configH, "DlssNrSkinScatterRadius { 11.0f }") &&
               Has(configH, "DlssNrSkinScatterDetail { 0.6f }") && Has(configH, "DlssNrSkinScatterRed { 1.0f }"),
           "Config.h: the defaults are the header's");
    expect(Has(ini, "SkinScatter=false") && Has(ini, "SkinScatterStrength=0.5") && Has(ini, "SkinScatterRadius=11.0"),
           "OptiScaler.ini: the same defaults");

    std::printf(fails ? "FAILED: %d\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
