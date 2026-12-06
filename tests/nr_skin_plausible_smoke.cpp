// Host test for the plausibility rule of the model's skin map (shaders/dlssnr/DlssNr_SkinPlausible.h): all-zero,
// all-high and normal score sets, a run that must be long enough, recovery on the first good sample, non-finite
// scores. No GPU.
//
// Build: cl /nologo /std:c++20 /EHsc /W4 /I. /IOptiScaler tests\nr_skin_plausible_smoke.cpp
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "../OptiScaler/shaders/dlssnr/DlssNr_SkinPlausible.h"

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

static std::vector<float> Scores(unsigned n, float lo, float hi, float shareHigh)
{
    std::vector<float> v(n, lo);
    for (unsigned i = 0; i < (unsigned) ((float) n * shareHigh); i++)
        v[i] = hi;
    return v;
}

static float Frac(const std::vector<float>& s, bool* finite = nullptr)
{
    bool f = true;
    const float x = FractionAbove(s.data(), (unsigned) s.size(), f);
    if (finite)
        *finite = f;
    return x;
}

int main()
{
    bool fin = true;
    // the fraction
    expect(Frac(Scores(1000, 0.0f, 1.0f, 0.0f)) == 0.0f, "all zero: fraction 0");
    expect(Frac(Scores(1000, 0.0f, 1.0f, 1.0f)) == 1.0f, "all high: fraction 1");
    expect(std::fabs(Frac(Scores(1000, 0.0f, 1.0f, 0.2f)) - 0.2f) < 1e-6f, "a fifth high: 0.2");
    expect(Frac(Scores(100, 0.35f, 0.35f, 0.0f)) == 0.0f, "exactly the midpoint is not above it");
    expect(FractionAbove(nullptr, 10, fin) == 0.0f && FractionAbove(nullptr, 0, fin) == 0.0f, "no data: fraction 0");
    {
        std::vector<float> s = Scores(100, 0.0f, 1.0f, 0.1f);
        s[50] = std::numeric_limits<float>::quiet_NaN();
        Frac(s, &fin);
        expect(!fin, "a NaN score is reported");
        s[50] = std::numeric_limits<float>::infinity();
        Frac(s, &fin);
        expect(!fin, "an infinite score is reported");
    }

    // single samples
    expect(SampleIsBad(0.0f, true), "no skin at all is a bad sample");
    expect(SampleIsBad(0.61f, true) && SampleIsBad(1.0f, true), "most of the picture as skin is a bad sample");
    expect(!SampleIsBad(0.60f, true) && !SampleIsBad(0.02f, true) && !SampleIsBad(0.3f, true), "a normal share is good");
    expect(SampleIsBad(0.2f, false), "a non-finite sample is bad whatever the share");

    // the run: bad only after kBadRun in a row
    {
        Plausibility p;
        bool turned = false;
        for (uint32_t i = 0; i < kBadRun - 1; i++)
            turned |= Feed(p, 0.0f, true);
        expect(!turned && !p.bad, "one short of the run: not bad yet");
        expect(Feed(p, 0.0f, true) && p.bad, "the run is complete: bad, reported once");
        expect(!Feed(p, 0.0f, true) && p.bad, "stays bad without reporting again");
        expect(!Feed(p, 0.25f, true) && !p.bad && p.run == 0, "the first good sample clears it");
    }
    // a good sample in the middle restarts the count
    {
        Plausibility p;
        for (uint32_t i = 0; i < kBadRun - 1; i++)
            Feed(p, 1.0f, true);
        Feed(p, 0.3f, true);
        for (uint32_t i = 0; i < kBadRun - 1; i++)
            Feed(p, 1.0f, true);
        expect(!p.bad, "a good sample in the run restarts it");
    }
    // a normal picture never turns it on
    {
        Plausibility p;
        bool turned = false;
        for (int i = 0; i < 5000; i++)
            turned |= Feed(p, 0.05f + 0.1f * (float) (i % 7) / 7.0f, true);
        expect(!turned && !p.bad, "5000 normal samples: never bad");
    }
    // a scene without skin for a long time turns it on, and is harmless: the first frame with a person clears it
    {
        Plausibility p;
        for (uint32_t i = 0; i < kBadRun + 5; i++)
            Feed(p, 0.0f, true);
        expect(p.bad, "a long scene without skin turns it on");
        Feed(p, 0.04f, true);
        expect(!p.bad, "a person in view clears it at once");
    }
    // Reset
    {
        Plausibility p;
        for (uint32_t i = 0; i < kBadRun; i++)
            Feed(p, 1.0f, true);
        Reset(p);
        expect(!p.bad && p.run == 0, "reset clears it");
    }
    // constants: sane
    expect(kPlausibleMid == kRampCentre && kBadRun >= 10 && kSampleEvery >= 1 && kSamplesBehind >= 3, "constants");
    // the decision knows the reason
    {
        Facts f;
        f.tapRunning = true;
        f.tapEnabled = true;
        f.freshMap = true;
        f.gridFits = true;
        f.implausible = true;
        Decision d = Decide(f);
        expect(!d.model && !d.produce && d.why == Why::Implausible, "implausible: the colour test, with its reason");
        expect(std::string(WhyText(Why::Implausible)).find("looks wrong") != std::string::npos, "the reason text says it looks wrong");
        f.implausible = false;
        d = Decide(f);
        expect(d.model && d.produce, "plausible again: the model's mask");
    }

    if (fails)
    {
        std::printf("%d check(s) failed\n", fails);
        return 1;
    }
    std::printf("nr_skin_plausible_smoke: all checks passed\n");
    return 0;
}
