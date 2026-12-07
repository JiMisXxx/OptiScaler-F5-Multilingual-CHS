// Host test for the plausibility rule of the model's skin map (shaders/dlssnr/DlssNr_SkinPlausible.h): smooth maps
// (faces, nearly empty ones, saturated ones) are never called bad; noise, non-finite scores and scrambled token order
// are; the judging uses the picture's own tokens only; no verdict on a flat map; a bad run needs to be long, a good run
// to clear it; a verified read never falls back; the verdict starts over when the model changes. No GPU.
//
// Build: cl /nologo /std:c++20 /EHsc /W4 /I. /IOptiScaler tests\nr_skin_plausible_smoke.cpp
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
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

constexpr uint32_t kCols = 168, kRows = 96, kPicCols = 159, kPicRows = 90; // a 2534 x 1426 picture's tokens

// A smooth map like a real one: a few soft blobs of skin on a low floor
static std::vector<float> SmoothMap(unsigned seed, float amplitude, float floorValue, int blobs)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ux(0.f, (float) kPicCols), uy(0.f, (float) kPicRows), ur(3.f, 9.f);
    std::vector<float> m((size_t) kCols * kRows, floorValue);
    for (int b = 0; b < blobs; b++)
    {
        const float cx = ux(rng), cy = uy(rng), r = ur(rng);
        for (uint32_t y = 0; y < kRows; y++)
            for (uint32_t x = 0; x < kCols; x++)
            {
                const float d2 = ((float) x - cx) * ((float) x - cx) + ((float) y - cy) * ((float) y - cy);
                m[(size_t) y * kCols + x] += amplitude * std::exp(-d2 / (2.f * r * r));
            }
    }
    return m;
}
static std::vector<float> Noise(unsigned seed, float mean, float sd)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(mean, sd);
    std::vector<float> m((size_t) kCols * kRows);
    for (auto& v : m)
        v = n(rng);
    return m;
}
static Verdict J(const std::vector<float>& m) { return Judge(m.data(), kCols, kRows, kPicCols, kPicRows); }

int main()
{
    // ---- correct maps are never bad ----
    {
        int bad = 0, good = 0, none = 0;
        for (unsigned seed = 1; seed <= 40; seed++)
        {
            const Verdict v = J(SmoothMap(seed, 0.5f + 0.01f * (float) seed, 0.08f, 2 + (int) (seed % 12)));
            (v.sign < 0 ? bad : v.sign > 0 ? good : none)++;
        }
        expect(bad == 0 && good >= 30, "40 smooth maps with faces: none bad, most good (" + std::to_string(good) + " good, " +
                                           std::to_string(none) + " no verdict)");
    }
    {   // nearly empty: a faint smooth map with no token above the ramp, or a tiny blob; a flat zero or a constant map
        int bad = 0;
        for (unsigned seed = 1; seed <= 40; seed++)
        {
            bad += J(SmoothMap(seed, 0.04f, 0.05f, 6)).sign < 0;
            bad += J(SmoothMap(seed, 0.5f, 0.0f, 1)).sign < 0;
            bad += J(SmoothMap(seed, 0.3f, 0.0f, 0)).sign < 0;
        }
        expect(bad == 0, "nearly empty smooth maps are never bad");
        expect(J(std::vector<float>((size_t) kCols * kRows, 0.0f)).sign == 0, "an all-zero map: no verdict (not bad)");
        expect(J(std::vector<float>((size_t) kCols * kRows, 0.9f)).sign == 0, "an all-high constant map: no verdict");
        expect(J(SmoothMap(3, 0.0f, 0.2f, 1)).sign == 0, "a flat map at any level: no verdict");
    }
    {   // a face close-up: most tokens high, smooth, is a real map (the share of skin does not matter)
        std::vector<float> m = SmoothMap(5, 0.4f, 0.6f, 3);
        const Verdict v = J(m);
        expect(v.sign >= 0, "a close-up with most tokens above the ramp is not bad");
        float high = 0;
        for (float x : m)
            high += x > 0.35f;
        expect(high / (float) m.size() > 0.9f, "(the close-up really is mostly above the ramp)");
    }
    // ---- wrong maps ----
    {
        int caught = 0, total = 0;
        for (unsigned seed = 1; seed <= 20; seed++)
        {
            for (float sd : { 0.1f, 0.3f, 0.7f })
            {
                caught += J(Noise(seed, 0.2f, sd)).sign < 0;
                total++;
            }
        }
        expect(caught == total, "gaussian noise is bad (" + std::to_string(caught) + " of " + std::to_string(total) + ")");
    }
    {   // scrambled token order (a planar or token-major layout read as the tile one): a smooth map under a fixed shuffle
        int caught = 0;
        for (unsigned seed = 1; seed <= 20; seed++)
        {
            std::vector<float> m = SmoothMap(seed, 0.6f, 0.05f, 8), s(m.size());
            std::vector<size_t> perm(m.size());
            for (size_t i = 0; i < perm.size(); i++)
                perm[i] = i;
            std::mt19937 rng(seed * 7919u);
            std::shuffle(perm.begin(), perm.end(), rng);
            for (size_t i = 0; i < m.size(); i++)
                s[i] = m[perm[i]];
            caught += J(s).sign < 0;
        }
        expect(caught == 20, "smooth maps with the tokens shuffled are bad (" + std::to_string(caught) + " of 20)");
    }
    {   // non-finite scores are bad whatever the signal
        std::vector<float> m = SmoothMap(2, 0.5f, 0.1f, 5);
        m[10 * kCols + 10] = std::numeric_limits<float>::quiet_NaN();
        expect(J(m).sign < 0 && !J(m).finite, "a NaN in the picture is bad");
        m[10 * kCols + 10] = std::numeric_limits<float>::infinity();
        expect(J(m).sign < 0, "an infinite score in the picture is bad");
        std::vector<float> z((size_t) kCols * kRows, 0.0f);
        z[5] = std::numeric_limits<float>::quiet_NaN();
        expect(J(z).sign < 0, "a NaN in an otherwise empty map is bad");
    }
    // ---- only the picture's own tokens count ----
    {
        std::vector<float> m = SmoothMap(4, 0.6f, 0.05f, 8);
        // noise in the padding (columns beyond the picture, rows beyond the picture) must not matter
        std::mt19937 rng(9);
        std::normal_distribution<float> n(0.3f, 0.5f);
        for (uint32_t y = 0; y < kRows; y++)
            for (uint32_t x = 0; x < kCols; x++)
                if (x >= kPicCols || y >= kPicRows)
                    m[(size_t) y * kCols + x] = n(rng);
        expect(J(m).sign > 0, "noise only in the padding: the picture is still judged good");
        // the reverse: a noisy picture with a smooth padding is bad
        std::vector<float> w = Noise(6, 0.2f, 0.4f);
        for (uint32_t y = 0; y < kRows; y++)
            for (uint32_t x = 0; x < kCols; x++)
                if (x >= kPicCols || y >= kPicRows)
                    w[(size_t) y * kCols + x] = 0.1f;
        expect(J(w).sign < 0, "a noisy picture with smooth padding is bad");
        // a NaN in the padding is not the picture's
        std::vector<float> v = SmoothMap(4, 0.6f, 0.05f, 8);
        v[(size_t) 50 * kCols + 165] = std::numeric_limits<float>::quiet_NaN();
        expect(J(v).finite && J(v).sign > 0, "a NaN in the padding is ignored");
        // a picture size larger than the grid is clamped to the grid
        const Verdict whole = Judge(m.data(), kCols, kRows, 4096, 4096);
        expect(whole.finite, "a picture larger than the grid is clamped to the grid, no read past it");
        expect(Judge(nullptr, kCols, kRows, kPicCols, kPicRows).sign == 0 && Judge(m.data(), 0, 0, 1, 1).sign == 0, "no data: no verdict");
    }
    // ---- the run, the hysteresis ----
    {
        Plausibility p;
        Verdict bad, good, none;
        bad.sign = -1;
        good.sign = 1;
        none.sign = 0;
        bool turned = false;
        for (uint32_t i = 0; i < kBadRun - 1; i++)
            turned |= Feed(p, bad);
        expect(!turned && !p.bad, "one short of the run: not bad yet");
        Feed(p, none);
        expect(!p.bad && p.badRun == kBadRun - 1, "no verdict does not touch the run");
        expect(Feed(p, bad) && p.bad, "the run is complete: bad, reported once");
        expect(!Feed(p, bad) && p.bad, "stays bad without reporting again");
        for (uint32_t i = 0; i < kGoodRun - 1; i++)
            Feed(p, good);
        expect(p.bad, "a few good samples do not clear it yet");
        Feed(p, bad);
        expect(p.bad && p.goodRun == 0, "a bad one restarts the good run");
        for (uint32_t i = 0; i < kGoodRun - 1; i++)
            Feed(p, good);
        expect(p.bad, "restarted: still short of the good run");
        Feed(p, none);
        expect(p.bad && p.goodRun == kGoodRun - 1, "no verdict does not touch the good run");
        Feed(p, good);
        expect(!p.bad && !p.said, "the good run is complete: cleared");
    }
    {   // a good sample in the middle restarts the bad run
        Plausibility p;
        Verdict bad, good;
        bad.sign = -1;
        good.sign = 1;
        for (uint32_t i = 0; i < kBadRun - 1; i++)
            Feed(p, bad);
        Feed(p, good);
        for (uint32_t i = 0; i < kBadRun - 1; i++)
            Feed(p, bad);
        expect(!p.bad, "a good sample in the run restarts it");
    }
    // ---- empty scenes, long: 1000 samples never turn it on ----
    {
        Plausibility p;
        int turned = 0;
        for (int i = 0; i < 1000; i++)
        {
            const std::vector<float> m = (i % 3 == 0)   ? std::vector<float>((size_t) kCols * kRows, 0.0f)
                                         : (i % 3 == 1) ? SmoothMap((unsigned) i, 0.04f, 0.03f, 4)
                                                        : SmoothMap((unsigned) i, 0.0f, 0.1f, 0);
            turned += Feed(p, J(m)) ? 1 : 0;
        }
        expect(turned == 0 && !p.bad, "1000 empty-scene samples: never bad");
        // the same, on a verified read: not even asked
        expect(!Fallback(p, true), "a verified read never falls back");
    }
    {   // a real bad run on an unverified model falls back, on a verified one never
        Plausibility p;
        for (uint32_t i = 0; i < kBadRun; i++)
            Feed(p, J(Noise(i + 1, 0.2f, 0.3f)));
        expect(p.bad && Fallback(p, false) && !Fallback(p, true), "noise: the unverified model falls back, the verified one does not");
    }
    // ---- the verdict follows the model ----
    {
        Plausibility p;
        unsigned long long have = 0;
        const unsigned long long a = VerdictKey(111, 168, 96, false), b = VerdictKey(222, 168, 96, false),
                                 c = VerdictKey(111, 128, 72, false), d = VerdictKey(111, 168, 96, true);
        expect(a != b && a != c && a != d && b != c, "the key tells model, grid and verified apart");
        expect(Follow(p, have, a), "the first key is taken");
        Verdict bad;
        bad.sign = -1;
        for (uint32_t i = 0; i < kBadRun; i++)
            Feed(p, bad);
        expect(p.bad && !Follow(p, have, a), "the same model: the verdict stays");
        expect(Follow(p, have, b) && !p.bad && p.badRun == 0 && p.goodRun == 0 && !p.said, "another model: bad is dropped at once");
        for (uint32_t i = 0; i < kBadRun; i++)
            Feed(p, bad);
        expect(Follow(p, have, c) && !p.bad, "another grid: dropped");
        for (uint32_t i = 0; i < kBadRun; i++)
            Feed(p, bad);
        expect(Follow(p, have, d) && !Fallback(p, true) && !p.bad, "verified turned on: dropped, and never falls back");
    }
    // ---- the decision knows the reason ----
    {
        Facts f;
        f.tapRunning = true;
        f.tapEnabled = true;
        f.freshMap = true;
        f.gridFits = true;
        f.implausible = true;
        Decision dec = Decide(f);
        expect(!dec.model && !dec.produce && dec.why == Why::Implausible, "implausible: the colour test, with its reason");
        expect(std::string(WhyText(Why::Implausible)).find("looks wrong") != std::string::npos, "the reason text says it looks wrong");
        f.implausible = false;
        dec = Decide(f);
        expect(dec.model && dec.produce, "plausible again: the model's mask");
    }
    expect(kBadRatio > kGoodRatio && kMinSignal > 0.0f && kBadRun >= 10 && kGoodRun >= 3 && kSampleEvery >= 1 && kSamplesBehind >= 3,
           "constants");

    if (fails)
    {
        std::printf("%d check(s) failed\n", fails);
        return 1;
    }
    std::printf("nr_skin_plausible_smoke: all checks passed\n");
    return 0;
}
