// Host test for the skin mask stability (shaders/dlssnr/DlssNr_SkinMask.h: StabilityMemory, FilterScore) and a CPU
// measurement of what it does to the mask, printed as numbers. No GPU; the GPU kernel is checked against the same
// FilterScore in tests/nr_skin_stability_gpu.cpp.
//
// Scene statistics come from the real token maps of three NBA 2K27 runs (NrSkinTap dumps, 32 maps of 168 x 96 tokens;
// the maps are shots seconds apart, not consecutive frames, so they give the SCORE DISTRIBUTION and not the frame-to-frame
// noise): 92 % of tokens score below 0.25, 5.8 % lie in the ramp's own zone (0.25 .. 0.45), 1.8 % are above 0.45; the
// overall spread (std) is 0.07 .. 0.15. The frame-to-frame noise is not in the data: it is swept (0.03, 0.06, 0.10 std per
// token and frame, white). The mask maths is the renderer's (Ramp, bilinear token weights, BlendHistory with the old mask).
//
// Build: cl /nologo /std:c++20 /EHsc /W4 /O2 /I. /IOptiScaler tests\nr_skin_stability_smoke.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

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

// ---- the static scene: flicker -------------------------------------------------------------------------------------
// Tokens 24 x 16 (a 384 x 256 picture), true scores drawn once from the measured distribution, noise added per frame.
// pixel mask = BlendHistory(Ramp(bilinear of the token scores), the same pixel's old mask): the renderer's chain with a
// still picture (zero motion), without the colour guide (the guide only reweights the same four tokens).
static float Flicker(float stability, float noise, uint32_t seed)
{
    constexpr int cols = 24, rows = 16, tok = 16, W = cols * tok, H = rows * tok, frames = 160, warm = 20;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> truth(cols * rows);
    for (float& s : truth)
    {
        const float r = u01(rng);
        s = r < 0.924f ? -0.05f + 0.30f * u01(rng) * u01(rng) // mostly 0..0.1, tail to 0.25
                       : (r < 0.982f ? 0.25f + 0.20f * u01(rng) : 0.45f + 0.45f * u01(rng));
    }
    const float memory = StabilityMemory(stability);
    std::vector<float> avg(cols * rows), raw(cols * rows), mask(W * H, 0.0f), prev(W * H, 0.0f);
    double sum = 0.0;
    long count = 0;
    for (int f = 0; f < frames; ++f)
    {
        for (int i = 0; i < cols * rows; ++i)
        {
            raw[i] = truth[i] + noise * gauss(rng);
            avg[i] = FilterScore(raw[i], avg[i], f > 0, memory, 0.0f);
        }
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
            {
                const float tx = (x + 0.5f) / tok - 0.5f, ty = (y + 0.5f) / tok - 0.5f;
                const int x0 = (int) std::floor(tx), y0 = (int) std::floor(ty);
                const float fx = tx - x0, fy = ty - y0;
                float s = 0.0f;
                for (int k = 0; k < 4; ++k)
                {
                    const int px = std::clamp(x0 + (k & 1), 0, cols - 1), py = std::clamp(y0 + (k >> 1), 0, rows - 1);
                    s += ((k & 1) ? fx : 1 - fx) * ((k >> 1) ? fy : 1 - fy) * avg[py * cols + px];
                }
                const float cur = Ramp(s);
                mask[y * W + x] = f == 0 ? cur : BlendHistory(cur, prev[y * W + x]);
            }
        if (f >= warm)
            for (int i = 0; i < W * H; ++i)
            {
                sum += std::fabs(mask[i] - prev[i]);
                ++count;
            }
        prev = mask;
    }
    return (float) (sum / (double) count);
}

// ---- the moving edge: lag and ghost --------------------------------------------------------------------------------
// One row of 80 tokens. Skin lies left of the edge and the edge moves by v pixels a frame, right (the skin grows) or left
// (it retreats). A token's raw score is 0.05 + 0.6 x the share of it that is skin; skin pixels move with the edge (the
// motion vector there is v), the background does not. The pixel mask is built as in the renderer: the bilinear token score,
// Ramp, then BlendHistory against the old mask moved along the motion.
struct EdgeResult
{
    float lagPx;   // mean (true edge - mask edge) for a growing edge, pixels (positive = the mask is behind)
    float ghost;   // mean of the largest mask value more than 8 px behind a retreating edge (0 = none)
    float ghostWide; // worst frame of the same
};

static EdgeResult Edge(float stability, float speed)
{
    constexpr int cols = 80, tok = 16, W = cols * tok, frames = 36;
    const float memory = StabilityMemory(stability);
    EdgeResult out {};
    for (int dir = +1; dir >= -1; dir -= 2)
    {
        const float start = dir > 0 ? 200.0f : 1000.0f;
        std::vector<float> avg(cols), mask(W, 0.0f), prev(W, 0.0f);
        double lagSum = 0.0, ghostSum = 0.0, ghostMax = 0.0;
        int lagN = 0, ghostN = 0;
        for (int f = 0; f < frames; ++f)
        {
            const float e = start + dir * speed * (float) f; // the true edge
            for (int k = 0; k < cols; ++k)
            {
                const float cover = std::clamp((e - tok * k) / tok, 0.0f, 1.0f);
                const float raw = 0.05f + 0.6f * cover;
                const float centre = tok * k + 8.0f;
                const float move = centre < e ? speed : 0.0f;
                avg[k] = FilterScore(raw, avg[k], f > 0, memory, move);
            }
            for (int x = 0; x < W; ++x)
            {
                const float t = (x + 0.5f) / tok - 0.5f;
                const int k0 = (int) std::floor(t);
                const float fx = t - k0;
                const float s = avg[std::clamp(k0, 0, cols - 1)] * (1 - fx) + avg[std::clamp(k0 + 1, 0, cols - 1)] * fx;
                const float cur = Ramp(s);
                if (f == 0)
                {
                    mask[x] = cur;
                    continue;
                }
                const float from = (x + 0.5f) < e ? x - dir * speed : (float) x; // where this pixel was a frame ago
                const float p = std::clamp(from - 0.5f, 0.0f, (float) (W - 1));
                const int p0 = (int) std::floor(p);
                const float pf = p - p0;
                const float old = prev[p0] * (1 - pf) + prev[std::min(p0 + 1, W - 1)] * pf;
                mask[x] = BlendHistory(cur, old);
            }
            if (f >= 4)
            {
                if (dir > 0)
                {
                    int edge = 0;
                    while (edge < W && mask[edge] >= 0.5f)
                        ++edge;
                    lagSum += e - (float) edge;
                    ++lagN;
                }
                else
                {
                    float worst = 0.0f;
                    for (int x = (int) e + 8; x < std::min(W, (int) e + 8 + 200); ++x)
                        worst = std::max(worst, mask[x]);
                    ghostSum += worst;
                    ghostMax = std::max(ghostMax, (double) worst);
                    ++ghostN;
                }
            }
            prev = mask;
        }
        if (dir > 0)
            out.lagPx = (float) (lagSum / lagN);
        else
        {
            out.ghost = (float) (ghostSum / ghostN);
            out.ghostWide = (float) ghostMax;
        }
    }
    return out;
}

int main()
{
    // The setting: out of range or not a number reads as the default; 0 is exactly off
    expect(ClampStability(0.3f) == 0.3f && ClampStability(0.0f) == 0.0f && ClampStability(1.0f) == 1.0f, "in range");
    expect(ClampStability(-1.0f) == 0.0f && ClampStability(5.0f) == 1.0f, "clamped");
    expect(ClampStability(std::nanf("")) == kDefaultStability, "not a number reads as the default");
    expect(kDefaultStability == 0.9f, "default 0.9");
    expect(StabilityMemory(0.0f) == 0.0f, "stability 0 has no memory");
    expect(near(StabilityMemory(1.0f), kMaxMemory), "stability 1 is the longest memory");
    expect(near(StabilityMemory(0.6f), 0.95f * (1.0f - 0.16f)), "memory at 0.6");
    expect(StabilityMemory(0.3f) < StabilityMemory(0.6f) && StabilityMemory(0.6f) < StabilityMemory(0.9f), "monotonic");

    // The filter: off is exactly the raw score, bit for bit
    for (float raw : { -0.2f, 0.0f, 0.1f, 0.34f, 0.35f, 0.9f })
        for (float old : { -0.1f, 0.2f, 0.7f })
            expect(FilterScore(raw, old, true, 0.0f, 0.0f) == raw && FilterScore(raw, old, false, 0.9f, 0.0f) == raw,
                   "memory 0 or no old average gives the raw score exactly");
    // a small wobble is averaged, a big jump and a move are not
    expect(near(FilterScore(0.40f, 0.36f, true, 0.8f, 0.0f), 0.40f + (0.36f - 0.40f) * 0.8f), "a small difference is averaged");
    expect(FilterScore(0.80f, 0.10f, true, 0.9f, 0.0f) == 0.80f, "a big jump takes the raw score");
    expect(FilterScore(0.40f, 0.36f, true, 0.9f, 3.0f) == 0.40f, "a moving token takes the raw score");
    expect(near(FilterScore(0.40f, 0.36f, true, 0.9f, 0.2f), 0.40f + (0.36f - 0.40f) * 0.9f), "a still token is averaged");
    expect(!std::isfinite(FilterScore(std::nanf(""), 0.2f, true, 0.9f, 0.0f)), "a bad raw score is passed on (the ramp reads it as 0)");
    expect(FilterScore(0.4f, std::nanf(""), true, 0.9f, 0.0f) == 0.4f, "a bad old average is dropped");

    // Flicker on a still picture
    std::printf("\nstill picture: mean |change| of the mask per pixel and frame (x1e-4), 24 x 16 tokens, 160 frames\n");
    std::printf("  token noise    stab 0     stab 0.3   stab 0.6   stab 1.0    (0.6 / 0)\n");
    float ratioMid = 1.0f;
    for (float noise : { 0.03f, 0.06f, 0.10f })
    {
        const float f0 = Flicker(0.0f, noise, 7), f3 = Flicker(0.3f, noise, 7), f6 = Flicker(0.6f, noise, 7),
                    f10 = Flicker(1.0f, noise, 7);
        std::printf("  %.2f         %8.1f   %8.1f   %8.1f   %8.1f    %.2f\n", noise, f0 * 1e4f, f3 * 1e4f, f6 * 1e4f, f10 * 1e4f,
                    f6 / f0);
        expect(f6 < f0 && f10 <= f6 && f3 <= f0, "more stability, less flicker (noise " + std::to_string(noise) + ")");
        if (near(noise, 0.06f))
            ratioMid = f6 / f0;
    }
    expect(ratioMid < 0.6f, "stability 0.6 cuts the flicker by at least 40 % at noise 0.06");

    // A moving edge
    std::printf("\nmoving edge, noise-free: growing edge lag (px behind the true edge), retreating edge ghost (largest mask\n"
                "value more than 8 px behind it: mean / worst frame)\n");
    std::printf("  px/frame    lag s0    lag s0.6   lag s1.0   |  ghost s0       ghost s0.6      ghost s1.0\n");
    for (float v : { 1.0f, 4.0f, 16.0f })
    {
        const EdgeResult a = Edge(0.0f, v), b = Edge(0.6f, v), c = Edge(1.0f, v);
        std::printf("  %5.0f     %7.1f   %7.1f    %7.1f    |  %.3f / %.3f   %.3f / %.3f   %.3f / %.3f\n", v, a.lagPx, b.lagPx,
                    c.lagPx, a.ghost, a.ghostWide, b.ghost, b.ghostWide, c.ghost, c.ghostWide);
        if (v >= 16.0f)
        {
            expect(b.lagPx <= a.lagPx + 4.0f, "16 px/frame: the growing edge is no later than without it (+4 px)");
            expect(b.ghostWide <= a.ghostWide + 0.05f, "16 px/frame: no more ghost than without it (+0.05)");
        }
        else
        {
            expect(b.lagPx <= a.lagPx + 24.0f, "slow edges: at most 24 px later at stability 0.6");
            expect(b.ghostWide <= a.ghostWide + 0.35f, "slow edges: ghost within 0.35 at stability 0.6");
        }
    }

    if (fails == 0)
        std::printf("\nnr_skin_stability_smoke: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
