// Host check of the Fake HDR rules that live in headers: the settings clamp, the colour-space
// choice and the native driver's ownership of the look. No GPU and no game needed.
// cl /std:c++20 /EHsc /W4 tests/fakehdr_rules_smoke.cpp
#include "../OptiScaler/native/NativeDriver.h"
#include "../OptiScaler/shaders/fakehdr/FakeHdr_Common.h"

#include <cstdio>

using namespace native;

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

int main()
{
    // Every place the settings are read goes through the clamp (hand-edited ini values included),
    // and it leaves the look's defaults (linear off, white at the picture's own) alone.
    {
        const auto clamped = ClampFakeHdrSettings(-1.0f, 9.0f, 0.5f);
        CHECK(clamped.Power == 0.0f && clamped.Radius1 == 8.0f && clamped.Radius2 == 0.5f);
        CHECK(!clamped.LinearInput && clamped.LinearWhite == 1.0f);

        const auto inside = ClampFakeHdrSettings(1.3f, 0.79f, 0.87f);
        CHECK(inside.Power == 1.3f && inside.Radius1 == 0.79f && inside.Radius2 == 0.87f);
    }

    // The picture's colour space decides the branch (the native path once had this inverted, and
    // ran the display-space look on PQ pictures): scRGB is the linear one (1.0 = 80 nits), sRGB is
    // display-referred already, PQ is neither and the look skips it on the native path.
    CHECK(FakeHdrIsLinearInput(FakeHdrColourSpace::ScRgb));
    CHECK(!FakeHdrIsLinearInput(FakeHdrColourSpace::Srgb));
    CHECK(!FakeHdrIsLinearInput(FakeHdrColourSpace::Pq));

    CHECK(FakeHdrAppliesTo(FakeHdrColourSpace::Srgb));
    CHECK(FakeHdrAppliesTo(FakeHdrColourSpace::ScRgb));
    CHECK(!FakeHdrAppliesTo(FakeHdrColourSpace::Pq));

    // Who runs the look on the native path: only the producer that presents the picture. Motion
    // without native input (guides only) has no picture of ours, and the virtual upscaler's route
    // runs the look in the upscaler's own pipeline - with the producer running it too, it landed
    // on the picture twice.
    for (bool apply : { false, true })
        for (bool virtualUpscaler : { false, true })
            CHECK(NativeDriver::FakeHdrOnProducerPicture(apply, virtualUpscaler) == (apply && !virtualUpscaler));

    // A zero-sized region is the whole resource at (0, 0) - every route but the two bridged ones,
    // which name the view they looked.
    const FakeHdrRegion whole {};
    CHECK(whole.X == 0 && whole.Y == 0 && whole.Width == 0 && whole.Height == 0);

    printf(fails == 0 ? "fakehdr rules: ok\n" : "fakehdr rules: %d FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
