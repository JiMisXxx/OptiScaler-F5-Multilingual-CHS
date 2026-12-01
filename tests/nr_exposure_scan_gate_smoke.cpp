// Host check of DlssNr_ExposureScanGate.h (when the D3D12 exposure scan runs): never on a finished picture, decided by
// the frame and not by the setting once NR has run, and the menu's "off with Finished Picture" only when it would run.
// No GPU and no game needed.
// cl /std:c++20 /EHsc /W4 tests/nr_exposure_scan_gate_smoke.cpp
#include "../OptiScaler/dlssnr/DlssNr_ExposureScanGate.h"

#include <cstdio>

using namespace DlssNrExposureScanGate;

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
    // Before NR's first frame the setting stands in
    CHECK(FinishedPictureNow(kNoFrameYet, true));
    CHECK(!FinishedPictureNow(kNoFrameYet, false));

    // Once NR has run, the frame decides: FinishedPicture set but NR at the upscaler (virtual upscaler backend) scans
    CHECK(!FinishedPictureNow(0, true));
    CHECK(FinishedPictureNow(1, false));
    CHECK(FinishedPictureNow(1, true));

    // Auto (the default) and every asked-for mode stand aside on a finished picture (FF7 Rebirth hang)
    CHECK(!Wanted(false, true, true));
    CHECK(!Wanted(true, false, true));
    CHECK(!Wanted(true, true, true));

    // Unchanged at the upscaler
    CHECK(Wanted(false, true, false));
    CHECK(Wanted(true, false, false));
    CHECK(!Wanted(false, false, false));

    // The menu note only when the scan would otherwise run
    CHECK(Paused(false, true, true));
    CHECK(Paused(true, false, true));
    CHECK(!Paused(false, false, true));
    CHECK(!Paused(false, true, false));

    // Never both
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int f = 0; f < 2; ++f)
                CHECK(!(Wanted(a, b, f) && Paused(a, b, f)));

    if (fails == 0)
        printf("nr_exposure_scan_gate_smoke: all passed\n");
    return fails == 0 ? 0 : 1;
}
