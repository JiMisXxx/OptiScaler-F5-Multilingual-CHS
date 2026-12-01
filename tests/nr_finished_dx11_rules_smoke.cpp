// Host check of dlssnr/DlssNr_FinishedDx11Rules.h: the capture ring of Finished Picture on a Direct3D 11 game that calls
// its own upscaler, the capture's refusals and the menu's availability rule. No GPU and no game.
//
//   cl /std:c++20 /EHsc /W4 tests\nr_finished_dx11_rules_smoke.cpp
#include "../OptiScaler/dlssnr/DlssNr_FinishedDx11Rules.h"

#include <cstdio>
#include <cstring>

using namespace DlssNr::FinishedDx11Rules;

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
    // An empty ring: any slot is free, nothing to take, not wanted
    {
        Ring ring;
        CHECK(ring.PickWrite(0) >= 0);
        CHECK(ring.PickTake(1) == -1);
        CHECK(!ring.Recent(1));
    }

    // One capture, taken once by the present of the same or the next frame, never twice
    {
        Ring ring;
        const int a = ring.PickWrite(0);
        ring.Filled(a, 10, 1);
        CHECK(ring.Recent(10));
        CHECK(ring.PickTake(10) == a);
        CHECK(ring.PickTake(11) == a);
        CHECK(ring.PickTake(12) == a);
        CHECK(ring.PickTake(13) == -1); // too old: a menu, the game stopped calling its upscaler
        ring.Taken(a, 2);
        CHECK(ring.PickTake(10) == -1); // a second present of the same picture gets nothing
        CHECK(ring.slots[a].busyUntil == 2);
    }

    // Writes never go to a slot the GPU may still use; with all busy the capture is skipped (no CPU wait)
    {
        Ring ring;
        uint64_t fence = 0;
        int written[kRing] = {};

        for (size_t i = 0; i < kRing; ++i)
        {
            written[i] = ring.PickWrite(0);
            CHECK(written[i] >= 0);
            ring.Filled(written[i], 20 + i, ++fence);
        }

        for (size_t i = 0; i < kRing; ++i)
            for (size_t j = i + 1; j < kRing; ++j)
                CHECK(written[i] != written[j]);
        CHECK(ring.PickWrite(0) == -1);
        CHECK(ring.PickWrite(fence - 1) == -1 || ring.PickWrite(fence - 1) == written[0]);
        // Done up to the first slot's copy: that one (the oldest) is written next
        CHECK(ring.PickWrite(1) == written[0]);
        // The newest is the one a present takes, an older untaken one is never used in its place
        const uint64_t newestEpoch = 20 + kRing - 1;
        const int newest = written[kRing - 1];
        CHECK(ring.PickTake(newestEpoch) == newest);
        ring.Taken(newest, 10);
        CHECK(ring.PickTake(newestEpoch) == -1);
        // A taken slot stays busy until the present's list is past
        CHECK(ring.slots[newest].busyUntil == 10);
        CHECK(ring.PickWrite(9) != newest);
        // All done: the oldest goes first
        CHECK(ring.PickWrite(10) == written[0]);
    }

    // GPU-bound: 3 presents queued (D3D11's default latency). Frame n's capture comes before present n, when presents
    // up to n-1 are sent and the GPU is done only with frame n-4: the captures of n-1, n-2 and n-3 are still read. Every
    // frame still finds a free slot and its present takes its own capture: no skipped capture, no history reset.
    {
        Ring ring;
        uint64_t fence = 0;
        uint64_t doneAt[256] = {}; // fence value at which frame n's NR list is done
        int skipped = 0;
        int missed = 0;

        for (uint64_t n = 1; n < 200; ++n)
        {
            const uint64_t completed = n > 4 ? doneAt[n - 4] : 0;

            const int w = ring.PickWrite(completed);
            if (w < 0)
            {
                ++skipped;
                continue;
            }

            ring.Filled(w, n, ++fence);

            const int t = ring.PickTake(n);
            if (t != w)
                ++missed;
            else
                ring.Taken(t, ++fence);

            doneAt[n] = fence;
        }

        CHECK(skipped == 0);
        CHECK(missed == 0);
    }

    // A new capture after a taken one is handed out again
    {
        Ring ring;
        const int a = ring.PickWrite(0);
        ring.Filled(a, 5, 1);
        ring.Taken(a, 2);
        const int b = ring.PickWrite(2);
        CHECK(b >= 0 && b != a);
        ring.Filled(b, 6, 3);
        CHECK(ring.PickTake(6) == b);
    }

    // Wanted for kRecentPresents after the last capture, then not; Clear forgets everything
    {
        Ring ring;
        ring.Filled(ring.PickWrite(0), 100, 1);
        CHECK(ring.Recent(100 + kRecentPresents));
        CHECK(!ring.Recent(101 + kRecentPresents));
        ring.Clear();
        CHECK(!ring.Recent(100));
        CHECK(ring.PickTake(100) == -1);
    }

    // The capture's refusals: dxvk first, then another bridge, then before SR; none otherwise (OptiScaler's D3D11 frame
    // generation is not a refusal: the caller passes false for it)
    CHECK(CaptureRefusal(false, false, false) == nullptr);
    CHECK(std::strstr(CaptureRefusal(true, true, true), "dxvk") != nullptr);
    CHECK(std::strstr(CaptureRefusal(true, true, false), "bridge") != nullptr);
    CHECK(std::strstr(CaptureRefusal(false, true, false), "before Super Resolution") != nullptr);

    // The menu: no feature yet = offered; a D3D11 game (native D3D11 backend or w/Dx12) yes, not on dxvk; native D3D12
    // and Vulkan yes; a Vulkan game on a D3D12 backend no
    CHECK(FinishedPictureAvailability(false, false, false, false, false) == Availability::Available);
    CHECK(FinishedPictureAvailability(true, true, false, false, false) == Availability::Available); // native D3D11
    CHECK(FinishedPictureAvailability(true, true, false, true, true) == Availability::Available);   // w/Dx12
    CHECK(FinishedPictureAvailability(true, true, true, false, false) == Availability::NotOnDxvk);
    CHECK(FinishedPictureAvailability(true, true, true, true, true) == Availability::NotOnDxvk);
    CHECK(FinishedPictureAvailability(true, false, false, false, true) == Availability::Available); // native D3D12/Vk
    CHECK(FinishedPictureAvailability(true, false, false, true, true) == Availability::NeedsNativeGame);

    printf("%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
