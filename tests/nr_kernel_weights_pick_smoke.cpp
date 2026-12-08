// x64 MSVC: cl /std:c++20 /EHsc /W4 /WX /O2 tests/nr_kernel_weights_pick_smoke.cpp
// Which weights file a chosen Model weights set gives under a kernel set (OptiScaler/dlssnr/forwarder/
// kernel_weights_pick.h): the name carries the CRC of the kernel set's own weights, a missing or wrong-sized file
// leaves the kernel set's own weights.
#include "../OptiScaler/dlssnr/forwarder/kernel_weights_pick.h"

#include <cstdio>

using namespace ksetpick;

static int failures = 0;
#define CHECK(c)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            printf("FAIL line %d: %s\n", __LINE__, #c);                                                                \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

int main()
{
    // The name is the resource, the CRC in eight upper-case hex digits, .bin
    CHECK(FileName("WEIGHTS_CC_SMALL_FP8", 0xF698F2EAu) == "WEIGHTS_CC_SMALL_FP8.F698F2EA.bin");
    CHECK(FileName("WEIGHTS_HT", 0x076B9C58u) == "WEIGHTS_HT.076B9C58.bin");
    CHECK(FileName("WEIGHTS_HT", 0x0000ABCDu) == "WEIGHTS_HT.0000ABCD.bin"); // zero padded
    // A served copy is freed only on the tested DLL and API, when another one took its place a while ago
    CHECK(MayFree(true, false, false, 11.0));
    CHECK(!MayFree(false, false, false, 11.0) && !MayFree(true, true, false, 11.0));
    CHECK(!MayFree(true, false, true, 1000.0) && !MayFree(true, false, false, 9.0));
    // Each layout has its own file: the kernel set's CRC never picks the base DLL's file
    CHECK(FileName("WEIGHTS_HT", 0x076B9C58u) != FileName("WEIGHTS_HT", 0xB3D28FC9u));

    // Found with the right size: served
    CHECK(Decide(true, false, 1000, 1000) == Outcome::Chosen);
    // Not there: the kernel set's own weights
    CHECK(Decide(false, false, -1, 1000) == Outcome::NoFile);
    // Wrong size (a file for the other layout renamed, or cut short)
    CHECK(Decide(true, false, 999, 1000) == Outcome::WrongSize);
    CHECK(Decide(true, false, 1001, 1000) == Outcome::WrongSize);
    // There but unreadable
    CHECK(Decide(true, true, -1, 1000) == Outcome::Unreadable);
    // Sizes above 4 GB do not wrap
    CHECK(Decide(true, false, 0x100000000LL + 5, 5) == Outcome::WrongSize);

    printf(failures ? "FAILED\n" : "OK\n");
    return failures ? 1 : 0;
}
