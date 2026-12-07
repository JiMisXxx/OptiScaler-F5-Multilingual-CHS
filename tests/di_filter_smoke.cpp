// Host test for OptiScaler/menu/input/input_system_di_filter.h: while the menu has input, DirectInput buffer events
// are dropped but the release of a key the game saw pressed is kept ("owed release").
// Build (VS x64 prompt, repo root): cl /std:c++20 /EHsc /W4 tests/di_filter_smoke.cpp
#include "../OptiScaler/menu/input/input_system_di_filter.h"

#include <cstdio>
#include <vector>

static int g_failures = 0;

#define CHECK(c)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                                                   \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

using namespace OptiInput;

static bool IsKey(uint32_t offset)
{
    return offset < 256;
}

static DirectInputEventHead Ev(uint32_t key, bool down, uint32_t tick)
{
    return { key, down ? 0x80u : 0u, tick };
}

static uint32_t Run(std::vector<DirectInputEventHead>& events, bool blockAll, std::optional<uint32_t> until, bool peek,
                    std::bitset<256>& down)
{
    return FilterDirectInputEvents(reinterpret_cast<uint8_t*>(events.data()), sizeof(DirectInputEventHead),
                                   static_cast<uint32_t>(events.size()), blockAll, until, peek, down, IsKey);
}

int main()
{
    // Menu open: a press is dropped, the release of a key the game already saw down is kept.
    {
        std::bitset<256> down;
        down[30] = true;
        std::vector<DirectInputEventHead> ev = { Ev(30, false, 10), Ev(31, true, 11), Ev(31, false, 12) };
        const uint32_t kept = Run(ev, true, std::nullopt, false, down);
        CHECK(kept == 1);
        CHECK(ev[0].Offset == 30 && ev[0].Data == 0);
        CHECK(!down[30]);
        CHECK(!down[31]);
    }

    // A release of a key the game never saw down is dropped.
    {
        std::bitset<256> down;
        std::vector<DirectInputEventHead> ev = { Ev(40, false, 5) };
        CHECK(Run(ev, true, std::nullopt, false, down) == 0);
    }

    // Menu closed at tick 100: events up to and including it are menu time, later ones pass.
    {
        std::bitset<256> down;
        std::vector<DirectInputEventHead> ev = { Ev(50, true, 99), Ev(51, true, 100), Ev(52, true, 101) };
        const uint32_t kept = Run(ev, false, 100u, false, down);
        CHECK(kept == 1);
        CHECK(ev[0].Offset == 52);
        CHECK(down[52]);
    }

    // The tick wraps: 0xFFFFFFFF is before 5 when the menu closed at 5.
    {
        std::bitset<256> down;
        std::vector<DirectInputEventHead> ev = { Ev(60, true, 0xFFFFFFFFu), Ev(61, true, 6) };
        CHECK(Run(ev, false, 5u, false, down) == 1);
        CHECK(ev[0].Offset == 61);
    }

    // A PEEK does not change what the game is told.
    {
        std::bitset<256> down;
        std::vector<DirectInputEventHead> ev = { Ev(70, true, 200) };
        CHECK(Run(ev, false, 100u, true, down) == 1);
        CHECK(!down[70]);
    }

    // Nothing blocked: everything passes untouched.
    {
        std::bitset<256> down;
        std::vector<DirectInputEventHead> ev = { Ev(80, true, 1), Ev(80, false, 2) };
        CHECK(Run(ev, false, std::nullopt, false, down) == 2);
        CHECK(!down[80]);
    }

    if (g_failures == 0)
        std::printf("di_filter_smoke: all passed\n");
    return g_failures == 0 ? 0 : 1;
}
