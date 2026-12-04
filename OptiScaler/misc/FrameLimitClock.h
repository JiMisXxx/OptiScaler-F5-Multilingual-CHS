#pragma once
// The frame limiter's clock: QueryPerformanceCounter ticks in nanoseconds. The wall clock it used before
// (GetSystemTimePreciseAsFileTime) moves when Windows sets the time, and a step of it was a limiter hitch
// (TechvibeCoder07, PR #364). No Windows header: a host test can include it.

#include <cstdint>

namespace FrameLimitClock
{
// Ticks at `frequency` per second to nanoseconds, without overflowing for any tick count a running PC reaches (whole
// seconds and the rest apart: ticks * 1e9 alone overflows after about 30 minutes at 10 MHz)
inline uint64_t TicksToNs(uint64_t ticks, uint64_t frequency)
{
    if (frequency == 0)
        return 0;

    return (ticks / frequency) * 1'000'000'000ull + (ticks % frequency) * 1'000'000'000ull / frequency;
}
} // namespace FrameLimitClock
