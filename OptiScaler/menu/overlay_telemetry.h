#pragma once

// The FPS overlay's GPU and CPU rows: temperature, hot spot, GPU power and usage, from the GPU driver
// (AMD ADL, NVIDIA NVML / NVAPI), Windows' performance counters, the sensor apps' shared memory (HWiNFO64, MSI
// Afterburner, Core Temp) or, under Proton, the kernel's hwmon sensors. Implemented in overlay_telemetry.cpp: one
// worker thread polls while the overlay asks and stops 2 s after it stops asking, so the render thread only copies the
// last results. Every row is off by default.
//
// The clocks are only read while their row is on (the overlay passes wantClock): they are extra driver or PDH reads
// that the other rows do not need, and were removed once for that cost.

#include <cstdint>
#include <optional>

class State;

namespace OverlayTelemetry
{
struct GpuMetrics
{
    std::optional<double> tempC;
    std::optional<double> hotspotC; // The hottest sensor: AMD junction, NVIDIA hot spot
    std::optional<double> powerW;
    std::optional<double> usagePercent; // The busiest engine, as Task Manager shows it
    std::optional<double> clockMhz;     // The graphics core's current clock, as the driver reports it

    bool hasAny() const
    {
        return tempC.has_value() || hotspotC.has_value() || powerW.has_value() || usagePercent.has_value() ||
               clockMhz.has_value();
    }
};

struct CpuMetrics
{
    std::optional<double> tempC;    // Package, or AMD's Tctl
    std::optional<double> hotspotC; // The hottest core or CCD
    std::optional<double> usagePercent;
    std::optional<double> clockMhz; // The whole CPU's effective clock, not one core's

    bool hasAny() const
    {
        return tempC.has_value() || hotspotC.has_value() || usagePercent.has_value() || clockMhz.has_value();
    }
};

// The last results, and a request to keep polling (the worker starts on the first request). wantClock asks for the
// clock rows too: they are only read while their option is on.
GpuMetrics QueryGpu(State& state, bool wantClock = false);
CpuMetrics QueryCpu(State& state, bool wantClock = false);

struct CpuSensorAvailability
{
    bool temp = false;
    bool hotspot = false;
    bool known = false; // The CPU was polled at least once (a CPU row on); before that the menu leaves the options open
};

// What the last CPU poll found, for the menu. Never starts polling itself: opening the menu runs nothing.
CpuSensorAvailability PeekCpuSensorAvailability();
} // namespace OverlayTelemetry
