#pragma once

// The FPS overlay's GPU and CPU rows: temperature, hot spot, power, voltage, clocks and usage, from the GPU driver
// (AMD ADL, NVIDIA NVML / NVAPI), Windows' performance counters, the sensor apps' shared memory (HWiNFO64, MSI
// Afterburner, Core Temp) or, under Proton, the kernel's hwmon sensors. Implemented in overlay_telemetry.cpp: one worker
// thread polls while the overlay asks and stops 2 s after it stops asking, so the render thread only copies the last
// results. Every row is off by default.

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
    std::optional<double> voltageV;
    std::optional<uint32_t> coreClockMhz;
    std::optional<uint32_t> memClockMhz;
    std::optional<double> usagePercent; // The busiest engine, as Task Manager shows it

    bool hasAny() const
    {
        return tempC.has_value() || hotspotC.has_value() || powerW.has_value() || voltageV.has_value() ||
               coreClockMhz.has_value() || memClockMhz.has_value() || usagePercent.has_value();
    }
};

struct CpuMetrics
{
    std::optional<double> tempC;    // Package, or AMD's Tctl
    std::optional<double> hotspotC; // The hottest core or CCD
    std::optional<double> powerW;
    std::optional<double> voltageV;
    std::optional<uint32_t> clockMhz;
    std::optional<double> usagePercent;

    bool hasAny() const
    {
        return tempC.has_value() || hotspotC.has_value() || powerW.has_value() || voltageV.has_value() ||
               clockMhz.has_value() || usagePercent.has_value();
    }
};

// The last results, and a request to keep polling (the worker starts on the first request)
GpuMetrics QueryGpu(State& state);
CpuMetrics QueryCpu(State& state);

struct CpuSensorAvailability
{
    bool temp = false;
    bool hotspot = false;
    bool known = false; // The CPU was polled at least once (a CPU row on); before that the menu leaves the options open
};

// What the last CPU poll found, for the menu. Never starts polling itself: opening the menu runs nothing.
CpuSensorAvailability PeekCpuSensorAvailability();
} // namespace OverlayTelemetry
