#include "pch.h"
#include "ll_xell.h"

#include <Util.h>
#include <magic_enum.hpp>
#include <proxies/XeLL_Proxy.h>
#include <native/NativeLowLatency.h>
#include <nvapi/fakenvapi/log.h>
#include <wrl/client.h>

void XeLL::xell_sleep(uint32_t frame_id)
{
    sent_sleep_frame_ids[frame_id % 64] = true;

    // Don't call XeLL when trying to disable XeLL with XeFG active, or when another output does the sleeping
    const bool sleeps = !markers_only && (!forced_mode || is_enabled());

    // With XeFG its frame cap waits in these sleeps: say when they stop or start
    static int lastSleeps = -1;
    if (forced_mode && !markers_only && lastSleeps != (int) sleeps)
    {
        lastSleeps = sleeps;
        LOG_INFO("XeLL sleeps {} with XeFG (low latency {})", sleeps ? "run" : "are skipped",
                 is_enabled() ? "on" : "off");
    }

    if (sleeps)
    {
        LOG_TRACE_LOWLATENCY("Sleeping with frame_id: {}", frame_id);
        o_xellSleep(xell_context, frame_id);
    }
}

void XeLL::add_marker(uint32_t frame_id, xell_latency_marker_type_t marker)
{
    if (!markers_only && !sent_sleep_frame_ids[frame_id % 64])
    {
        LOG_DEBUG("Skipping reporting {} for XeLL because sleep wasn't sent for frame id: {}",
                  magic_enum::enum_name(marker), frame_id);
        return;
    }

    if (markers_only || !forced_mode || is_enabled())
        o_xellAddMarkerData(xell_context, frame_id, marker);
}

bool XeLL::init(IUnknown* pDevice)
{
    if (!pDevice)
    {
        LOG_ERROR("Invalid pointer");
        return false;
    }

    if (!o_xellD3D12CreateContext)
    {
        return false;
    }

    // XeLL only times frames and draws nothing ReShade has to see: its context is made on the real device behind
    // ReShade's proxy in every load order. With ReShade loaded by OptiScaler, a context on ReShade's proxy device
    // crashed in D3D12 on the game's first Reflex markers after a resize (FF7 Rebirth, reading address -1 in D3D12Core
    // from xellAddMarkerData).
    Microsoft::WRL::ComPtr<IUnknown> originalDevice;
    originalDevice.Attach(Util::GetReShadeOriginal(pDevice));

    auto device = originalDevice != nullptr ? originalDevice.Get() : pDevice;

    ID3D12Device* dx12_pDevice = nullptr;
    HRESULT hr = device->QueryInterface(__uuidof(ID3D12Device), reinterpret_cast<void**>(&dx12_pDevice));
    if (hr != S_OK)
        return false;

    // QueryInterface's reference: kept while the context lives (deinit), given back when it can't be made. One leaked
    // per init before.
    dx12_device = dx12_pDevice;

    if (originalDevice != nullptr)
        LOG_DEBUG("Unwrapped ReShade device: {:X} -> {:X}", (size_t) pDevice, (size_t) dx12_pDevice);

#ifdef LOW_LATENCY_INPUTS
    // Created as OptiScaler's own, it goes straight to the real XeLL. Opti's XeFG gets it too.
    auto result = InputXeLL::D3D12CreateLocalContext(dx12_pDevice, (InputXeLL::xell_input_handle_t*) &xell_context) ==
                  XELL_RESULT_SUCCESS;
#else
    auto result = o_xellD3D12CreateContext(dx12_pDevice, &xell_context) == XELL_RESULT_SUCCESS;

    if (result)
    {
        XellHooks::blockExternalContexts(true);
        XellHooks::setOurContext(xell_context);
    }
#endif

    if (!result)
    {
        dx12_device->Release();
        dx12_device = nullptr;
    }

    return result;
}

void XeLL::deinit()
{
#ifndef LOW_LATENCY_INPUTS
    XellHooks::blockExternalContexts(false);
#endif

    o_xellDestroyContext(xell_context);

    if (dx12_device != nullptr)
    {
        dx12_device->Release();
        dx12_device = nullptr;
    }

    LOG_INFO("XeLL deinitialized");
}

void* XeLL::get_tech_context() { return xell_context; }

void XeLL::get_sleep_status(SleepParams* sleep_params)
{
    xell_sleep_params_t xell_sleep_params {};
    auto result = o_xellGetSleepMode(xell_context, &xell_sleep_params) == XELL_RESULT_SUCCESS;

    sleep_params->low_latency_enabled = xell_sleep_params.bLowLatencyMode;
    sleep_params->fullscreen_vrr = true;
    sleep_params->control_panel_vsync_override = false;
}

void XeLL::set_sleep_mode(SleepMode* sleep_mode)
{
    xell_sleep_params_t xell_sleep_params {};

    low_latency_enabled = sleep_mode->low_latency_enabled;

    // Always report XeLL as enabled when XeFG is enabled
    if (forced_mode)
        xell_sleep_params.bLowLatencyMode = true;
    else
        xell_sleep_params.bLowLatencyMode = is_enabled();

    xell_sleep_params.minimumIntervalUs = sleep_mode->minimum_interval_us;
    xell_sleep_params.bLowLatencyBoost = sleep_mode->low_latency_boost;

    // With XeFG, XeLL itself is always told low latency on; whether its sleeps and markers run is the low latency asked
    // for (is_enabled: fakenvapi's Force Reflex, else the caller's mode). Said whenever either changes.
    const auto enabledText = [this]() -> const char*
    {
        if (!forced_mode)
            return "";

        return is_enabled() ? ", with XeFG: sleeps and markers run"
                            : ", with XeFG: low latency off, sleeps and markers skipped";
    };

    // With ForceXeLL we have FG enabled but not actually working
    // but their FPS limit thinks that the FG is working
    if (Config::Instance()->ForceXeLL.value_or_default())
        xell_sleep_params.minimumIntervalUs /= 2;

    if (xell_sleep_params.bLowLatencyMode != last_low_latency_mode ||
        xell_sleep_params.minimumIntervalUs != last_minimum_interval_us ||
        xell_sleep_params.bLowLatencyBoost != last_low_latency_boost)
    {
        // Intel: all GPU work finished first (R11)
        native::lowlatency::WaitForGameQueueIdle();

        auto result = o_xellSetSleepMode(xell_context, &xell_sleep_params) == XELL_RESULT_SUCCESS;

        LOG_INFO("XeLL sleep mode: low latency {}, interval {} us, boost {}{}{}",
                 xell_sleep_params.bLowLatencyMode != 0, (uint32_t) xell_sleep_params.minimumIntervalUs,
                 xell_sleep_params.bLowLatencyBoost != 0, result ? "" : ", refused", enabledText());

        last_low_latency_mode = xell_sleep_params.bLowLatencyMode;
        last_minimum_interval_us = xell_sleep_params.minimumIntervalUs;
        last_low_latency_boost = xell_sleep_params.bLowLatencyBoost;
        last_enabled = is_enabled();
    }
    else if (forced_mode && last_enabled != (int) is_enabled())
    {
        LOG_INFO("XeLL sleep mode unchanged{}", enabledText());
        last_enabled = is_enabled();
    }
}

void XeLL::set_marker(IUnknown* pDevice, const MarkerParams& marker_params)
{
    if (!pDevice)
    {
        LOG_ERROR("Invalid pointer");
        return;
    }

    // XeLL frame ids are uint64_t
    auto frame_id = (uint32_t) marker_params.frame_id;

    switch (marker_params.marker_type)
    {
    case MarkerType::SIMULATION_START:
        simulation_start_last_id = marker_params.frame_id;

        // Call sleep just before simulation start if sleep isn't getting called
        if (sleep_last_id + 10 < simulation_start_last_id)
            xell_sleep(frame_id);

        add_marker(frame_id, XELL_SIMULATION_START);
        break;
    case MarkerType::SIMULATION_END:
        add_marker(frame_id, XELL_SIMULATION_END);
        break;
    case MarkerType::RENDERSUBMIT_START:
        add_marker(frame_id, XELL_RENDERSUBMIT_START);
        break;
    case MarkerType::RENDERSUBMIT_END:
        add_marker(frame_id, XELL_RENDERSUBMIT_END);
        break;
    case MarkerType::PRESENT_START:
        add_marker(frame_id, XELL_PRESENT_START);
        break;
    case MarkerType::PRESENT_END:
        add_marker(frame_id, XELL_PRESENT_END);
        break;
    // The game's own input sample marker (Reflex sends one when the game does), forwarded as XeLL's
    case MarkerType::INPUT_SAMPLE:
        add_marker(frame_id, XELL_INPUT_SAMPLE);
        break;
    default:
        break;
    }
}

void XeLL::set_async_marker(IUnknown* pCommandQueue, const MarkerParams& marker_params)
{
    // The command queue isn't needed, XeLL inputs without an app queue send these too

    // XeLL frame ids are uint64_t
    auto frame_id = (uint32_t) marker_params.frame_id;

    switch (marker_params.marker_type)
    {
    case MarkerType::OUT_OF_BAND_RENDERSUBMIT_START:
        add_marker(frame_id, (xell_latency_marker_type_t) 80860000);
        break;
    case MarkerType::OUT_OF_BAND_RENDERSUBMIT_END:
        add_marker(frame_id, (xell_latency_marker_type_t) 80860001);
        break;
    default:
        break;
    }
}

void XeLL::sleep(std::optional<uint32_t> frame_id)
{
    if (frame_id.has_value())
    {
        sleep_last_id = frame_id.value();
    }
    else
    {
        // This can either be better than sleeping in XELL_SIMULATION_START
        // or be a total mess if +1 is not correct
        sleep_last_id = simulation_start_last_id + 1;
    }

    xell_sleep((uint32_t) sleep_last_id);
}

xell_result_t XeLL::xellGetFramesReports(xell_frame_report_t* outdata) const
{
    if (!o_xellGetFramesReports)
        return XELL_RESULT_ERROR_UNKNOWN;

    return o_xellGetFramesReports(xell_context, outdata);
}
