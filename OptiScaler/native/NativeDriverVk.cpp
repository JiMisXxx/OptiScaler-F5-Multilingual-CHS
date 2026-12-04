#include "pch.h"

#include "NativeDriverVk.h"

#include <native/DebugPreviewVk.h>
#include <native/FlowDiagnosticUi.h>
#include <native/FpsLog.h>
#include <native/GuideRunner.h>
#include <native/NativeDriver.h>
#include <native/VkFrameSource.h>
#include <native/VkPresentBridge.h>

#include <Config.h>
#include <dlssnr/DlssNrFeature_Dx12.h>
#include <dlssnr/DlssNr_FinishedVk.h>
#include <dlssnr/DlssNr_FinishedVkRules.h>
#include <dlssnr/DlssNr_OpticalMotion.h>
#include <framegen/IFGFeature.h>
#include <misc/IdentifyGpu.h>
#include <resource_tracking/GenericDepth_Vk.h>
#include <shaders/dlssnr/DlssNr_FinishedReady.h>

#include <imgui/imgui.h>
#include <imgui/imgui_impl_vulkan.h>

#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>

// The Vulkan counterpart of native/NativeDriverDx11.cpp: the same shared frame step (native::NativeDriver), a different
// adapter (native::VkFrameSource). The debug view is a D3D12 texture; the Vulkan menu (ImGui_ImplVulkan) shows a copy
// of it (native/DebugPreviewVk.h), made in the menu's present (menu/menu_overlay_vk.cpp), which runs after this
// driver's OnPresent. Under the bridge's D3D12 swap chain the menu draws with D3D12 (on the producer's own device, so
// the D3D12 menu's descriptor could show it directly; not done yet): no picture there for now.

namespace
{

native::NativeDriver g_driver("Native motion (Vulkan)", ", on a private D3D12 device on the Vulkan device's adapter");
native::VkFrameSource g_source;
std::mutex g_runMutex;
native::FlowDiagnosticUi g_ui;
native::DebugPreviewVk g_preview;
// The frame rate after a settings change (native/FpsLog.h), under g_runMutex: fed once per game present (F5Low's
// generated frames go through its driver entry, not this hook). No XeFG shown-frame total on Vulkan: the shown rate
// says "?" while frame generation runs.
native::fpslog::Tracker g_fps;

bool VulkanMenu()
{
    const char* renderer = ImGui::GetIO().BackendRendererName;
    return renderer != nullptr && std::strcmp(renderer, "imgui_impl_vulkan") == 0;
}

// The debug view's picture for the Vulkan menu, or 0 (another API draws the menu, or the copy could not be made).
ImTextureID FlowTexture(ID3D12Resource* texture)
{
    if (!VulkanMenu())
        return 0;

    return (ImTextureID) g_preview.Export(g_source.Queue12(), texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
}

// What the present waits on once the frame was processed: VkPresentInfoKHR keeps a pointer to it.
VkSemaphore g_presentWait = VK_NULL_HANDLE;

// The mode with frame generation is chosen but the game's swapchain was made without the bridge.
bool g_frameGenerationMode = false;

// Why the frame source left the present's Vulkan device alone (a second device the game made), for the menu. Copied out of
// the frame source under the run mutex; the menu thread reads it under its own.
std::mutex g_refusalMutex;
std::string g_refusal;

// Finished Picture on a game that calls its own DLSS (dlssnr/DlssNr_FinishedVk.h): the frame is made from the guides
// the game gave that call, not from Optical F5Low's motion estimate, by a D3D12 list of its own (native/GuideRunner.h).
std::unique_ptr<native::GuideRunner> g_guideRunner;
// Finished Picture is on and the game calls its DLSS: the status line is NR's own
std::atomic<bool> g_fpWanted { false };
// NR ran on the last present from the game's guides
std::atomic<bool> g_fpRan { false };
// The last present went to the Vulkan frame generation bridge's D3D12 swapchain
bool g_bridgedPresent = false;

// When the last present that ran NR from the game's guides was, or Finished Picture last wanted one (steady
// milliseconds)
double g_fpActiveMs = 0.0;
constexpr double kFpIdleMs = 10000.0; // as the other NR paths: ten seconds off, and the pass goes

// [DlssNr] MotionSource=optical (dlssnr/DlssNr_OpticalMotion.h): the present the flow was last measured for (0: none),
// and the guides handed to the Finished Picture list, held kFlowHeld presents: past the guide runner's ring
// (GuideRunner::kRing), which has waited for the list that read them by then. The producer makes its guides again at a
// size change while that list may still run.
uint64_t g_flowPresent = 0;
constexpr uint32_t kFlowHeld = 4;
Microsoft::WRL::ComPtr<ID3D12Resource> g_flowHeld[kFlowHeld][2];
uint32_t g_flowNext = 0;

void ReleaseFlowHeld()
{
    for (auto& held : g_flowHeld)
        held[0].Reset(), held[1].Reset();

    g_flowPresent = 0;
}

// Frame generation on this swapchain: OptiScaler's own (FSR FG, DLSS-G output, ...) or the game's DLSS-G. Finished
// Picture takes its pictures from the game's present, which these replace or follow with frames of their own: a later
// story.
bool OptiFrameGenerationOn()
{
    auto* fg = State::Instance().CurrentFG();
    return fg != nullptr && fg->IsActive() && !fg->IsPaused();
}

bool GameDlssgGenerates(uint64_t present)
{
    auto& state = State::Instance();
    return state.dlssgLastEvaluateGeneratesVk.load() &&
           DlssNr::PresentsSince(present, state.dlssgLastEvaluateFrameVk.load()) <= 30;
}

DXGI_COLOR_SPACE_TYPE ToDxgiSpace(native::ColorSpace space)
{
    return space == native::ColorSpace::ScRgb ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
           : space == native::ColorSpace::Pq  ? DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
                                              : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
}

// One present from the game's guides: the copy in (with the game's depth and motion beside the picture), NR on the
// D3D12 side, the copy back. The frame source is set to this present already. True when the picture went through NR.
// Finished Picture has not run for kFpIdleMs (NR off, another placement, the game stopped calling its DLSS): its D3D12
// list object, the model and surfaces on the private device, the HDR10 scratch pair and the composition pass go, the
// way a switched-off NR lets go. Never while Optical F5Low's NR or the virtual upscaler can use the same pass.
void LetGoWhenIdle(uint64_t presentCount)
{
    // The pass (model, scratch pair, history) is shared with Optical F5Low's NR on this device (NativeMotion ->
    // ApplyNativeInput) and the virtual upscaler: while any of them can run, nothing is released and the idle clock
    // starts over, so a release comes kFpIdleMs after their last use and no list of theirs is still in flight
    const double nowMs = Util::MillisecondsNow();
    // And NR at the game's upscaler call through the bridge (before or after SR): on this device it is the same pass.
    // Released under it, the model was made again every frame and released again (the D3D11 twin's AC report,
    // 2026-11-30). Counted while it really ran recently, not by the settings.
    const double seamUsedMs = DlssNr::UpscalerSeamUsedMs();
    const bool seamRecent = seamUsedMs > 0.0 && nowMs - seamUsedMs < kFpIdleMs;
    const bool otherNrUser = seamRecent || native::NativeDriver::MotionUsed() ||
                             Config::Instance()->DlssNrNativeUpscaler.value_or_default() || g_driver.NrOnlyRunning();

    if (otherNrUser)
        g_fpActiveMs = nowMs;

    if (g_guideRunner == nullptr ||
        !DlssNr::FinishedVkRules::MayReleaseIdlePass(nowMs, g_fpActiveMs, kFpIdleMs, otherNrUser))
        return;

    ID3D12CommandQueue* queue = g_source.Queue12();

    if (queue == nullptr || g_guideRunner->Device() != g_source.Device12())
    {
        g_guideRunner.reset();
        return;
    }

    // Not every present: a pass that still holds something (parked until the GPU is done with it) is tried again a
    // second later, until it is gone
    g_fpActiveMs = nowMs - kFpIdleMs + 1000.0;

    // Idle for seconds: its last list is long finished, so this does not wait
    g_guideRunner->WaitIdle();
    bool holds = true;
    g_guideRunner->RunEmpty(queue, [&](ID3D12GraphicsCommandList* cmd)
                            { holds = DlssNr::ReleaseFinishedIdle(cmd, presentCount); });

    if (!holds)
    {
        LOG_INFO("Native motion (Vulkan): Finished Picture was idle for {} s, its pass is released",
                 (int) (kFpIdleMs / 1000.0));
        g_guideRunner->WaitIdle();
        g_guideRunner.reset();
    }
}

bool RunGameGuides(const DlssNr::FinishedVk::Guides& taken, uint64_t presentCount)
{
    g_source.SetGameGuides(&taken);
    native::FrameInput input;
    const auto acquired = g_source.Acquire(input);
    g_source.SetGameGuides(nullptr);

    if (acquired != native::AcquireStatus::Ready || !input.hasGameGuides)
    {
        // Not shared (the status names why: a format NR cannot take, a device without the interop): the picture is left
        // as the game made it, and its present gets its semaphore all the same
        if (!g_source.Error().empty())
            DlssNr::FinishedPictureNote(g_source.Error().c_str());

        g_source.FinishPresent();
        DlssNr::NativeInputSkipped();
        return false;
    }

    ID3D12Device* device = g_source.Device();

    if (g_guideRunner == nullptr || g_guideRunner->Device() != device)
    {
        // The old runner's device is gone, or another one is held now: its last frame may still run
        if (g_guideRunner != nullptr)
            g_guideRunner->WaitIdle();

        g_guideRunner = std::make_unique<native::GuideRunner>();

        if (!g_guideRunner->Init(device))
        {
            LOG_ERROR("Native motion (Vulkan): Finished Picture could not make its D3D12 command list: {}",
                      g_guideRunner->Error());
            DlssNr::FinishedPictureNote("Finished Picture could not start on this device (a D3D12 command list).");
            g_guideRunner.reset();
            g_source.FinishPresent();
            return false;
        }
    }

    // MotionSource=optical: the flow measured on this picture with the game's depth, in a list on the same queue just
    // before the guide runner's, which then takes it in place of the game's motion. Without guides this present (the
    // first frame after a reset has no previous picture yet) the game's motion for this one; the flow's history goes
    // on from every present the producer took, and starts over after one it did not.
    DlssNr::FinishedGameFlow gameFlow;
    bool flowRan = false;

    // Not yet on the Vulkan frame generation bridge: the game's motion there (Optical F5Low's on the bridge needs a
    // game run first; the menu says so)
    if (native::NativeDriver::OpticalForNrWanted() && !g_bridgedPresent)
    {
        native::NativeDriver::GameGuideFlow flow;
        flowRan = g_driver.RunFlowOnGameGuides(g_source, input,
                                               DlssNr::OpticalMotion::FlowContinues(g_flowPresent, presentCount), flow);

        g_flowPresent = flow.submitted ? presentCount : 0;

        if (flowRan)
        {
            g_flowHeld[g_flowNext][0] = flow.motion;
            g_flowHeld[g_flowNext][1] = flow.mask;
            g_flowNext = (g_flowNext + 1) % kFlowHeld;
            gameFlow = { flow.motion, flow.mask, flow.reset };
        }
    }

    const auto apply = [&](ID3D12GraphicsCommandList* cmd, const native::FrameInput& in)
    {
        return DlssNr::ApplyFinishedGameGuides(
            g_source.Queue(), cmd, in.picture, in.game.depth, in.game.motion, in.game.frame, ToDxgiSpace(in.colorSpace),
            in.pictureState, native::PresentEpoch(native::Api::Vulkan, 0, presentCount), flowRan ? &gameFlow : nullptr);
    };

    native::FrameOutput output;
    const auto result = g_guideRunner->Run(g_source.Queue(), input, apply, output);
    g_source.Return(input, output);

    if (result.stoppedAt != nullptr)
    {
        static uint32_t stopped = 0;

        if (stopped++ < 8)
            LOG_WARN("Native motion (Vulkan): Finished Picture stopped at \"{}\" (HRESULT 0x{:X}), {} frames so far",
                     result.stoppedAt, (unsigned) result.stoppedHr, stopped);

        DlssNr::NativeInputSkipped();
    }

    return result.ran;
}

} // namespace

namespace NativeMotionVk
{

void OnPresent(VkQueue queue, VkPresentInfoKHR* present, VkDevice device, VkPhysicalDevice physical)
{
    // Finished Picture's capture ring: recordings the game never submitted, and everything once its DLSS calls stop
    DlssNr::FinishedVk::OnPresent(State::Instance().vulkanPresentCount.load(std::memory_order_relaxed));

    // A dxvk game presents its D3D frames through here as well; those belong to the D3D drivers, unless the
    // experimental DlssNrNativeDxvkVulkan key asks this driver to read dxvk's own Vulkan calls instead
    // (NativeDriverDx11.cpp::OnPresent stands aside in that case).
    if (VkPresentBridge::DxvkGame() && !VkPresentBridge::DxvkThroughVulkan())
        return;

    // Whenever the D3D11 bridge (with_dx12/dx11_with_dx12_sc.h, NativeMotionDx11::OnFGPresent) owns the frame, this
    // driver stays out of its way, the invariant NativeDriverDx11.h describes ("only one of the two drivers' OnPresent is
    // ever fed real work"). With DlssNrNativeDxvkVulkan on it is never made for a dxvk game: that game's frame generation
    // is the Vulkan present bridge, as for a native Vulkan game (hooks/DxgiFactory_Hooks.cpp).
    if (State::Instance().swapchainInteropApi == SwapchainInteropApi::Dx11wDx12)
        return;

    if (present == nullptr || present->swapchainCount != 1 || queue == VK_NULL_HANDLE || device == VK_NULL_HANDLE ||
        physical == VK_NULL_HANDLE)
        return;

    std::unique_lock lock(g_runMutex, std::try_to_lock);

    if (!lock.owns_lock())
        return;

    // NR on the D3D12 pass (Finished Picture, Optical F5Low's NR) is what CurrentModelResolutionPercent reports
    native::LogFpsAfterChange(g_fps, false, NativeMotionVk::NrOnlyRunning());

    // The depth finder closes the frame first (whether or not the producer runs, as on D3D12), so the frame source
    // hands over this frame's copy.
    uint32_t width = 0, height = 0;

    if (native::VkFrameSource::SwapchainExtent(present->pSwapchains[0], &width, &height))
        GenericDepthVk::OnPresent(device, width, height);

    // With the Vulkan present bridge up the game presents on a hidden window and this is the only place its picture goes on
    // to the D3D12 swapchain: every present is handled, producer or not.
    const bool bridged = VkPresentBridge::Active(present->pSwapchains[0]);
    g_source.SetBridged(bridged);
    g_bridgedPresent = bridged;

    // Finished Picture, while the game calls its own DLSS: its guides, not Optical F5Low's motion. Not with FSR FG or
    // DLSS-G output on the Vulkan swapchain (said in the status line), and no present is touched until a capture is
    // ready. On the frame generation bridge every output takes NR's picture: the bridge copies it to frame
    // generation's swapchain after NR wrote it.
    const uint64_t presentCount = State::Instance().vulkanPresentCount.load(std::memory_order_relaxed);
    g_source.TrimGuides(presentCount);
    const auto& cfg = *Config::Instance();
    const bool fpOn = cfg.DlssNrFinishedPicture.value_or_default() && cfg.DlssNrEnabled.value_or_default() &&
                      !VkPresentBridge::DxvkGame();
    const bool fpWanted = fpOn && DlssNr::FinishedVk::Recent(presentCount);
    g_fpWanted.store(fpWanted, std::memory_order_relaxed);

    LetGoWhenIdle(presentCount);

    // Whether this present can take a capture at all: not with FSR FG or DLSS-G on the Vulkan swapchain, not the moment
    // NR at the game's upscaler call on the bridge stopped (its list may still run), and only a picture NR
    // can read (the shared formats, and the colour spaces VkFrameSource maps: sRGB, HDR10 and scRGB; HLG, Display P3
    // and the rest would be decoded as SDR). Said in the status line, and the capture records nothing meanwhile.
    std::string blocked;

    if (fpOn)
    {
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkColorSpaceKHR space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        VkFormat sharedFormat = VK_FORMAT_UNDEFINED;
        DXGI_FORMAT dxgiFormat = DXGI_FORMAT_UNKNOWN;

        if (bridged &&
            DlssNr::FinishedVkRules::OtherPlacementSettling(Util::MillisecondsNow(), DlssNr::UpscalerSeamUsedMs()))
            blocked = "Switching NR Pass at: Finished Picture starts in a moment.";
        else if (const auto fgBlock = DlssNr::FinishedVkRules::BlockedOnPresent(
                     bridged, OptiFrameGenerationOn(), State::Instance().activeFgOutput == FGOutput::F5Low,
                     GameDlssgGenerates(presentCount));
                 fgBlock != DlssNr::FinishedVkRules::FgBlock::None)
            blocked = DlssNr::FinishedVkRules::FgBlockText(fgBlock);
        else if (native::VkFrameSource::SwapchainFormat(present->pSwapchains[0], &format, &space))
        {
            if (!native::VkSharedPictureFormat(format, &dxgiFormat, &sharedFormat))
                blocked = "This screen colour format is not supported (Vulkan " +
                          DlssNr::FinishedVk::FormatName(format) + ").";
            else if (!DlssNr::FinishedVkRules::ColourSpaceTaken(space))
                blocked =
                    "This screen colour space is not supported (Vulkan " + DlssNr::FinishedVk::SpaceName(space) + ").";
        }
    }

    DlssNr::FinishedVk::SetUsable(blocked.empty());
    DlssNr::FinishedVk::Guides taken;
    bool guides = false;

    if (fpWanted)
    {
        if (!blocked.empty())
            DlssNr::FinishedPictureNote(blocked.c_str());
        else
        {
            const auto took = width == 0 ? DlssNr::FinishedVk::TakeResult::None
                                         : DlssNr::FinishedVk::Take(device, queue, presentCount, width, height, taken);

            if (took == DlssNr::FinishedVk::TakeResult::Taken)
            {
                guides = true;
                g_fpActiveMs = Util::MillisecondsNow();
            }
            else
            {
                // Nothing of the game's to use at this present (not submitted yet, still rendering on another queue,
                // another output size, an unreadable guide): the picture goes as it is, with the reason as the status
                const std::string why = DlssNr::FinishedVk::Refusal();
                DlssNr::FinishedPictureNote(why.empty() ? "Waiting for the game's depth and motion." : why.c_str());
                g_fpRan.store(false, std::memory_order_relaxed);
                DlssNr::NativeInputSkipped();
                // No `return`: Optical F5Low's own work on this present (if it is on) goes on, as when nothing is
                // wanted
            }
        }
    }

    if (!guides)
        g_fpRan.store(false, std::memory_order_relaxed);

    const bool producing = !guides && g_driver.Enabled() && !g_driver.Failed();

    if (guides)
    {
        g_frameGenerationMode = false;
    }
    else if (!bridged)
    {
        if (!producing)
            return;

        // "NR + frame generation" presents through OptiScaler's frame generation, which is D3D12's: on a
        // Vulkan swapchain made without the bridge the mode stands aside until the game makes a new one (its present is
        // told the swapchain is out of date, hooks/Vulkan_Hooks.cpp).
        g_frameGenerationMode = Config::Instance()->DlssNrNativeUpscaler.value_or_default();

        if (g_frameGenerationMode)
            return;
    }
    else
    {
        g_frameGenerationMode = false;
    }

    g_source.SetPresent(device, physical, queue, present->pSwapchains[0], present->pImageIndices[0],
                        present->pWaitSemaphores, present->waitSemaphoreCount);

    if (guides)
    {
        const bool ran = RunGameGuides(taken, presentCount);
        g_fpRan.store(ran, std::memory_order_relaxed);

        if (ran && bridged)
            DlssNr::NoteFinishedPresentRan();
    }
    else if (producing)
    {
        g_driver.RunFrame(g_source, g_ui.TakeRequest(), g_ui.View());
    }
    else
    {
        native::FrameInput unused;
        g_source.Acquire(unused);
    }

    if (bridged)
    {
        // The producer did not run (or the game calls an upscaler): the present still needs its semaphore.
        g_source.FinishPresent();

        const uint64_t done = g_source.NextFenceValue();
        const auto producerDone = g_source.BridgedProducerDone();

        bool signalled = VkPresentBridge::CopyToOutput(g_source.BridgedPicture(), g_source.BridgedFence(),
                                                       g_source.BridgedCopied(), producerDone.fence, producerDone.value,
                                                       done);

        // The copy to the output failed and nothing was queued for `done`: the producer may still be reading the shared
        // picture, and the next copy in must wait for it all the same
        if (!signalled)
            signalled = g_source.HandBackBridged(done);

        // Only a value that will be signalled: the next copy in waits for it on the GPU
        if (signalled)
            g_source.NoteBridgeDone(done);
    }

    // Why a frame could not be handed over, once each time the reason changes.
    static std::string lastError;

    {
        std::lock_guard lock(g_refusalMutex);
        g_refusal = g_source.Refusal();
    }

    // A refused second device has its own line (once per device, VkFrameSource::EnsureDevices): its presents alternate with
    // the held device's, and would flip this one every frame
    const bool refused = !g_source.Refusal().empty() && g_source.Error() == g_source.Refusal();

    if (!refused && g_source.Error() != lastError)
    {
        lastError = g_source.Error();

        if (!lastError.empty())
            LOG_WARN("Native motion (Vulkan): {}", lastError);
    }

    if (!g_source.TookPresentWaits())
        return;

    g_presentWait = g_source.PresentWait();
    present->waitSemaphoreCount = g_presentWait != VK_NULL_HANDLE ? 1 : 0;
    present->pWaitSemaphores = g_presentWait != VK_NULL_HANDLE ? &g_presentWait : nullptr;
}

void AfterPresent(VkSwapchainKHR swapchain)
{
    if (VkPresentBridge::Active(swapchain))
        VkPresentBridge::PresentOutput();
}

bool AcquireBridgeDevice(VkPhysicalDevice physical, ID3D12Device** device, ID3D12CommandQueue** queue, std::string& why)
{
    if (!g_source.EnsureD3D12(physical, why))
        return false;

    g_source.PinD3D12(true);
    *device = g_source.Device12();
    *queue = g_source.Queue12();
    return true;
}

void ReleaseBridgeDevice()
{
    g_source.PinD3D12(false);
}

ID3D12Device* ShareBridgeDevice(VkPhysicalDevice physical, std::string& why)
{
    // The game's render thread (its upscaler feature being made) while the present thread may be in OnPresent
    std::lock_guard lock(g_runMutex);

    if (!g_source.EnsureD3D12(physical, why))
        return nullptr;

    ID3D12Device* device = g_source.Device12();
    device->AddRef();
    return device;
}

void OnDeviceDestroyed(VkDevice device)
{
    std::lock_guard lock(g_runMutex);

    // The runner's last frame may still read the shared images the frame source is about to release (made again on the
    // next frame it runs for, when this was another device's destruction)
    if (g_guideRunner != nullptr)
    {
        g_guideRunner->WaitIdle();
        g_guideRunner.reset();
    }

    // Its lists are done (waited for above): the flow it read can go
    ReleaseFlowHeld();
    g_source.OnDeviceDestroyed(device);
    DlssNr::FinishedVk::OnDeviceDestroyed(device);

    // A refusal for that device is over; the menu would otherwise keep it until the next present gets this far
    std::lock_guard refusalLock(g_refusalMutex);
    g_refusal = g_source.Refusal();
}

void DrawStatus()
{
    // The bridge was turned off because its D3D12 swapchain could not present (VkPresentBridge::PresentOutput)
    if (const std::string given = VkPresentBridge::FailureReason(); !given.empty())
    {
        ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.35f, 1.0f),
                           "Frame generation stopped: %s. The game was asked to show its pictures on its own window "
                           "again. Restart the game to try frame generation again.",
                           given.c_str());
        return;
    }

    // Under the status, not instead of it: Optical F5Low still runs on the first device. Only while it is on: a refusal
    // copied before it was switched off would otherwise stay.
    std::string refusal;
    {
        std::lock_guard lock(g_refusalMutex);
        refusal = g_refusal;
    }

    if (g_fpWanted.load(std::memory_order_relaxed))
    {
        // Finished Picture from the game's own guides: what NR says about the picture is the status
        const std::string status = DlssNr::FinishedPictureStatus();
        ImGui::TextDisabled("%s", status.empty() ? "Waiting for a finished picture." : status.c_str());

        // MotionSource=optical, and the flow could not start: NR keeps the game's motion, the line says why
        if (native::NativeDriver::OpticalForNrWanted() && g_driver.Failed())
            g_driver.DrawStatus();
    }
    else if (g_frameGenerationMode)
    {
        ImGui::TextDisabled("Waiting for the game to make a new swapchain for frame generation (it was told to). If "
                            "nothing changes, switch the game's window mode or resolution once. OptiFG (Upscaler) and "
                            "an output must be set when the game starts.");
    }
    else if (g_driver.GetStatus() == native::NativeDriver::Status::OpticalForGame)
    {
        // The flow ran beside the game's DLSS (MotionSource=optical), and Finished Picture takes no capture now:
        // nothing runs until the game's DLSS calls come back
        ImGui::TextDisabled("Optical F5Low motion for Neural Rendering waits for the game's DLSS (with Finished "
                            "Picture on).");
    }
    else
    {
        g_driver.DrawStatus();
    }

    if (!refusal.empty() && g_driver.Enabled())
        ImGui::TextColored(ImVec4(0.9f, 0.6f, 0.25f, 1.0f), "%s", refusal.c_str());
}

bool FinishedPictureRan() { return g_fpRan.load(std::memory_order_relaxed); }

bool NrOnlyRunning() { return g_driver.NrOnlyRunning() || g_fpRan.load(std::memory_order_relaxed); }

void DrawAdvancedUi()
{
    g_driver.DrawFlowTuning();

    g_ui.DrawAdvanced(g_driver, FlowTexture,
                      VulkanMenu() ? nullptr
                                   : "The debug view's picture is not shown while frame generation draws the menu.");

    if (VulkanMenu() && DebugViewOn() && !g_preview.Error().empty())
        ImGui::TextDisabled("%s", g_preview.Error().c_str());

    if (!Config::Instance()->DlssNrNativeDebugView.value_or_default() ||
        g_driver.GetStatus() != native::NativeDriver::Status::Running)
        return;

    ImGui::TextDisabled("Running (%llu frames). Trust: %s (%llu cuts seen).", (unsigned long long) g_driver.Frame(),
                        g_driver.TrustRecent() ? "running" : "waiting for the motion estimate",
                        (unsigned long long) g_driver.Cuts());
}

bool ExpandedPreviewVisible() { return g_ui.Expanded(); }

void DrawExpandedPreview() { g_ui.DrawExpanded(g_driver, FlowTexture, VulkanMenu()); }

bool DebugViewOn()
{
    return Config::Instance()->DlssNrNativeMotion.value_or_default() &&
           Config::Instance()->DlssNrNativeDebugView.value_or_default();
}

void BeginDebugFrame(VkDevice device, VkPhysicalDevice physical, uint32_t family, uint32_t slot)
{
    g_preview.BeginFrame(device, physical, family, slot, ImGui_ImplVulkan_AddTexture, ImGui_ImplVulkan_RemoveTexture);
}

void RecordDebugTransfers(VkCommandBuffer commands) { g_preview.RecordTransfers(commands); }

VkSemaphore DebugWaitSemaphore() { return g_preview.WaitSemaphore(); }

uint64_t DebugWaitValue() { return g_preview.WaitValue(); }

void EndDebugFrame(bool submitted) { g_preview.EndFrame(submitted); }

void ReleaseDebugViews(bool backendUp) { g_preview.Reset(backendUp); }

} // namespace NativeMotionVk
