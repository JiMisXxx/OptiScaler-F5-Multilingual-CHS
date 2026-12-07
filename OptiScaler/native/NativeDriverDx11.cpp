#include "pch.h"

#include "NativeDriverDx11.h"

#include <native/DebugPreviewDx11.h>
#include <native/Dx11FrameSource.h>
#include <native/FlowDiagnosticUi.h>
#include <native/GuideRunner.h>
#include <native/NativeDriver.h>
#include <native/VkPresentBridge.h>

#include <Config.h>
#include <State.h>
#include <misc/IdentifyGpu.h>
#include <dlssnr/DlssNr_ExposureScan_Dx11.h>
#include <dlssnr/DlssNrFeature_Dx12.h>
#include <with_dx12/with_dx12.h>
#include <resource_tracking/GenericDepth_Dx11.h>

#include <imgui/imgui.h>

#include <cstring>
#include <memory>

// The D3D11 counterpart of native/NativeDriverDx12.cpp: the same shared frame step (native::NativeDriver), a different
// adapter (native::Dx11FrameSource, the shared-texture transport). The debug view is a D3D12 texture; the D3D11 menu
// (ImGui_ImplDX11) shows a shared copy of it (native/DebugPreviewDx11.h). RunFrame and the menu run on the present
// thread, one after the other (menu/menu_overlay_dx.cpp's RenderImGui_DX11), so they need no lock. Under frame
// generation's D3D12 swap chain the menu draws with D3D12 on another device: no picture there.

namespace
{

native::NativeDriver g_driver("Native motion (D3D11)",
                              ", on a private D3D12 device paired with the game's D3D11 device");
native::Dx11FrameSource g_source;
native::FlowDiagnosticUi g_ui;
native::DebugPreviewDx11 g_preview;

// The debug view's picture for the D3D11 menu, or 0 (the menu draws with another API, or the copy could not be made).
ImTextureID FlowTexture(ID3D12Resource* texture)
{
    const char* renderer = ImGui::GetIO().BackendRendererName;

    if (renderer == nullptr || std::strcmp(renderer, "imgui_impl_dx11") != 0)
        return 0;

    return (ImTextureID) g_preview.Export(g_source.Queue(), texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
}

// Shared by OnPresent and OnFGPresent; the depth finder's frame close is the caller's job (see the two entry points
// below), since only one of them needs to do it. Returns the D3D12 picture the producer ended up with this frame, or
// null when nothing ran.
ID3D12Resource* RunFrame(IDXGISwapChain* swapChain, ID3D11Device* device, bool copyBack)
{
    if (!g_driver.Enabled())
        return nullptr;

    if (swapChain == nullptr || device == nullptr || g_driver.Failed())
        return nullptr;

    g_source.SetPresent(swapChain, device, copyBack);

    // While Dx11wDx12SC has replaced the game's swap chain for frame generation this runs from OnFGPresent only, and the
    // bridge copies the result into frame generation's back buffer.
    return g_driver.RunFrame(g_source, g_ui.TakeRequest(), g_ui.View()).submitted ? g_source.ProcessedPicture()
                                                                                  : nullptr;
}

// Finished Picture on a game that calls its own upscaler (dlssnr/DlssNr_FinishedDx11Rules.h): the frame is made from
// the guides the game gave that call, copied at it, by a D3D12 list of its own (native/GuideRunner.h) on the paired
// queue.
std::unique_ptr<native::GuideRunner> g_guideRunner;

DXGI_COLOR_SPACE_TYPE ToDxgiSpace(native::ColorSpace space)
{
    return space == native::ColorSpace::ScRgb ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
           : space == native::ColorSpace::Pq  ? DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
                                              : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
}

// The round trip, for the log: CPU time from the capture to this present, and of this present's own work (copy in,
// recording, sending, copy back), averaged
struct RoundTrip
{
    double ageMs = 0.0;
    double workMs = 0.0;
    uint32_t frames = 0;
} g_roundTrip;

void NoteRoundTrip(double ageMs, double workMs)
{
    g_roundTrip.ageMs += ageMs;
    g_roundTrip.workMs += workMs;

    if (++g_roundTrip.frames < 300)
        return;

    LOG_INFO("Native motion (D3D11): Finished Picture with the game's guides, over {} presents: {:.2f} ms from the "
             "upscaler call to the present, {:.2f} ms of present work (CPU)",
             g_roundTrip.frames, g_roundTrip.ageMs / g_roundTrip.frames, g_roundTrip.workMs / g_roundTrip.frames);
    g_roundTrip = {};
}

// When Finished Picture last ran from the game's guides, or another NR user of the same pass was on
double g_fpActiveMs = 0.0;
constexpr double kFpIdleMs = 10000.0; // as the other NR paths: ten seconds off, and the pass goes

// Finished Picture has not run for kFpIdleMs (NR off, another placement, the game stopped calling its DLSS): its D3D12
// list object and the model and surfaces on the paired device go, the way a switched-off NR lets go (the Vulkan twin is
// NativeDriverVk.cpp LetGoWhenIdle). Never while Optical F5Low's NR or the virtual upscaler can use the same pass.
void LetGoWhenIdle(uint64_t presentCount)
{
    const auto& cfg = *Config::Instance();
    const double nowMs = Util::MillisecondsNow();

    // On a D3D11 game with DLSS on 12 the pass is the same one NR uses at the game's DLSS call (before or after SR):
    // releasing it while that placement ran threw the running model away every frame and made a new one (AC
    // 2026-11-30: NR on and off, 6 GB of models, low fps). So that placement counts while it really ran recently, not
    // by the settings: NR off, or a native D3D11 upscaler that never reaches the D3D12 call, still lets go.
    const double seamUsedMs = DlssNr::UpscalerSeamUsedMs();
    const bool seamRecent = seamUsedMs > 0.0 && nowMs - seamUsedMs < kFpIdleMs;
    const bool otherNrUser = seamRecent || native::NativeDriver::MotionUsed() ||
                             cfg.DlssNrNativeUpscaler.value_or_default() || g_driver.NrOnlyRunning();

    if (otherNrUser)
        g_fpActiveMs = nowMs;

    if (g_guideRunner == nullptr || otherNrUser || nowMs - g_fpActiveMs < kFpIdleMs)
        return;

    ID3D12CommandQueue* queue = g_source.Queue();

    if (queue == nullptr || g_guideRunner->Device() != g_source.Device())
    {
        g_guideRunner->WaitIdle();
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
        LOG_INFO("Native motion (D3D11): Finished Picture was idle for {} s, its pass is released",
                 (int) (kFpIdleMs / 1000.0));
        g_guideRunner->WaitIdle();
        g_guideRunner.reset();
    }
}

// One present from the game's guides: the copy in, NR on the D3D12 side, the copy back. True when this present was
// handled here; false when there is nothing of the game's for it (Finished Picture off, no recent upscaler call, the
// capture of this picture not made): then Optical F5Low's own work goes on as before (it stands aside for the game's
// upscaler by itself).
// `copyBack` false: under OptiScaler's frame generation (Dx11wDx12SC), nothing goes back to D3D11; `processed` gets the
// D3D12 picture NR wrote, for the bridge to copy into frame generation's back buffer (null when NR did not run).
bool RunGameGuides(IDXGISwapChain* swapChain, ID3D11Device* device, bool copyBack = true,
                   ID3D12Resource** processed = nullptr)
{
    if (processed != nullptr)
        *processed = nullptr;

    const auto& cfg = *Config::Instance();

    if (!cfg.DlssNrFinishedPicture.value_or_default() || !cfg.DlssNrEnabled.value_or_default())
        return false;

    const uint64_t present = State::Instance().frameCount;

    if (!DlssNr::FinishedDx11Recent(present))
        return false;

    // The queue the captures went to and the frame source works on (both WithDx12's)
    ID3D12CommandQueue* queue = WithDx12::GetD3D12CommandQueue();
    DlssNr::FinishedDx11Guides taken;

    if (queue == nullptr || !DlssNr::TakeFinishedDx11(queue, present, taken))
    {
        // Not captured for this picture (the ring was busy, the call was skipped): the picture goes as the game made
        // it. No CPU wait for one.
        DlssNr::NativeInputSkipped();
        return false;
    }

    const double startMs = Util::MillisecondsNow();
    g_fpActiveMs = startMs;
    const native::GameGuides guides { taken.depth, taken.motion, taken.frame };

    g_source.SetPresent(swapChain, device, copyBack);
    g_source.SetGameGuides(&guides);
    native::FrameInput input;
    const auto acquired = g_source.Acquire(input);
    g_source.SetGameGuides(nullptr);

    if (acquired != native::AcquireStatus::Ready || !input.hasGameGuides || g_source.Queue() != queue)
    {
        if (!g_source.Error().empty())
            DlssNr::FinishedPictureNote(g_source.Error().c_str());

        g_source.Skip();
        DlssNr::FinishedDx11Used(queue);
        DlssNr::NativeInputSkipped();
        return true;
    }

    ID3D12Device* device12 = g_source.Device();

    if (g_guideRunner == nullptr || g_guideRunner->Device() != device12)
    {
        // The old runner's device is gone, or another one is held now: its last frame may still run
        if (g_guideRunner != nullptr)
            g_guideRunner->WaitIdle();

        g_guideRunner = std::make_unique<native::GuideRunner>();

        if (!g_guideRunner->Init(device12))
        {
            LOG_ERROR("Native motion (D3D11): Finished Picture could not make its D3D12 command list: {}",
                      g_guideRunner->Error());
            DlssNr::FinishedPictureNote("Finished Picture could not start on this device (a D3D12 command list).");
            g_guideRunner.reset();
            g_source.Skip();
            DlssNr::FinishedDx11Used(queue);
            return true;
        }
    }

    const auto apply = [&](ID3D12GraphicsCommandList* cmd, const native::FrameInput& in)
    {
        return DlssNr::ApplyFinishedGameGuides(queue, cmd, in.picture, in.game.depth, in.game.motion, in.game.frame,
                                               ToDxgiSpace(in.colorSpace), in.pictureState,
                                               native::PresentEpoch(native::Api::D3D11, present, 0));
    };

    native::FrameOutput output;
    const auto result = g_guideRunner->Run(queue, input, apply, output);
    g_source.Return(input, output);
    DlssNr::FinishedDx11Used(queue);

    if (result.stoppedAt != nullptr)
    {
        static uint32_t stopped = 0;

        if (stopped++ < 8)
            LOG_WARN("Native motion (D3D11): Finished Picture stopped at \"{}\" (HRESULT 0x{:X}), {} frames so far",
                     result.stoppedAt, (unsigned) result.stoppedHr, stopped);

        DlssNr::NativeInputSkipped();
    }
    else
    {
        NoteRoundTrip(taken.ageMs, Util::MillisecondsNow() - startMs);

        // Only a picture NR wrote: otherwise the bridge's own raw copy stays, no second copy of the same frame
        if (processed != nullptr && result.submitted && result.ran)
            *processed = g_source.ProcessedPicture();
    }

    return true;
}

} // namespace

namespace NativeMotionDx11
{

void OnPresent(IDXGISwapChain* swapChain, ID3D11Device* device)
{
    // DlssNrNativeDxvkVulkan: on a dxvk game this driver's shared-texture bridge stands aside for the Vulkan one
    // (NativeDriverVk.cpp), which reads dxvk's own Vulkan calls instead. OnFGPresent needs no such check: with the key on
    // a dxvk game never gets Dx11wDx12SC (hooks/DxgiFactory_Hooks.cpp); its frame generation is the Vulkan present bridge.
    if (VkPresentBridge::DxvkThroughVulkan())
        return;

    // Under Dx11wDx12SC the frame is OnFGPresent's. Frame generation's own presents still reach the overlay, which
    // calls here: a second run in the same frame fed NR and frame generation twice per frame (GTA V, 2026-10-21: half
    // the frame rate, the native step's inputs alternating between two pictures, a scene cut every few frames,
    // blinking).
    if (State::Instance().swapchainInteropApi == SwapchainInteropApi::Dx11wDx12)
        return;

    // Only from the thread that runs the pass (with frame generation: OnFGPresent)
    LetGoWhenIdle(State::Instance().frameCount);

    // Finished Picture while the game calls its own upscaler (frame generation off: Dx11wDx12SC stood aside above)
    if (RunGameGuides(swapChain, device))
        return;

    RunFrame(swapChain, device, true);
}

ID3D12Resource* OnFGPresent(IDXGISwapChain* real, ID3D11Device* device)
{
    // The one call site that closes the D3D11 depth finder's frame on this path; MenuOverlayDx::Present, which frame
    // generation's present still reaches, skips its own close under Dx11wDx12SC so this frame is not closed twice.
    GenericDepthDx11::OnPresent(real);
    DlssNr::ExposureScanDx11::OnPresent(real);
    LetGoWhenIdle(State::Instance().frameCount);

    // Finished Picture while the game calls its own upscaler: NR on the game's picture with its guides, before frame
    // generation takes it (as on native D3D12). Handled but not run (nothing captured for this picture, a failed step):
    // the raw copy the bridge made stays.
    ID3D12Resource* processed = nullptr;

    if (RunGameGuides(real, device, false, &processed))
        return processed;

    // The bridge copies the D3D12 result into frame generation's back buffer itself: no copy back to D3D11
    return RunFrame(real, device, false);
}

void DrawStatus() { g_driver.DrawStatus(); }

bool NrOnlyRunning() { return g_driver.NrOnlyRunning(); }

void DrawAdvancedUi()
{
    g_driver.DrawFlowTuning();

    const bool dx11Menu = ImGui::GetIO().BackendRendererName != nullptr &&
                          std::strcmp(ImGui::GetIO().BackendRendererName, "imgui_impl_dx11") == 0;
    g_ui.DrawAdvanced(g_driver, FlowTexture,
                      dx11Menu ? nullptr
                               : "The debug view's picture is not shown while frame generation draws the menu.");

    if (dx11Menu && Config::Instance()->DlssNrNativeDebugView.value_or_default() && !g_preview.Error().empty())
        ImGui::TextDisabled("%s", g_preview.Error().c_str());

    if (!Config::Instance()->DlssNrNativeDebugView.value_or_default() ||
        g_driver.GetStatus() != native::NativeDriver::Status::Running)
        return;

    ImGui::TextDisabled("Running (%llu frames). Trust: %s (%llu cuts seen).", (unsigned long long) g_driver.Frame(),
                        g_driver.TrustRecent() ? "running" : "waiting for the motion estimate",
                        (unsigned long long) g_driver.Cuts());
}

bool ExpandedPreviewVisible() { return g_ui.Expanded(); }

void DrawExpandedPreview()
{
    const char* renderer = ImGui::GetIO().BackendRendererName;
    g_ui.DrawExpanded(g_driver, FlowTexture, renderer != nullptr && std::strcmp(renderer, "imgui_impl_dx11") == 0);
}

void BeginDebugFrame(ID3D11Device* device) { g_preview.BeginFrame(device); }

void EndDebugFrame() { g_preview.EndFrame(); }

void ReleaseDebugViews() { g_preview.Reset(); }

} // namespace NativeMotionDx11
