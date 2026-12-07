#pragma once

// The game-side half of the native input producer that D3D12 and D3D11 share: one frame step on a native::IFrameSource,
// and the menu's status and tuning that go with it.
//
// A driver per API (native/NativeDriverDx12.cpp, native/NativeDriverDx11.cpp) owns an adapter (Dx12FrameSource,
// Dx11FrameSource) and one NativeDriver, and keeps only what is its API's: when the step runs (the frame generation
// hooks, the threads), the depth finder's frame close, the menu's pictures. Everything else lives here: the [DlssNr]
// gate, Acquire, the producer made again when its device changes, the virtual upscaler's life, the consumer (DLSS-NR or
// the virtual upscaler), the bookkeeping, the log lines and the status line.

#include "FrameContract.h"
#include "NativeProducer.h"
#include "VirtualUpscalerHold.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include <wrl/client.h>

// shaders/fakehdr's pass is a global-scope class (like Shader_Dx12); the driver only holds it
class FakeHdr_Dx12;

namespace native
{

namespace fpslog
{
class Tracker;
}

// The frame rate after each change of a setting that moves it, for the log (native/FpsLog.h): one game present of a
// D3D12 or native Vulkan game (never a generated frame), under the caller's run mutex. Compared: what the player set;
// in the line: what runs now. `xefgShownCounted`: State::xefgShown counts this API's shown frames (D3D12's frame
// generation present hook); otherwise the shown rate is "?" while frame generation runs. `modelPercentKnown`: NR ran
// on the D3D12 pass, whose applied model resolution CurrentModelResolutionPercent gives.
void LogFpsAfterChange(fpslog::Tracker& tracker, bool xefgShownCounted, bool modelPercentKnown);

class VirtualUpscalerDriver;

class NativeDriver
{
  public:
    enum class Status
    {
        Off,
        Idle,              // nothing uses the motion this frame (DlssNrNativeMode::MotionUsed): none of it runs
        Waiting,           // the game calls an upscaler
        PausedForNativeFg, // lower display buffers may contain generated frames
        Failed,
        Running,
        OpticalForGame, // MotionSource=optical: the flow goes to the Finished Picture pass, the game's upscaler runs
        OpticalNoGameUpscaler // MotionSource=optical alone, and the game makes no upscaler call: nothing runs
    };

    struct RunResult
    {
        bool ran = false;       // the producer was run (and the source's frame given back)
        bool submitted = false; // its work was recorded and sent: the source's picture is the result
    };

    // `tag` starts every log line ("Native motion", "Native motion (D3D11)"); `readyNote` is added to the line that
    // says the producer is ready. `opticalForGame`: the adapter can run the flow for MotionSource=optical while the
    // game calls its own upscaler (Dx12FrameSource's AcquireStatus::ReadyForGameUpscaler; D3D12 only).
    // Out of line, with the destructor: the members hold forward-declared types (FakeHdr_Dx12).
    NativeDriver(const char* tag, const char* readyNote, bool opticalForGame = false);

    // Not copyable, and the virtual upscaler is never destroyed here (see _virtualUpscaler).
    NativeDriver(const NativeDriver&) = delete;
    NativeDriver& operator=(const NativeDriver&) = delete;
    ~NativeDriver();

    // Whether the Fake HDR look belongs to the native producer's picture this frame: only when the producer's
    // consumer presents it (apply) and no virtual upscaler will run the upscaler pipeline's own pass on the
    // upscaled output. MotionSource=optical (guides only) and the virtual upscaler leave the look to the
    // upscaler's pipeline (tests/fakehdr_rules_smoke.cpp).
    static bool FakeHdrOnProducerPicture(bool apply, bool virtualUpscaler) { return apply && !virtualUpscaler; }

    // The first thing a present does: false while [DlssNr] NativeMotion is off and MotionSource=optical does not want
    // the flow (the virtual upscaler is released and the status goes back to Off).
    bool Enabled();

    // Whether the flow runs beside the game's upscaler: for Neural Rendering ([DlssNr] MotionSource=optical at the
    // Finished Picture with the model on the finished picture, DlssNr::OpticalMotion::Wanted), for frame generation
    // ([FrameGen] MotionSource=optical, FGOpticalMotion::Wanted), or either.
    static bool OpticalForNrWanted();
    static bool OpticalForFgWanted();
    static bool OpticalForGameWanted();

    // Whether anything reads the motion this frame (DlssNrNativeMode::MotionUsed on the config): without, RunFrame runs
    // none of it (Status::Idle).
    static bool MotionUsed();

    // Break native flow/NR history before standing aside for the game's native DLSS-G.
    void PauseForNativeFg();

    // Once the producer could not start nothing more is tried (the status line says why).
    bool Failed() const { return _status == Status::Failed; }

    // One frame: Acquire on `source` (its SetPresent is done), the producer, Return. `flowPreview` asks the producer
    // for the debug view the menu shows, `flowPreviewView` which (native/FlowDebugViews.h).
    RunResult RunFrame(IFrameSource& source, bool flowPreview, int flowPreviewView = 0);

    // [DlssNr] MotionSource=optical on a native Vulkan game at the Finished Picture (native/NativeDriverVk.cpp): the
    // adapter already acquired `input` with the game's guides (hasGameGuides; the depth, when there is one, R32_FLOAT
    // at the game's allocation resting in COMMON). Measures the flow on input.picture with that depth, on
    // source.Queue(), guides only, in a list sent before the caller's own Finished Picture list on the same queue; no
    // Acquire, no Return, the picture is left as it came. `continues`: the last call was for the present right before
    // (DlssNr::OpticalMotion::FlowContinues); otherwise the producer starts over. True with `flow` set when this
    // present's guides were built and sent; they stay the producer's (the caller holds them while its list reads them).
    struct GameGuideFlow
    {
        ID3D12Resource* motion = nullptr; // TrustMaskDx12::GuideMotion(), NON_PIXEL_SHADER_RESOURCE
        ID3D12Resource* mask = nullptr;   // TrustMaskDx12::Mask()
        bool reset = false;               // the flow does not continue the last frame's
        // The producer's list for this present was sent, so its previous picture is now this one: the next present
        // continues from it, also on the first frame after a reset, which builds no guides yet (no flow without a
        // previous picture)
        bool submitted = false;
    };
    bool RunFlowOnGameGuides(IFrameSource& source, const FrameInput& input, bool continues, GameGuideFlow& flow);

    // ImGui: one line for the mode in effect (waiting/failed, NR or the stabiliser on this picture, or why not).
    void DrawStatus();

    // ImGui: the motion profile and the optical flow's tuning (shown once a producer is made). Applies at once; moving a
    // tuning control saves the values as the Custom profile.
    void DrawFlowTuning();

    // ImGui: which one of the trust mask's checks to look at (the mask picture shows it).
    void DrawTrustViewCombo();

    // NR ran on the finished picture in the last frame (not the virtual upscaler): the menu header says so.
    bool NrOnlyRunning() const;

    // For the API drivers' menu pictures and status text.
    NativeProducer* Producer() { return _producer.get(); }
    Status GetStatus() const { return _status; }
    uint64_t Frame() const { return _frame; }
    uint64_t Cuts() const { return _cuts; }
    // The mask ran within the last 30 frames. A frame can have no mask (no motion estimate yet); the picture then keeps
    // the last one rather than going black.
    bool TrustRecent() const { return _trustFrame != 0 && _frame - _trustFrame < 30; }

  private:
    // Sets the producer's flow and trust settings from [DlssNr] NativeMotionProfile (and its Custom list)
    void ApplyMotionProfile();
    void ApplyMotionFill();
    // A producer on `device` (made, or made again for another device). False when it could not start: the status is
    // Failed with the reason.
    bool EnsureProducer(ID3D12Device* device);
    // The depth view's look settings ([DlssNr] NativeDepthLinearize, ...), on the producer's flow
    void ApplyDepthLook();
    // The look on the finished native picture (Fake HDR), on the producer's list, after the picture is back in
    // `pictureState` and before the consumer runs on it. Left in `pictureState`.
    bool ApplyFakeHdr(ID3D12GraphicsCommandList* list, ID3D12Resource* picture, D3D12_RESOURCE_STATES pictureState,
                      ColorSpace space);
    void ReleaseVirtualUpscaler();
    void PauseVirtualUpscaler();
    void LogDiagnostics();

    const char* _tag;
    const char* _readyNote;
    const bool _opticalForGame;
    bool _opticalRan = false;   // the last frame measured the flow for the game's upscaler (MotionSource=optical)
    bool _opticalDepth = false; // ... and with the game's own depth (for the log line)

    // The game's depth copies handed to the producer (MotionSource=optical), held until its list has run: one is let go
    // kGameDepthHeld hand-overs later, past the producer's ring (NativeProducer::kRing), which has waited for that
    // list.
    static constexpr uint32_t kGameDepthHeld = 4;
    Microsoft::WRL::ComPtr<ID3D12Resource> _gameDepthHeld[kGameDepthHeld];
    uint32_t _gameDepthNext = 0;

    std::unique_ptr<NativeProducer> _producer;

    // The look's pass (shaders/fakehdr/FakeHdr_Dx12), made on first use on the producer's device, and let go when
    // that device changes (EnsureProducer)
    std::unique_ptr<FakeHdr_Dx12> _fakeHdr;

    // Made on first use and never destroyed at exit: its destructor would tear down an upscaler backend under the
    // loader lock. Deleted only when the producer's device changes.
    VirtualUpscalerDriver* _virtualUpscaler = nullptr;
    hold::Takeover _takeover; // how long the game's own upscaler calls have run (VirtualUpscalerHold.h)

    uint64_t _frame = 0;      // frames the producer submitted
    bool _nativeRan = false;  // DLSS-NR or the virtual upscaler ran on native input in the last frame
    std::atomic<bool> _pictureHdr10 { false }; // the last picture handed to NR was HDR10 (read by the menu thread)
    uint64_t _trustFrame = 0; // the last frame the trust mask was recorded in
    uint64_t _cuts = 0;       // scene cuts the mask reported
    uint32_t _queueChanges = 0; // producer lists that went to another queue than the last (logged the first few)
    Status _status = Status::Off;
    std::string _failure;

    // A line every 300 presents says where the frames go, so a "waiting for the motion estimate" that never ends can be
    // told apart: no picture (Acquire not ready), flow never valid, trust mask not running, or the backend not
    // applying. Of the frames with a valid flow, how many were matched with depth (the depth finder settled on exactly
    // one depth buffer and depth matching is on): the edges-without-depth work only matters in the rest.
    uint64_t _diagPresents = 0, _diagReady = 0, _diagWaiting = 0, _diagFlowValid = 0, _diagDepth = 0, _diagTrust = 0,
             _diagNative = 0, _diagSubmitted = 0;
    uint64_t _stopped = 0; // frames the producer gave up on
    uint64_t _seen = 0,
             _ran = 0; // frames with a valid flow, and those the trust mask ran in: the log shows it every 600
};

} // namespace native
