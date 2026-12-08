#include "pch.h"

#include "NativeDriver.h"
#include "VirtualUpscalerDriver.h"

#include <Config.h>
#include <dlssnr/DlssNrFeature_Dx12.h>
#include <dlssnr/DlssNr_NativeMode.h>
#include <dlssnr/DlssNr_OpticalMotion.h>
#include <framegen/FGOutput.h>
#include <framegen/OpticalMotionFg_Dx12.h>
#include <framegen/xefg/XeFG_ShownRate.h>
#include <native/FpsLog.h>
#include <shaders/fakehdr/FakeHdr_Dx12.h>

#include "GpuMarker.h"

#include <imgui/imgui.h>
#include "../i18n/OptiI18n.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace native
{

namespace
{
constexpr float kPreviewMaxSpeed = 24.0f; // pixels per frame that show as full brightness
} // namespace

// Only runs at exit (the drivers are statics): the look's pass is leaked, not torn down under the loader lock
NativeDriver::~NativeDriver() { _fakeHdr.release(); }

NativeDriver::NativeDriver(const char* tag, const char* readyNote, bool opticalForGame)
    : _tag(tag), _readyNote(readyNote), _opticalForGame(opticalForGame)
{
}

void NativeDriver::ReleaseVirtualUpscaler()
{
    if (_virtualUpscaler != nullptr)
        _virtualUpscaler->Release();
}

void NativeDriver::PauseVirtualUpscaler()
{
    if (_virtualUpscaler != nullptr)
        _virtualUpscaler->Pause();
}

bool NativeDriver::MotionUsed()
{
    auto* cfg = Config::Instance();
    return DlssNrNativeMode::MotionUsed(
        { cfg->DlssNrNativeUpscaler.value_or_default(), cfg->DlssNrNativeInput.value_or_default(),
          cfg->DlssNrEnabled.value_or_default(), cfg->DlssNrFinishedPicture.value_or_default(),
          cfg->DlssNrNativeDebugView.value_or_default() });
}

bool NativeDriver::OpticalForNrWanted()
{
    auto* cfg = Config::Instance();
    return DlssNr::OpticalMotion::Wanted(
        { cfg->DlssNrMotionSourceOptical.value_or_default(), cfg->DlssNrEnabled.value_or_default(),
          cfg->DlssNrFinishedPicture.value_or_default(),
          cfg->DlssNrRunBeforeSr.value_or_default() || cfg->DlssNrDeferredDlss.value_or_default() });
}

bool NativeDriver::OpticalForFgWanted() { return FGOpticalMotion::Wanted(); }

bool NativeDriver::OpticalForGameWanted() { return OpticalForNrWanted() || OpticalForFgWanted(); }

// Who takes the flow beside the game's upscaler, for the log and the status line
static const char* OpticalUsers()
{
    const bool nr = NativeDriver::OpticalForNrWanted(), fg = NativeDriver::OpticalForFgWanted();
    return nr && fg ? "Neural Rendering and frame generation" : fg ? "frame generation" : "Neural Rendering";
}

bool NativeDriver::Enabled()
{
    if (!Config::Instance()->DlssNrNativeMotion.value_or_default() && !(_opticalForGame && OpticalForGameWanted()))
    {
        ReleaseVirtualUpscaler();
        _status = Status::Off;
        return false;
    }

    return true;
}

void NativeDriver::PauseForNativeFg()
{
    if (_status == Status::PausedForNativeFg)
        return;
    if (_producer)
        _producer->Reset();
    PauseVirtualUpscaler();
    _nativeRan = false;
    _status = Status::PausedForNativeFg;
}

void NativeDriver::LogDiagnostics()
{
    if (_diagPresents % 300 != 0)
        return;

    LOG_INFO("{} frames: of {} presents, picture ready {}, waiting for the game's upscaler {}, "
             "submitted {}, flow valid {} (matched with depth {}), trust mask ran {}, native input applied {}, scene "
             "cuts {}, virtual upscaler {}",
             _tag, _diagPresents, _diagReady, _diagWaiting, _diagSubmitted, _diagFlowValid, _diagDepth, _diagTrust,
             _diagNative, _cuts, _virtualUpscaler != nullptr && _virtualUpscaler->Active() ? "active" : "not active");

    if (_producer != nullptr && _producer->GpuStats().Frames() > 0)
        LOG_INFO("{}: {}{}{}{}", _tag, _producer->GpuStats().Report(),
                 _opticalRan
                     ? (_opticalDepth ? " (motion only, with the game's depth, for " : " (motion only, no depth, for ")
                     : "",
                 _opticalRan ? OpticalUsers() : "", _opticalRan ? " beside the game's upscaler)" : "");
}

NativeDriver::RunResult NativeDriver::RunFrame(IFrameSource& source, bool flowPreview, int flowPreviewView)
{
    RunResult out;

    // Nothing reads the motion this frame (NR only with Neural Rendering or Finished Picture off, the motion-only
    // keys): none of it runs. The frame source still does its per-present part (Skip: the Vulkan bridge copies the
    // picture in, held back buffers are let go), the motion history is dropped once, so it starts clean when something
    // wants it, and the hold on a game upscaler starts over. Optical F5Low's own modes need NativeMotion on;
    // MotionSource=optical (this adapter's, beside the game's upscaler) is a user of its own.
    const bool optical = _opticalForGame && OpticalForGameWanted();
    const bool nativeModes = Config::Instance()->DlssNrNativeMotion.value_or_default() && MotionUsed();

    if (!nativeModes && !optical)
    {
        source.Skip();

        if (_opticalRan)
        {
            _opticalRan = false;
            DlssNr::ClearOpticalMotion();
            FGOpticalMotion::Clear();
        }

        if (_status != Status::Idle)
        {
            LOG_INFO("{}: idle, nothing uses the motion (no Neural Rendering on the picture, no frame generation feed, "
                     "no debug pictures)",
                     _tag);

            if (_producer)
                _producer->Reset();
        }

        _takeover.Update(false, Util::MillisecondsNow());
        ReleaseVirtualUpscaler();
        DlssNr::NativeInputSkipped();
        _nativeRan = false;
        _status = Status::Idle;
        return out;
    }

    if (_status == Status::Idle)
        _status = Status::Off;

    // FG has stopped. Do not keep the FG pause label while waiting for a new native frame.
    if (_status == Status::PausedForNativeFg)
        _status = Status::Off;

    FrameInput input;
    const auto acquired = source.Acquire(input);

    // MotionSource=optical beside the game's upscaler: the picture, no depth, the flow only (Finished Picture takes it)
    const bool forGame = acquired == AcquireStatus::ReadyForGameUpscaler;

    // Back to the game's motion, or the game no longer calls its upscaler: the flow's history is that picture's
    if (_opticalRan && !forGame)
    {
        _opticalRan = false;
        DlssNr::ClearOpticalMotion();
        FGOpticalMotion::Clear();

        if (_producer)
            _producer->Reset();
    }

    ++_diagPresents;
    _diagReady += acquired == AcquireStatus::Ready || forGame ? 1 : 0;
    _diagWaiting += acquired == AcquireStatus::WaitingForUpscaler ? 1 : 0;

    const bool gameTookOver =
        _takeover.Update(acquired == AcquireStatus::WaitingForUpscaler || forGame, Util::MillisecondsNow());

    if (acquired == AcquireStatus::WaitingForUpscaler)
    {
        // The game's own upscaler call: ours pauses, and goes (with frame generation's context, as a game's feature
        // would) only once the game's calls have run for a while. A menu or cutscene that calls it for a moment would
        // otherwise cost a rebuild and a gap in frame generation each time (VirtualUpscalerHold.h).
        if (gameTookOver)
            ReleaseVirtualUpscaler();
        else
            PauseVirtualUpscaler();

        _status = Status::Waiting;

        if (_producer)
            _producer->Reset();

        LogDiagnostics();
        return out;
    }

    // Only MotionSource=optical let this present through and the game makes no upscaler call: Optical F5Low's own
    // modes are off, so nothing runs and the picture is left alone.
    if (acquired == AcquireStatus::Ready && !nativeModes)
    {
        source.Return(input, FrameOutput {});
        ReleaseVirtualUpscaler();
        DlssNr::NativeInputSkipped();
        _nativeRan = false;
        _status = Status::OpticalNoGameUpscaler;
        LogDiagnostics();
        return out;
    }

    if (acquired != AcquireStatus::Ready && !forGame)
    {
        LogDiagnostics();
        return out;
    }

    // The game's upscaler runs: ours pauses, and goes once the game's calls have run for a while, as when standing
    // aside
    if (forGame)
    {
        if (gameTookOver)
            ReleaseVirtualUpscaler();
        else
            PauseVirtualUpscaler();
    }

    if (!EnsureProducer(source.Device()))
    {
        source.Return(input, FrameOutput {});
        return out;
    }

    // Presents the picture to an upscaler backend as a synthetic call instead of running DLSS-NR on it. Takes priority
    // when both are on. Under a D3D11 game's frame generation swap chain (Dx11wDx12SC) it runs from OnFGPresent instead
    // of the menu's present.
    const bool useVirtualUpscaler = !forGame && Config::Instance()->DlssNrNativeUpscaler.value_or_default();

    if (useVirtualUpscaler && _virtualUpscaler == nullptr)
        _virtualUpscaler = new VirtualUpscalerDriver();
    else if (!useVirtualUpscaler && !forGame)
        ReleaseVirtualUpscaler();

    NativeProducer::Options options;
    options.apply = !forGame && (useVirtualUpscaler || Config::Instance()->DlssNrNativeInput.value_or_default());
    options.guidesOnly = forGame;

    // The look on the finished picture, whichever consumer runs on it. The virtual upscaler's backend usually does not
    // evaluate the picture (VirtualUpscalerMode.h) and would take PQ for display values, so its own pass is off
    // (FakeHdrHostedOutside). MotionSource=optical (guides only) leaves the look to the game's upscaler call.
    if (options.apply)
        options.fakeHdr = [this](ID3D12GraphicsCommandList* list, ID3D12Resource* picture,
                                 D3D12_RESOURCE_STATES pictureState, ColorSpace space)
        { return ApplyFakeHdr(list, picture, pictureState, space); };
    options.flowPreview = flowPreview;
    options.previewMaxSpeed = kPreviewMaxSpeed;
    options.previewView = flowPreviewView;

    // The depth alignment changes what the estimate runs on; the depth view's look is the view's alone.
    auto* config = Config::Instance();
    // A value the ini cannot give as a number is no alignment (a NaN would also never compare equal, and reset the
    // trust mask every frame).
    const auto finite = [](float value, float none) { return std::isfinite(value) ? value : none; };
    options.depthTransform[0] = finite(config->DlssNrNativeDepthScaleX.value_or_default(), 1.0f);
    options.depthTransform[1] = finite(config->DlssNrNativeDepthScaleY.value_or_default(), 1.0f);
    options.depthTransform[2] = finite(config->DlssNrNativeDepthOffsetX.value_or_default(), 0.0f);
    options.depthTransform[3] = finite(config->DlssNrNativeDepthOffsetY.value_or_default(), 0.0f);
    // MotionSource=optical: the game's own depth from its upscaler call (the Finished Picture pass's copy), so the flow
    // and the trust mask see where a character ends. Without it, the pixels on either side of an outline take the other
    // side's motion, and the error grows with the motion per frame (tests/nr_flow_genres_gpu.cpp speed=2.5: the
    // background a player uncovers 29.8 px off without depth, 6.1 with). The menu's alignment is for the depth finder's
    // buffer; the call's subrect places this one.
    if (forGame)
    {
        options.gameDepth = true;
        DlssNr::OpticalGameDepth gameDepth;

        if (DlssNr::GameDepthForOpticalMotion(source.Queue(), input.width, input.height, gameDepth))
        {
            _gameDepthHeld[_gameDepthNext].Attach(gameDepth.depth);
            _gameDepthNext = (_gameDepthNext + 1) % kGameDepthHeld;

            input.depth[0] = gameDepth.depth;
            input.depthCount = 1;
            input.depthView = gameDepth.view;
            input.depthWidth = gameDepth.rect.allocationWidth;
            input.depthHeight = gameDepth.rect.allocationHeight;
            input.depthReversed = gameDepth.reversed;
            input.depthState = D3D12_RESOURCE_STATE_COPY_DEST;
            DlssNr::OpticalMotion::DepthTransformForRect(gameDepth.rect, input.width, input.height,
                                                         options.depthTransform);
        }
        else
        {
            options.depthTransform[0] = options.depthTransform[1] = 1.0f;
            options.depthTransform[2] = options.depthTransform[3] = 0.0f;
        }

        if (input.depthCount > 0 && !_opticalDepth)
            LOG_INFO(
                "{}: the flow beside the game's upscaler now uses the game's depth ({}x{}, subrect {}x{} at {},{})",
                _tag, input.depthWidth, input.depthHeight, gameDepth.rect.width, gameDepth.rect.height,
                gameDepth.rect.x, gameDepth.rect.y);
        else if (input.depthCount == 0 && _opticalDepth)
            LOG_INFO(
                "{}: the flow beside the game's upscaler runs without depth (no depth from the game's call on this "
                "queue)",
                _tag);

        _opticalDepth = input.depthCount > 0;
    }

    ApplyDepthLook();

    const auto apply = [this, &source, useVirtualUpscaler](ID3D12GraphicsCommandList* cmd, const NativeFrame& frame)
    {
        _pictureHdr10.store(frame.space == ColorSpace::Pq, std::memory_order_relaxed);

        const DXGI_COLOR_SPACE_TYPE type = frame.space == ColorSpace::ScRgb ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
                                           : frame.space == ColorSpace::Pq  ? DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
                                                                            : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
        const uint64_t epoch =
            PresentEpoch(source.GetApi(), State::Instance().frameCount,
                         State::Instance().vulkanPresentCount.load(std::memory_order_relaxed));

        // The virtual upscaler runs NR on the picture itself while its backend only feeds frame generation, so it takes
        // what NR Only mode takes: the queue, the colour space and the epoch.
        if (useVirtualUpscaler)
            return _virtualUpscaler->Run(cmd, frame, source.Queue(), type, epoch);

        return DlssNr::ApplyNativeInput(source.Queue(), cmd, frame.color, frame.depth, frame.motion,
                                        frame.historyDistrust, frame.depthReversed, frame.reset, type, frame.pictureState,
                                        epoch);
    };

    FrameOutput output;
    const auto result = _producer->Run(source.Queue(), input, options, apply, output);

    if (const std::string warning = _producer->Flow()->TakeWarning(); !warning.empty())
        LOG_WARN("{}: {}", _tag, warning);
    source.Return(input, output);

    // The flow for this present's Finished Picture pass, which runs after this list on the same queue and takes it
    // only for this present (DlssNr_OpticalMotion.h). The guides stay the producer's; the pass holds them while read.
    if (forGame)
    {
        _opticalRan = true;

        const uint64_t epoch = PresentEpoch(source.GetApi(), State::Instance().frameCount,
                                            State::Instance().vulkanPresentCount.load(std::memory_order_relaxed));

        // Frame generation takes the same guides at this present (framegen/OpticalMotionFg_Dx12.h), when its own
        // setting asks for them
        if (result.submitted && result.guidesBuilt)
        {
            DlssNr::PublishOpticalMotion(source.Queue(), input.picture, _producer->Trust()->GuideMotion(),
                                         _producer->Trust()->Mask(), input.width, input.height, epoch,
                                         result.guidesReset);
            FGOpticalMotion::Publish(source.Queue(), input.picture, _producer->Trust()->GuideMotion(), input.width,
                                     input.height, epoch, result.guidesReset);
        }
        else
        {
            DlssNr::ClearOpticalMotion();
            FGOpticalMotion::Clear();
        }
    }

    // Nothing ran on native input this frame (no NR mode, or the producer was not ready): NR's history must not reach across
    if (!result.nativeRan)
        DlssNr::NativeInputSkipped();

    if (result.stoppedAt != nullptr)
    {
        ++_stopped;

        if (_stopped == 1 || _stopped == 100 || _stopped % 1000 == 0)
            LOG_WARN("{}: the producer stopped at \"{}\" (HRESULT 0x{:X}, device removed reason 0x{:X}), "
                     "{} frames so far",
                     _tag, result.stoppedAt, (unsigned) result.stoppedHr, (unsigned) result.deviceRemoved, _stopped);
    }

    _diagFlowValid += result.flowValid ? 1 : 0;
    _diagDepth += result.flowValid && _producer->Flow() != nullptr && _producer->Flow()->UsedDepth() ? 1 : 0;
    _diagTrust += result.trustRan ? 1 : 0;
    _diagNative += result.nativeRan ? 1 : 0;
    _diagSubmitted += result.submitted ? 1 : 0;

    LogDiagnostics();

    _nativeRan = result.nativeRan;

    if (result.trustRan)
        _trustFrame = _frame;

    if (result.flowValid)
    {
        // How often the depth finder has a copy for the mask: the log shows it every 600 frames.
        ++_seen;
        _ran += result.trustRan ? 1 : 0;

        if (_seen == 600)
        {
            LOG_INFO("{}: the trust mask ran in {} of {} frames", _tag, _ran, _seen);
            _seen = _ran = 0;
        }
    }

    if (result.queueChanged && _queueChanges++ < 8)
        LOG_INFO("{}: the game's queue changed (frame generation's game queue came or went, often at a screen "
                 "change); {} (logged the first 8 times)",
                 _tag,
                 result.submitted ? "the last frame's work was done, this one ran"
                                  : "this frame is skipped until the last one's work is done");

    if (result.sceneCut)
    {
        ++_cuts;
        LOG_INFO("{}: scene cut seen ({:.0f}% of the picture distrusted), histories reset", _tag,
                 result.distrustedShare * 100.0f);
    }

    if (result.submitted)
    {
        ++_frame;
        _status = forGame ? Status::OpticalForGame : Status::Running;
    }

    out.ran = true;
    out.submitted = result.submitted;
    return out;
}

bool NativeDriver::EnsureProducer(ID3D12Device* device)
{
    if (_producer != nullptr && _producer->Device() == device)
        return true;

    auto fresh = std::make_unique<NativeProducer>();

    const double initStart = Util::MillisecondsNow();

    if (!fresh->Init(device))
    {
        _failure = fresh->Error();
        _status = Status::Failed;
        LOG_ERROR("{}: {}", _tag, _failure);
        return false;
    }

    // The upscaler backend belongs to the old device too.
    if (_virtualUpscaler != nullptr)
    {
        delete _virtualUpscaler;
        _virtualUpscaler = nullptr;
    }

    // The look's pass does as well
    _fakeHdr.reset();

    _producer = std::move(fresh);
    ApplyMotionProfile();
    LOG_INFO("{}: optical flow and trust mask ready{} (in {:.1f} ms, on the present thread)", _tag, _readyNote,
             Util::MillisecondsNow() - initStart);
    return true;
}

void NativeDriver::ApplyDepthLook()
{
    auto* config = Config::Instance();
    auto& look = _producer->Flow()->DebugTuning();
    look.depthLinearize = config->DlssNrNativeDepthLinearize.value_or_default();
    look.depthMultiplier = config->DlssNrNativeDepthMultiplier.value_or_default();
    look.depthFarPlane = config->DlssNrNativeDepthFarPlane.value_or_default();
}

// The look on the finished native picture (Fake HDR), on the producer's list, right after the picture is back
// in the state the game expects and before the consumer runs on it. The game's picture can be read but not
// written as a UAV, so the look is rendered into our own buffer and copied back; the picture is left in
// `pictureState`.
bool NativeDriver::ApplyFakeHdr(ID3D12GraphicsCommandList* list, ID3D12Resource* picture,
                                D3D12_RESOURCE_STATES pictureState, ColorSpace space)
{
    if (_producer == nullptr || !Config::Instance()->FakeHdrEnabled.value_or_default() || picture == nullptr)
        return false;

    // The picture's colour space decides the branch (FakeHdr_Common.h): scRGB is the linear one (1.0 = 80 nits)
    // and takes the display-space look at its own white; PQ is not linear and has no white point to decode it
    // against on this path, so the look is skipped on it (the menu says so). The native picture has no game
    // exposure to read, so the white stays 1.0 and the highlights above it are carried through unchanged.
    const auto lookSpace = space == ColorSpace::ScRgb ? FakeHdrColourSpace::ScRgb
                           : space == ColorSpace::Pq  ? FakeHdrColourSpace::Pq
                                                      : FakeHdrColourSpace::Srgb;

    if (!FakeHdrAppliesTo(lookSpace))
    {
        static bool saidPq = false;
        if (!std::exchange(saidPq, true))
            LOG_WARN("[FakeHDR] native F5Low: the picture is HDR10 (PQ), the look is skipped on it");
        return false;
    }

    if (_fakeHdr == nullptr)
        _fakeHdr = std::make_unique<FakeHdr_Dx12>("FakeHDR", _producer->Device());

    GpuMarkers::Mark(list, L"F5Low: Fake HDR");

    const auto transitionPicture = [&](D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
    {
        if (before == after)
            return;

        D3D12_RESOURCE_BARRIER b {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = picture;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = before;
        b.Transition.StateAfter = after;
        list->ResourceBarrier(1, &b);
    };

    bool created = _fakeHdr->CreateBufferResource(_producer->Device(), picture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    if (!created || !_fakeHdr->CanRender())
    {
        static bool said = false;
        if (!std::exchange(said, true))
            LOG_WARN("[FakeHDR] native F5Low: could not prepare the intermediate buffer, the look is turned off");

        // Not tried again every frame (a picture format that cannot be a UAV fails each time)
        Config::Instance()->FakeHdrEnabled.set_volatile_value(false);
        return false;
    }

    auto settings = ClampFakeHdrSettings(Config::Instance()->FakeHdrPower.value_or_default(),
                                         Config::Instance()->FakeHdrRadius1.value_or_default(),
                                         Config::Instance()->FakeHdrRadius2.value_or_default());
    settings.LinearInput = FakeHdrIsLinearInput(lookSpace);

    transitionPicture(pictureState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    const bool dispatched = _fakeHdr->Dispatch(list, picture, _fakeHdr->Buffer(), settings);

    if (dispatched)
    {
        _fakeHdr->SetBufferState(list, D3D12_RESOURCE_STATE_COPY_SOURCE);
        transitionPicture(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyResource(picture, _fakeHdr->Buffer());
        transitionPicture(D3D12_RESOURCE_STATE_COPY_DEST, pictureState);
        _fakeHdr->SetBufferState(list, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    else
    {
        Config::Instance()->FakeHdrEnabled.set_volatile_value(false);
        transitionPicture(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, pictureState);
    }

    return dispatched;
}

bool NativeDriver::RunFlowOnGameGuides(IFrameSource& source, const FrameInput& input, bool continues,
                                       GameGuideFlow& flow)
{
    flow = GameGuideFlow {};

    if (Failed() || !input.hasGameGuides || input.picture == nullptr || input.width == 0 || input.height == 0 ||
        !EnsureProducer(source.Device()))
        return false;

    // The producer's previous picture is not the present right before (the first flow, a present without one, the
    // flow ran for Optical F5Low's own modes in between): its histories start over, and so does NR's
    if (!continues)
        _producer->Reset();

    NativeProducer::Options options;
    options.guidesOnly = true;
    options.gameDepth = true;

    // The game's depth from the same call as the guides NR takes, placed by its subrect (dynamic resolution is the same
    // scene: no reset). The frame source's input is the guide runner's too, so the producer gets a copy with it.
    FrameInput flowInput = input;
    const auto& game = input.game.frame;
    DlssNr::OpticalMotion::DepthRect rect;

    if (input.game.depth != nullptr)
    {
        const auto desc = input.game.depth->GetDesc();
        rect = DlssNr::OpticalMotion::DepthRectForGameCall((uint32_t) desc.Width, desc.Height, game.depthBaseX,
                                                           game.depthBaseY, game.renderWidth, game.renderHeight);
        flowInput.depth[0] = input.game.depth;
        flowInput.depthCount = 1;
        flowInput.depthView = DXGI_FORMAT_R32_FLOAT;
        flowInput.depthWidth = rect.allocationWidth;
        flowInput.depthHeight = rect.allocationHeight;
        flowInput.depthReversed = game.depthInverted;
        flowInput.depthState = D3D12_RESOURCE_STATE_COMMON;
        DlssNr::OpticalMotion::DepthTransformForRect(rect, input.width, input.height, options.depthTransform);
    }

    const bool withDepth = flowInput.depthCount > 0;

    if (!_opticalRan || withDepth != _opticalDepth)
        LOG_INFO("{}: the flow for Neural Rendering runs beside the game's DLSS, {}", _tag,
                 withDepth ? std::format("with the game's depth ({}x{}, subrect {}x{} at {},{})", rect.allocationWidth,
                                         rect.allocationHeight, rect.width, rect.height, rect.x, rect.y)
                           : std::string("without depth (the game's call gave none)"));

    ApplyDepthLook();

    // Guides only: the consumer is the caller's Finished Picture list
    const auto noConsumer = [](ID3D12GraphicsCommandList*, const NativeFrame&) { return false; };
    FrameOutput output;
    const auto result = _producer->Run(source.Queue(), flowInput, options, noConsumer, output);

    _opticalRan = true;
    _opticalDepth = withDepth;
    ++_diagPresents;
    ++_diagReady;
    _diagFlowValid += result.flowValid ? 1 : 0;
    _diagDepth += result.flowValid && _producer->Flow() != nullptr && _producer->Flow()->UsedDepth() ? 1 : 0;
    _diagTrust += result.trustRan ? 1 : 0;
    _diagSubmitted += result.submitted ? 1 : 0;

    if (result.stoppedAt != nullptr && (++_stopped == 1 || _stopped == 100 || _stopped % 1000 == 0))
        LOG_WARN("{}: the producer stopped at \"{}\" (HRESULT 0x{:X}, device removed reason 0x{:X}), {} frames so far",
                 _tag, result.stoppedAt, (unsigned) result.stoppedHr, (unsigned) result.deviceRemoved, _stopped);

    if (result.sceneCut)
    {
        ++_cuts;
        LOG_INFO("{}: scene cut seen ({:.0f}% of the picture distrusted), histories reset", _tag,
                 result.distrustedShare * 100.0f);
    }

    LogDiagnostics();
    flow.submitted = result.submitted;

    if (!result.submitted || !result.guidesBuilt)
        return false;

    ++_frame;
    _status = Status::OpticalForGame;
    flow.motion = _producer->Trust()->GuideMotion();
    flow.mask = _producer->Trust()->Mask();
    flow.reset = result.guidesReset || !continues;
    return flow.motion != nullptr && flow.mask != nullptr;
}

namespace
{
const char* ModeName(DlssNrNativeMode::Shown shown)
{
    switch (shown)
    {
    case DlssNrNativeMode::Shown::NrOnly:
        return "NR only";
    case DlssNrNativeMode::Shown::NrAndFrameGeneration:
        return "NR + frame generation";
    case DlssNrNativeMode::Shown::MotionOnly:
        return "motion only";
    default:
        return "Off";
    }
}

const char* OutputName(FGOutput output)
{
    switch (output)
    {
    case FGOutput::FSRFG:
        return "FSR FG";
    case FGOutput::DLSSG:
        return "DLSS-G";
    case FGOutput::XeFG:
        return "XeFG";
    case FGOutput::F5Low:
        return "F5Low";
    case FGOutput::FlipMeter:
        return "Flip Meter";
    default:
        return "none";
    }
}
} // namespace

void LogFpsAfterChange(fpslog::Tracker& tracker, bool xefgShownCounted, bool modelPercentKnown)
{
    auto* config = Config::Instance();
    auto& state = State::Instance();
    const bool xefgApi = UsesXeFGApi(state.activeFgOutput);

    fpslog::Settings settings;
    settings.nr = config->DlssNrEnabled.value_or_default();
    settings.modelScale = config->DlssNrWorkingScale.value_or_default();
    settings.modelAuto = config->DlssNrModelResolutionAuto.value_or_default();
    settings.upscalerPass = config->DlssNrNativeUpscalerPass.value_or_default();
    settings.mode = ModeName(DlssNrNativeMode::FromKeys(
        { config->DlssNrNativeDepthFinder.value_or_default(), config->DlssNrNativeMotion.value_or_default(),
          config->DlssNrNativeInput.value_or_default(), config->DlssNrNativeUpscaler.value_or_default() }));
    settings.fgOutput = OutputName(state.activeFgOutput);
    settings.fgEnabled = state.activeFgOutput != FGOutput::NoFG && config->IsFGEnabled();
    // XeFG's API (XeFG, F5Low) takes the count asked for; FSR FG makes one frame; DLSS-G's count is its own
    settings.fgCount = xefgApi ? (uint32_t) (std::max) (config->FGXeFGInterpolationCount.value_or_default(), 1) + 1 : 2;
    settings.dynamicMfg = xefgApi && config->FGXeFGDynamicMFG.value_or_default();
    settings.capFps = config->FramerateLimit.value_or_default();

    // Read as the present hooks around it read it (wrapped_swapchain.cpp, FG_Hooks.cpp; the Vulkan FG output on a
    // Vulkan game)
    fpslog::Live live;
    auto* fg = state.CurrentFG();
    live.fgRunning = fg != nullptr && fg->IsActive() && !fg->IsPaused();
    live.fgMultiplier = live.fgRunning ? fg->GetInterpolatedFrameCount() + 1 : 1;

    if (xefgShownCounted && xefgApi && fg != nullptr)
        live.shownTotal = state.xefgShown.load(std::memory_order_relaxed) >> xefg::kShownPresentBits;

    live.shownMask = xefg::kShownFrameMask;
    live.modelPercent = settings.nr && modelPercentKnown ? DlssNr::CurrentModelResolutionPercent() : 0;

    if (auto line = tracker.OnPresent(Util::MillisecondsNow(), settings, live))
        LOG_INFO("{}", *line);
}

bool NativeDriver::NrOnlyRunning() const
{
    return _status == Status::Running && _nativeRan && !Config::Instance()->DlssNrNativeUpscaler.value_or_default();
}

void NativeDriver::DrawStatus()
{
    switch (_status)
    {
    case Status::Off:
        ImGui::TextDisabled("Waiting for the first frame.");
        return;
    case Status::Idle:
        ImGui::TextDisabled(
            "Idle: nothing uses the motion (no Neural Rendering on the picture, no frame generation feed), so none of "
            "it runs.");
        return;
    case Status::Waiting:
        ImGui::TextDisabled("Standing aside: the game is calling an upscaler.");
        return;
    case Status::PausedForNativeFg:
        ImGui::TextDisabled("Paused: native frame generation does not provide a native-input application picture.");
        return;
    case Status::Failed:
        ImGui::TextDisabled("Could not start: %s", _failure.c_str());
        return;
    case Status::OpticalForGame:
        ImGui::TextDisabled(OptiI18n::Text("Optical F5Low motion goes to %s, measured on the finished picture; the "
                                          "game's upscaler keeps running."),
                            OpticalUsers());
        return;
    case Status::OpticalNoGameUpscaler:
        ImGui::TextDisabled(OptiI18n::Text("Optical F5Low motion for %s waits for the game's upscaler (DLSS, FSR or "
                                          "XeSS on in the game)."),
                            OpticalUsers());
        return;
    case Status::Running:
        break;
    }

    if (Config::Instance()->DlssNrNativeUpscaler.value_or_default())
    {
        if (_nativeRan && _virtualUpscaler != nullptr && _virtualUpscaler->Active())
        {
            const char* backend = _virtualUpscaler->BackendName().c_str();

            if (_virtualUpscaler->NrInPlace())
                ImGui::TextDisabled("NR on the game's picture (no upscaler pass); %s gives frame generation its input.",
                                    backend);
            else if (_virtualUpscaler->BackendPass())
                ImGui::TextDisabled("%s is running as a stabiliser on this picture.", backend);
            else if (!Config::Instance()->DlssNrEnabled.value_or_default())
                ImGui::TextDisabled("NR is off; %s gives frame generation its input (no upscaler pass).", backend);
            else
            {
                // NR is on but did not run on this frame: say why, as NR Only mode does.
                const std::string reason = DlssNr::FinishedPictureStatus();
                ImGui::TextDisabled("NR is not running: %s",
                                    OptiI18n::Text(reason.empty() ? "waiting." : reason.c_str()));
            }
        }
        else if (_virtualUpscaler != nullptr && !_virtualUpscaler->Error().empty())
            ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.35f, 1.0f), "Upscaler for frame generation: %s",
                               _virtualUpscaler->Error().c_str());
        else
            ImGui::TextDisabled("Upscaler for frame generation: waiting for the motion estimate.");
    }
    else if (_nativeRan)
    {
        ImGui::TextDisabled(_pictureHdr10.load(std::memory_order_relaxed) ? "NR running on this picture (HDR10)."
                                                                          : "NR running on this picture.");
    }
    else
    {
        const std::string reason = DlssNr::FinishedPictureStatus();
        ImGui::TextDisabled("%s",
                            OptiI18n::Text(reason.empty() ? "NR: waiting for the motion estimate." : reason.c_str()));
    }
}

void NativeDriver::ApplyMotionProfile()
{
    if (!_producer)
        return;

    auto config = Config::Instance();
    const auto profile = config->DlssNrNativeMotionProfile.value_or_default();
    const std::string custom = config->DlssNrNativeMotionProfileCustom.value_or_default();
    native::motion::ApplyProfile(profile, custom, _producer->Flow()->Tuning(), _producer->Trust()->Tuning());
    ApplyMotionFill();
    LOG_INFO("{}: motion profile {}, fill {}", _tag, native::motion::ProfileIniText(profile),
             Config::Instance()->DlssNrNativeMotionFill.value_or_default() ? "on" : "off");
}

// [DlssNr] NativeMotionFill over whatever the profile set: the validity check with its fill and the camera model's
// vector for off-screen sources, on or off together. Not a profile knob, so it is the player's choice in every profile.
void NativeDriver::ApplyMotionFill()
{
    if (!_producer)
        return;

    const bool fill = Config::Instance()->DlssNrNativeMotionFill.value_or_default();
    auto& tune = _producer->Flow()->Tuning();
    tune.validityFill = fill;
    tune.offscreenModel = fill;
}

void NativeDriver::DrawFlowTuning()
{
    using native::motion::Profile;
    auto config = Config::Instance();

    // The profile can be picked before a mode runs: it is applied when the motion estimate starts. One not offered yet
    // (an ini naming it) runs as Default, and the combo says so.
    const Profile current = config->DlssNrNativeMotionProfile.value_or_default();
    const Profile shown = native::motion::ProfileOffered(current) ? current : Profile::Default;
    ImGui::SetNextItemWidth(220.0f);

    if (ImGui::BeginCombo("Motion profile##motionprofile", native::motion::ProfileMenuName(shown)))
    {
        for (const Profile profile : native::motion::kAllProfiles)
        {
            if (!native::motion::ProfileOffered(profile))
                continue;

            if (ImGui::Selectable(native::motion::ProfileMenuName(profile), profile == shown) && profile != current)
            {
                config->DlssNrNativeMotionProfile = profile;
                ApplyMotionProfile();
            }
        }

        ImGui::EndCombo();
    }

    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(OptiI18n::Text("Settings of the motion estimate for a kind of game. Default suits most games. "
                                "Moving a control under Flow tuning saves your values as Custom, kept for this game."));

    bool fill = config->DlssNrNativeMotionFill.value_or_default();

    if (ImGui::Checkbox("Fill motion that cannot be matched##motionfill", &fill))
    {
        config->DlssNrNativeMotionFill = fill;
        ApplyMotionFill();
    }

    if (ImGui::IsItemHovered())
    {
        // The off-screen part needs the camera model, which these flow settings can switch off (see
        // OpticalFlowDx12::Settings::cameraPrior)
        const bool noCameraModel =
            _producer && (!_producer->Flow()->Tuning().cameraPrior || !_producer->Flow()->Tuning().globalCandidate ||
                          _producer->Flow()->Tuning().smoothRadius <= 0);
        ImGui::SetTooltip("%s%s",
                          "What just came into view takes the camera's motion. In games without depth, motion "
                          "that fails a two-way check is also replaced (about 0.2 ms).",
                          noCameraModel ? "\nThe camera part needs the camera model, which is off with these Flow "
                                          "tuning settings: not running now."
                                        : "");
    }

    // The depth finder's size and the alignment: for a game whose depth is not found, or does not line up.
    if (ImGui::TreeNode("Depth selection and alignment##nativedepthalign"))
    {
        int size[2] = { (int) config->DlssNrNativeDepthWidth.value_or_default(),
                        (int) config->DlssNrNativeDepthHeight.value_or_default() };

        // Applied on Enter: every new size starts the pick over, which typing digit by digit would do four times.
        if (ImGui::InputInt2("Depth size (0 = automatic)##depthsize", size, ImGuiInputTextFlags_EnterReturnsTrue))
        {
            config->DlssNrNativeDepthWidth = (uint32_t) (std::max) (0, size[0]);
            config->DlssNrNativeDepthHeight = (uint32_t) (std::max) (0, size[1]);
        }

        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(OptiI18n::Text("Only a depth buffer of this size is picked (0 = any width or height). For a game "
                                    "whose scene depth is not found; pick the scene's, not a shadow map's."));

        float scale[2] = { config->DlssNrNativeDepthScaleX.value_or_default(),
                           config->DlssNrNativeDepthScaleY.value_or_default() };

        if (ImGui::DragFloat2("Depth scale X/Y##depthscale", scale, 0.001f, 0.01f, 10.0f, "%.4f"))
        {
            config->DlssNrNativeDepthScaleX = std::clamp(scale[0], 0.01f, 10.0f);
            config->DlssNrNativeDepthScaleY = std::clamp(scale[1], 0.01f, 10.0f);
        }

        float offset[2] = { config->DlssNrNativeDepthOffsetX.value_or_default(),
                            config->DlssNrNativeDepthOffsetY.value_or_default() };

        if (ImGui::DragFloat2("Depth offset X/Y (pixels)##depthoffset", offset, 1.0f, -10000.0f, 10000.0f, "%.1f"))
        {
            config->DlssNrNativeDepthOffsetX = std::clamp(offset[0], -10000.0f, 10000.0f);
            config->DlssNrNativeDepthOffsetY = std::clamp(offset[1], -10000.0f, 10000.0f);
        }

        if (ImGui::Button("Reset alignment##depthalignreset"))
        {
            config->DlssNrNativeDepthScaleX = 1.0f;
            config->DlssNrNativeDepthScaleY = 1.0f;
            config->DlssNrNativeDepthOffsetX = 0.0f;
            config->DlssNrNativeDepthOffsetY = 0.0f;
        }

        ImGui::TextWrapped(
            "The alignment moves the depth the motion estimate and Neural Rendering get (none at 1, 1, 0, 0; a "
            "positive X offset moves it right, a positive Y offset up). Check it in the \"Normals / depth\" view.");

        bool linearize = config->DlssNrNativeDepthLinearize.value_or_default();

        if (ImGui::Checkbox("Linearized depth in the view##depthlinear", &linearize))
            config->DlssNrNativeDepthLinearize = linearize;

        float multiplier = config->DlssNrNativeDepthMultiplier.value_or_default();

        if (ImGui::DragFloat("View multiplier##depthmultiply", &multiplier, 0.1f, 0.0f, 1000000.0f, "%.3f"))
            config->DlssNrNativeDepthMultiplier = (std::max) (0.0f, multiplier);

        float farPlane = config->DlssNrNativeDepthFarPlane.value_or_default();

        if (ImGui::DragFloat("View far plane##depthfar", &farPlane, 1.0f, 1.001f, 1000000.0f, "%.3f"))
            config->DlssNrNativeDepthFarPlane = (std::max) (1.001f, farPlane);

        ImGui::TextDisabled("The view settings change only the \"Normals / depth\" view, not the depth used.");
        ImGui::TreePop();
    }

    // Always shown and open on Optical F5Low's page; the settings live in the running motion estimate, so there is
    // nothing to tune until a mode runs.
    if (!ImGui::TreeNodeEx("Flow tuning (to compare, applies at once)##flowtuning", ImGuiTreeNodeFlags_DefaultOpen))
        return;

    if (!_producer)
    {
        ImGui::TextDisabled("Shown once a mode is running.");
        ImGui::TreePop();
        return;
    }

    auto& tune = _producer->Flow()->Tuning();
    auto& guides = _producer->Trust()->Tuning();
    // What the controls below start from, to tell when one of them moved
    const std::string before = native::motion::WriteKnobs(tune, guides);

    ImGui::SetNextItemWidth(160.0f);
    // AlwaysClamp: a typed value stays in the knob's range, so Custom reads back what ran
    constexpr ImGuiSliderFlags clampTyped = ImGuiSliderFlags_AlwaysClamp;
    ImGui::SliderInt("Smoothing radius (0 = off)##flowsmooth", &tune.smoothRadius, 0, 4, "%d", clampTyped);
    ImGui::SetNextItemWidth(160.0f);
    ImGui::SliderInt("Search radius##flowsearch", &tune.radius, 1, 3, "%d", clampTyped);
    ImGui::SetNextItemWidth(160.0f);
    ImGui::SliderInt("Coarse cells as candidates##flowcells", &tune.coarseCells, 1, 9, "%d", clampTyped);
    ImGui::Checkbox("Last frame's flow as a candidate##flowhistory", &tune.useHistory);
    ImGui::Checkbox("Match within a surface (uses depth)##flowdepth", &tune.depthMatching);

    ImGui::Checkbox("Sharp motion at outlines (uses depth)##flowguidesurface", &guides.guideSurface);

    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(OptiI18n::Text("Each pixel at the outline of a character or object takes its own surface's motion, "
                                "not a blend with what's behind it. Frame generation draws fewer see-through edges."));
    ImGui::Checkbox("Background motion behind moving things (uses depth)##flowuncover", &guides.uncoverBackground);

    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(OptiI18n::Text("Background that comes out from behind a character (on a camera turn, or as it "
                                "walks) moves with the background, instead of a guess. Frame generation smears less "
                                "behind it."));
    ImGui::Checkbox("Match within what looks alike##flowlook", &tune.lookWeights);

    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(OptiI18n::Text("Matches motion only against neighbours of similar brightness, so a moving edge "
                                "doesn't drag its motion onto what's beside it."));
    ImGui::Checkbox("Camera motion where the picture is flat##flowglobal", &tune.globalCandidate);

    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(OptiI18n::Text("Gives flat areas (walls, sky) the whole picture's motion. Off: they get none."));
    ImGui::SetNextItemWidth(160.0f);
    ImGui::SliderInt("Frames unchanged before it counts as still (0 = off)##flowstill", &tune.stillFrames, 0, 60, "%d",
                     clampTyped);

    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(OptiI18n::Text("After this many unchanged frames, an area (a HUD panel) stays still while the "
                                "picture pans. Higher: waits longer. 0: off."));
    ImGui::SetNextItemWidth(160.0f);
    ImGui::SliderFloat("Still: largest change allowed##flowstilleps", &tune.stillEpsilon, 0.0005f, 0.05f, "%.4f",
                       ImGuiSliderFlags_Logarithmic | clampTyped);
    ImGui::SetNextItemWidth(160.0f);
    ImGui::SliderFloat("Still: what the camera must win by##flowstillmargin", &tune.stillMargin, 0.0f, 0.2f, "%.3f",
                       clampTyped);
    ImGui::Checkbox("Cheaper sub-pixel refinement##flowinverse", &tune.inverseRefinement);

    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(OptiI18n::Text("Faster motion refinement; less exact on thin lines and grain."));
    ImGui::Checkbox("Perceptual luma (HDR and SDR)##flowluma", &tune.perceptualLuma);

    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(OptiI18n::Text("Matches motion on perceived lightness, so dark detail counts like bright (HDR and "
                                "SDR). Off: the older method."));
    bool preferStill = tune.zeroMargin > 0.0f;

    if (ImGui::Checkbox("Prefer no motion in flat ground (experimental)##flowzero", &preferStill))
        tune.zeroMargin = preferStill ? 0.001f : 0.0f;

    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(OptiI18n::Text("Keeps flat areas still when no motion fits almost as well. Holds HUD panels still, "
                                "but plain walls may not follow the camera. Off by default."));
    ImGui::Checkbox("Find a hard cut on its own frame##flowscene", &tune.sceneCutDetector);

    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(OptiI18n::Text("Detects camera cuts on the frame they happen, so old motion isn't trusted across "
                                "them. Fades and exposure changes don't count."));
    ImGui::SetNextItemWidth(160.0f);
    ImGui::SliderFloat("Confidence knee##flowknee", &tune.confidenceKnee, 0.0005f, 0.05f, "%.4f",
                       ImGuiSliderFlags_Logarithmic);

    if (ImGui::Button("Close to the earlier build##flowold"))
    {
        tune.smoothRadius = 0;
        tune.radius = 2;
        tune.coarseCells = 1;
        tune.useHistory = false;
    }

    ImGui::SameLine();

    if (ImGui::Button("Defaults##flowdefaults"))
    {
        native::motion::ApplyProfile(Profile::Default, {}, tune, guides);
        ApplyMotionFill();
    }

    // A control moved: the values are the Custom profile now (saved with the ini), or Default again when they are its
    // values
    if (const std::string after = native::motion::WriteKnobs(tune, guides); after != before)
    {
        OpticalFlowDx12::Settings flowDefaults;
        TrustMaskDx12::Settings trustDefaults;
        const bool isDefault = after == native::motion::WriteKnobs(flowDefaults, trustDefaults);
        config->DlssNrNativeMotionProfile = isDefault ? Profile::Default : Profile::Custom;

        if (!isDefault)
            config->DlssNrNativeMotionProfileCustom = after;
    }

    ImGui::TreePop();
}

void NativeDriver::DrawTrustViewCombo()
{
    if (!_producer)
        return;

    static const char* kViews[] = {
        "Final mask", "Depth check",        "Revealed-surface check", "Flow consistency check",
        "Luma check", "Outside the picture"
    };
    int view = _producer->Trust()->Tuning().debugView;

    ImGui::SetNextItemWidth(220.0f);

    if (ImGui::Combo("Show##trustview", &view, kViews, IM_ARRAYSIZE(kViews)))
        _producer->Trust()->Tuning().debugView = view;
}

} // namespace native
