#include "pch.h"

#include "Dx11FrameSource.h"

#include <Util.h>
#include <dlssnr/DlssNrFeature_Dx12.h>
#include <resource_tracking/GenericDepth_Dx11.h>
#include <output/SdrToHdr_ProxyBase.h>
#include <with_dx12/with_dx12.h>

namespace native
{

namespace
{
ColorSpace ToColorSpace(DXGI_COLOR_SPACE_TYPE type)
{
    switch (type)
    {
    case DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709:
        return ColorSpace::ScRgb;
    case DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020:
        return ColorSpace::Pq;
    default:
        return ColorSpace::Srgb;
    }
}
} // namespace

void Dx11FrameSource::SetPresent(IDXGISwapChain* swapChain, ID3D11Device* device11, bool copyBack)
{
    _swapChain = swapChain;
    _copyBack = copyBack;

    if (device11 != _device11)
    {
        _device11 = device11;
        _realDevice11 = device11;

        IUnknown* real = nullptr;

        if (device11 != nullptr && Util::CheckForRealObject(__FUNCTION__, device11, &real))
            _realDevice11 = (ID3D11Device*) real;

        _context11.Reset();
        _context4.Reset();
        _device12 = nullptr;
        _queue12 = nullptr;
        _fence.Reset();
        _picture.Reset();
        _depth.Reset();
        _msaa.Release();
    }
}

bool Dx11FrameSource::EnsureDevices(ID3D11Device* device11)
{
    if (_context11 == nullptr)
    {
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> context;
        device11->GetImmediateContext(&context);

        if (context == nullptr || FAILED(context.As(&_context4)))
        {
            _error = "the D3D11 device's immediate context does not support ID3D11DeviceContext4 (needs Windows 10 "
                     "1703 or later)";
            return false;
        }

        _context11 = context;
    }

    if (_device12 == nullptr || _queue12 == nullptr)
    {
        if (!WithDx12::PrepareD3D12ForD3D11(device11, D3D_FEATURE_LEVEL_11_0))
        {
            _error = "could not make the D3D12 device paired with this D3D11 device";
            return false;
        }

        _device12 = WithDx12::GetD3D12Device();
        _queue12 = WithDx12::GetD3D12CommandQueue();

        if (_device12 == nullptr || _queue12 == nullptr)
        {
            _error = "the paired D3D12 device or queue is not ready";
            return false;
        }
    }

    if (!_fence.Ready())
    {
        if (!_fence.Create(_device12, device11))
        {
            _error = _fence.Error();
            return false;
        }
    }

    return true;
}

AcquireStatus Dx11FrameSource::Acquire(FrameInput& input)
{
    _backBuffer.Reset();

    if (_swapChain == nullptr || _device11 == nullptr)
        return AcquireStatus::Unavailable;

    // With the game's own guides (Finished Picture) its upscaler call is what this frame is made from
    if (_gameGuides == nullptr && GenericDepthDx11::GameCallsUpscaler())
        return AcquireStatus::WaitingForUpscaler;

    if (!EnsureDevices(_device11))
        return AcquireStatus::Unavailable;

    // The game's picture: its proxy back buffer while HDR output converts the chain, else the chain's own
    if (FAILED(SdrToHdr::GameBuffer(_swapChain, 0, IID_PPV_ARGS(&_backBuffer))))
    {
        _error = "could not get the swap chain's buffer";
        return AcquireStatus::Unavailable;
    }

    D3D11_TEXTURE2D_DESC desc {};
    _backBuffer->GetDesc(&desc);

    const DXGI_FORMAT pictureFormat = SharedPictureFormat(desc.Format);
    const bool multisampled = desc.SampleDesc.Count > 1;

    if (!_picture.Matches(desc.Width, desc.Height, pictureFormat))
    {
        // The multisampled path holds the picture's read view
        _msaa.Release();

        // DLSS-NR's compose pass writes its result straight back into `color` through a UAV (the same in-place
        // pattern as the D3D12 finished-picture path): shader-resource-only here left the D3D12 side unable to
        // create that view, so the model ran (GPU time, "successful" dispatch) but its write never landed anywhere.
        if (!_picture.Create(_device11, desc.Width, desc.Height, pictureFormat,
                             D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS) ||
            !_picture.Open(_device12))
        {
            _error = _picture.Error();
            static bool loggedPictureFail = false;

            if (!loggedPictureFail)
            {
                loggedPictureFail = true;
                LOG_WARN("Native motion (D3D11): sharing the picture failed: {}", _error);
            }

            return AcquireStatus::Unavailable;
        }
    }

    // Under frame generation the last frame's D3D12 work (the producer, then the bridge's copy of the result into frame
    // generation's back buffer, both on _queue12) is not waited for at its present: it is here, a frame later, just
    // before the shared textures it reads are overwritten. A signal now is ordered after all of it on that queue.
    if (_sharedInUse)
    {
        const uint64_t releasedValue = _fence.Next();
        _queue12->Signal(_fence.Fence12(), releasedValue);
        _context4->Wait(_fence.Fence11(), releasedValue);
        _sharedInUse = false;
    }

    if (!multisampled)
    {
        _context11->CopyResource(_picture.Tex11(), _backBuffer.Get());
    }
    else
    {
        // A copy between a multisampled and a single-sample texture is dropped by D3D11 without a word: NR would cost GPU time
        // and show nothing. Resolve the samples into the picture instead (Return draws the result back into every sample).
        // Under frame generation's swap chain (Dx11wDx12SC) the back buffer is the hidden real one; the bridge copies the
        // same buffer out on its own (resolving it too) before this runs and takes NR's result from the D3D12 side, so
        // nothing here depends on the order of the two.
        static bool loggedMultisampled = false;

        if (!loggedMultisampled)
        {
            loggedMultisampled = true;
            LOG_INFO("Native motion (D3D11): the game's swap chain is multisampled ({} samples): resolved in, drawn back",
                     desc.SampleDesc.Count);
        }

        if (const char* why = _msaa.ResolveIn(_context11.Get(), _backBuffer.Get(), _picture.Tex11()))
        {
            _error = why;
            static const char* loggedReason = nullptr;

            if (loggedReason != why)
            {
                loggedReason = why;
                LOG_WARN("Native motion (D3D11): resolving the multisampled back buffer failed: {}", why);
            }

            return AcquireStatus::Unavailable;
        }
    }

    const auto depthSnap = _gameGuides != nullptr ? GenericDepthDx11::Snapshot {} : GenericDepthDx11::BestSnapshot();
    bool depthReady = false;

    // The finder follows the device the game presents with, a frame or more after a new one appears: until then its copy can be
    // of the old device, which this device's context cannot copy from (the runtime drops the copy).
    Microsoft::WRL::ComPtr<ID3D11Device> snapDevice;

    if (depthSnap.valid)
        depthSnap.resource->GetDevice(&snapDevice);

    if (depthSnap.valid && snapDevice.Get() != _device11 && snapDevice.Get() != _realDevice11)
    {
        static bool loggedOtherDevice = false;

        if (!loggedOtherDevice)
        {
            loggedOtherDevice = true;
            LOG_WARN("Native motion (D3D11): the depth copy is of another device than the picture's; no depth this frame");
        }
    }
    else if (depthSnap.valid)
    {
        bool haveTexture = _depth.Matches(depthSnap.width, depthSnap.height, depthSnap.typelessFormat);

        if (!haveTexture)
            haveTexture = _depth.Create(_device11, depthSnap.width, depthSnap.height, depthSnap.typelessFormat,
                                        D3D11_BIND_SHADER_RESOURCE);

        if (haveTexture && _depth.Open(_device12))
        {
            depthReady = true;
            _context11->CopyResource(_depth.Tex11(), depthSnap.resource.Get());
        }
        else
        {
            static bool loggedDepthFail = false;

            if (!loggedDepthFail)
            {
                loggedDepthFail = true;
                LOG_WARN("Native motion (D3D11): sharing the depth copy failed ({}x{}, typeless format {}): {}",
                         depthSnap.width, depthSnap.height, (int) depthSnap.typelessFormat, _depth.Error());
            }
        }
    }
    else if (_gameGuides == nullptr)
    {
        static uint64_t noDepthSnapStreak = 0;

        if (++noDepthSnapStreak % 300 == 0)
            LOG_WARN("Native motion (D3D11): the depth finder has no snapshot for this frame ({} frames running without "
                     "one)",
                     noDepthSnapStreak);
    }

    const uint64_t signalValue = _fence.Next();
    _context4->Signal(_fence.Fence11(), signalValue);
    _context11->Flush();

    input = FrameInput {};
    input.api = Api::D3D11;
    input.frame = ++_frame;
    input.picture = _picture.Res12();
    input.pictureFormat = pictureFormat;
    input.pictureState = D3D12_RESOURCE_STATE_COMMON;
    input.colorSpace = ToColorSpace(DlssNr::NativeInputColourSpace(_swapChain, desc.Format));
    input.width = desc.Width;
    input.height = desc.Height;

    if (depthReady)
    {
        input.depth[0] = _depth.Res12();
        input.depthCount = 1;
        input.depthView = depthSnap.viewFormat;
        input.depthWidth = depthSnap.width;
        input.depthHeight = depthSnap.height;
        input.depthReversed = depthSnap.reversed;
    }

    if (_gameGuides != nullptr)
    {
        input.hasGameGuides = true;
        input.game = *_gameGuides;
    }

    input.ready = SyncPoint { _fence.Fence12(), signalValue };
    return AcquireStatus::Ready;
}

void Dx11FrameSource::Return(const FrameInput& input, const FrameOutput& output)
{
    (void) input;

    if (_backBuffer == nullptr)
        return;

    // Under frame generation's swap chain nothing shows the D3D11 back buffer: the bridge copies ProcessedPicture() out
    // on the D3D12 side. Waiting here would hold the game's next D3D11 frame on the GPU until all of this frame's D3D12
    // work ran, every frame; the next Acquire waits instead, only before it overwrites the shared textures.
    if (!_copyBack)
    {
        _sharedInUse = true;
        _backBuffer.Reset();
        return;
    }

    // output.done names NativeProducer's own internal fence (shared with no one -- it only tells the D3D12 adapter, which
    // reads nothing back across an API boundary, that a frame was submitted). Waiting on it directly here was a bug: it
    // checked output.done.fence for non-null but then waited on OUR shared fence for OUR value, two unrelated counters
    // that happened to track closely enough to let the wait return immediately without ever actually waiting for the
    // producer's GPU work -- so the D3D11 copy-back could run before DLSS-NR's write ever landed, and did.
    // A fresh signal on the private queue, right after the producer's ExecuteCommandLists (already submitted when Run()
    // returned, so this Signal is ordered after it on the GPU regardless of CPU timing), gives the D3D11 context
    // something real to wait on.
    if (output.done.fence != nullptr && _queue12 != nullptr)
    {
        const uint64_t doneValue = _fence.Next();
        _queue12->Signal(_fence.Fence12(), doneValue);
        _context4->Wait(_fence.Fence11(), doneValue);
    }

    D3D11_TEXTURE2D_DESC backDesc {};
    _backBuffer->GetDesc(&backDesc);

    if (backDesc.SampleDesc.Count <= 1)
    {
        _context11->CopyResource(_backBuffer.Get(), _picture.Tex11());
    }
    else if (const char* why = _msaa.WriteBack(_context11.Get(), _picture.Tex11(), _backBuffer.Get()))
    {
        // The frame goes out as the game drew it
        _error = why;
        static const char* loggedReason = nullptr;

        if (loggedReason != why)
        {
            loggedReason = why;
            LOG_WARN("Native motion (D3D11): drawing the result into the multisampled back buffer failed: {}", why);
        }
    }

    _backBuffer.Reset();
}

void Dx11FrameSource::OnResize()
{
    _picture.Reset();
    _depth.Reset();
    _backBuffer.Reset();
    _msaa.Release();
}

} // namespace native
