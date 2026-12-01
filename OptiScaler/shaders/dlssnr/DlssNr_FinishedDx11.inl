// Finished Picture on a Direct3D 11 game that calls its own upscaler (rules: dlssnr/DlssNr_FinishedDx11Rules.h). Included
// in DlssNr_Dx12.cpp inside namespace DlssNr, after DlssNr_Late.inl; uses that file's CreateGuideClone and Barrier and
// DlssNr_FinishedCopy.h / DlssNr_Guides.h. Also compiled by tests/nr_finished_dx11_capture_gpu.cpp with stand-ins for
// those, so it includes nothing itself.
//
// The game's depth and motion reach here as D3D12 resources shared from D3D11 (with_dx12/dx11_with_dx12.h's cache),
// resting in COMMON. Each capture copies them into one slot of a ring on the paired device's one queue; the present's
// NR list (native/NativeDriverDx11.cpp) is sent to the same queue later, so it reads a finished copy without any wait,
// and a slot is written again only once the capture fence says both are done (no CPU wait: no free slot = no capture).
// Unlike Late::Capture there is no submit hook, no cross-queue gate and no FinishedGpuWait: this list is ours and is
// sent here.

namespace FinishedDx11
{
struct Copy
{
    Microsoft::WRL::ComPtr<ID3D12Resource> depth;  // the game's typed format at the game's allocation, rests in COMMON
    Microsoft::WRL::ComPtr<ID3D12Resource> motion; // same
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
    FinishedGameFrame frame;
    std::chrono::steady_clock::time_point captured;
};

std::mutex mutex;
FinishedDx11Rules::Ring ring;
Copy copies[FinishedDx11Rules::kRing];
Microsoft::WRL::ComPtr<ID3D12Device> device;
ID3D12CommandQueue* queue = nullptr; // the queue the captures were sent to: the present must use the same one
Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
Microsoft::WRL::ComPtr<ID3D12Fence> fence;
uint64_t fenceValue = 0;
int lastTaken = -1;

void Forget()
{
    // The old queue may still run the last NR list that reads the copies: wait for it, bounded (a lost device never
    // signals; then they go anyway, nothing runs on a lost device)
    if (fence && fenceValue != 0)
    {
        const auto completed = fence->GetCompletedValue();

        if (completed != UINT64_MAX && completed < fenceValue)
        {
            if (HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr))
            {
                if (SUCCEEDED(fence->SetEventOnCompletion(fenceValue, event)))
                    WaitForSingleObject(event, 1000);

                CloseHandle(event);
            }
        }
    }

    for (auto& copy : copies)
        copy = Copy {};
    ring.Clear();
    list.Reset();
    fence.Reset();
    device.Reset();
    queue = nullptr;
    fenceValue = 0;
    lastTaken = -1;
}

// A capture step failed on this device: the list is dropped (made again next time, a list left open never resets),
// logged once and said in the menu
void CaptureFailed(const char* what)
{
    list.Reset();

    static bool logged = false;
    if (!std::exchange(logged, true))
        LOG_WARN("DLSS-NR finished picture (D3D11 game): {} failed, retrying on the next frame", what);

    FinishedPictureNote("Finished Picture could not record the game's depth and motion this frame (a D3D12 list).");
}

// A copy of `source` for slot use: made again when the source's shape changed. `fresh`: just made (in COPY_DEST).
bool Clone(Microsoft::WRL::ComPtr<ID3D12Resource>& copy, ID3D12Resource* source, const D3D12_RESOURCE_DESC& want,
           bool& fresh)
{
    fresh = false;

    if (want.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || want.SampleDesc.Count != 1)
        return false;

    if (copy)
    {
        const auto have = copy->GetDesc();

        // The slot is free on the GPU (PickWrite), so the old copy can go at once
        if (have.Width != want.Width || have.Height != want.Height || have.Format != TypedGuideFormat(want.Format))
            copy.Reset();
    }

    if (!copy)
    {
        copy.Attach(CreateGuideClone(device.Get(), source, true));
        fresh = copy != nullptr;
    }

    return copy != nullptr;
}

bool Capture(ID3D12CommandQueue* captureQueue, ID3D12Resource* depth, ID3D12Resource* motion,
             const FinishedGameFrame& given)
{
    std::lock_guard<std::mutex> lock(mutex);

    if (captureQueue == nullptr || motion == nullptr)
        return false;

    Microsoft::WRL::ComPtr<ID3D12Device> current;

    if (FAILED(captureQueue->GetDevice(IID_PPV_ARGS(&current))))
        return false;

    // Another device (the game made a new one): the old copies belong to it, nothing of it is read any more
    if (device != current || queue != captureQueue)
        Forget();

    device = current;
    queue = captureQueue;

    if (!fence && FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
    {
        fence.Reset();
        FinishedPictureNote("Could not prepare Finished Picture on this device (a D3D12 fence).");
        return false;
    }

    const uint64_t completed = fence->GetCompletedValue();

    if (completed == UINT64_MAX)
    {
        FinishedPictureNote("The graphics device stopped. Restart the game to retry.");
        return false;
    }

    const int index = ring.PickWrite(completed);

    if (index < 0)
    {
        FinishedPictureNote("Waiting for the previous picture to finish.");
        return false;
    }

    auto& copy = copies[index];
    // Its copies are about to change: never handed out half-written (it is the oldest, so no present wanted it)
    ring.slots[index].filled = false;

    if (!copy.allocator &&
        FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&copy.allocator))))
    {
        copy.allocator.Reset();
        FinishedPictureNote("Could not prepare Finished Picture on this device (a D3D12 command allocator).");
        return false;
    }

    // Its last list is done (PickWrite)
    if (FAILED(copy.allocator->Reset()))
    {
        CaptureFailed("resetting the command allocator");
        return false;
    }

    if (!list)
    {
        if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, copy.allocator.Get(), nullptr,
                                             IID_PPV_ARGS(&list))))
        {
            list.Reset();
            FinishedPictureNote("Could not prepare Finished Picture on this device (a D3D12 command list).");
            return false;
        }

        list->SetName(L"Finished Picture (D3D11 game) guides"); // named for the device-removed report
    }
    else if (FAILED(list->Reset(copy.allocator.Get(), nullptr)))
    {
        CaptureFailed("resetting the command list");
        return false;
    }

    const auto depthDesc = depth != nullptr ? depth->GetDesc() : D3D12_RESOURCE_DESC {};
    const auto motionDesc = motion->GetDesc();
    const auto regions = ResolveGuideRegions(
        { (unsigned) depthDesc.Width, depthDesc.Height }, { (unsigned) motionDesc.Width, motionDesc.Height },
        { given.renderWidth, given.renderHeight }, { given.outputWidth, given.outputHeight }, given.mvLowRes,
        given.depthBaseX, given.depthBaseY, given.motionBaseX, given.motionBaseY);

    const auto take = [&](ID3D12Resource* source, Microsoft::WRL::ComPtr<ID3D12Resource>& destination,
                          const D3D12_RESOURCE_DESC& desc, GuideRegion region)
    {
        bool fresh = false;

        if (!Clone(destination, source, desc, fresh))
            return false;

        if (!fresh)
            Barrier(list.Get(), destination.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);

        // The shared cache textures are only ever used through copies on this queue: COMMON between them
        Barrier(list.Get(), source, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        CopyFinishedGuide(list.Get(), destination.Get(), source, desc, region);
        Barrier(list.Get(), source, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        Barrier(list.Get(), destination.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        return true;
    };

    // Depth is optional: NR runs without it
    bool haveDepth = depth != nullptr && take(depth, copy.depth, depthDesc, regions.depth);

    if (!haveDepth)
        copy.depth.Reset(); // no stale depth of an earlier frame

    if (!take(motion, copy.motion, motionDesc, regions.motion))
    {
        list->Close();
        copy.motion.Reset();

        static bool logged = false;
        if (!logged)
        {
            logged = true;
            LOG_WARN("DLSS-NR finished picture (D3D11 game): cannot copy the game's motion vectors ({}x{}, format {})",
                     motionDesc.Width, motionDesc.Height, (int) motionDesc.Format);
        }

        FinishedPictureNote("The game's movement data is not supported.");
        // Nothing was sent: the slot stays as it was (busyUntil unchanged), an unsent list holds nothing
        return false;
    }

    if (FAILED(list->Close()))
    {
        CaptureFailed("closing the command list");
        return false;
    }

    ID3D12CommandList* lists[] = { list.Get() };
    captureQueue->ExecuteCommandLists(1, lists);

    if (FAILED(captureQueue->Signal(fence.Get(), ++fenceValue)))
    {
        // The copy may still run: keep the slot out of use until its fence says otherwise (never, on a lost queue)
        ring.slots[index].busyUntil = UINT64_MAX - 1;
        FinishedPictureNote("The graphics queue stopped. Restart the game to retry.");
        return false;
    }

    copy.frame = given;
    copy.frame.hasDepth = haveDepth;
    copy.captured = std::chrono::steady_clock::now();
    ring.Filled(index, given.captureEpoch, fenceValue);
    return true;
}

bool Take(ID3D12CommandQueue* presentQueue, uint64_t present, FinishedDx11Guides& out)
{
    std::lock_guard<std::mutex> lock(mutex);
    out = FinishedDx11Guides {};

    if (presentQueue == nullptr || presentQueue != queue)
        return false;

    // A take without Used(): free it after what this queue has been sent so far
    if (lastTaken >= 0 && fence && SUCCEEDED(presentQueue->Signal(fence.Get(), ++fenceValue)))
        ring.slots[lastTaken].busyUntil = fenceValue;
    lastTaken = -1;

    const int index = ring.PickTake(present);

    if (index < 0)
        return false;

    const auto& copy = copies[index];
    out.depth = copy.depth.Get();
    out.motion = copy.motion.Get();
    out.frame = copy.frame;
    out.ageMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - copy.captured).count();
    // Busy until Used() says where the present's list ends; until then no capture may pick it (it is the newest)
    ring.slots[index].taken = true;
    ring.slots[index].busyUntil = UINT64_MAX - 1;
    lastTaken = index;
    return true;
}

void Used(ID3D12CommandQueue* presentQueue)
{
    std::lock_guard<std::mutex> lock(mutex);

    if (lastTaken < 0)
        return;

    auto& slot = ring.slots[lastTaken];
    lastTaken = -1;

    // After the present's NR list on this queue (sent or not): the copy is free once that point is reached
    if (presentQueue == queue && fence && SUCCEEDED(presentQueue->Signal(fence.Get(), ++fenceValue)))
        slot.busyUntil = fenceValue;
}

bool Recent(uint64_t present)
{
    std::lock_guard<std::mutex> lock(mutex);
    return ring.Recent(present);
}
} // namespace FinishedDx11

bool CaptureFinishedDx11(ID3D12CommandQueue* queue, ID3D12Resource* depth, ID3D12Resource* motion,
                         const FinishedGameFrame& frame)
{
    return FinishedDx11::Capture(queue, depth, motion, frame);
}

bool TakeFinishedDx11(ID3D12CommandQueue* queue, uint64_t present, FinishedDx11Guides& out)
{
    return FinishedDx11::Take(queue, present, out);
}

void FinishedDx11Used(ID3D12CommandQueue* queue) { FinishedDx11::Used(queue); }

bool FinishedDx11Recent(uint64_t present) { return FinishedDx11::Recent(present); }
