// The model's skin mask on Direct3D 12: what the resolve and the input styles read in place of the colour test (the
// maths and the reasons are in DlssNr_SkinMask.h, the kernels in precompile/dlssnr_skinmask.hlsl). Included by
// DlssNr_Dx12.cpp after the helpers it uses (Barrier, CreateScratch, ParkNrResource, g_nr).
//
// Per Neural Rendering call:
//  - before the model runs, the tap's evaluation counter is noted; after it, a map is fresh when the counter moved;
//  - at the resolve, SkinMaskPrepare decides (DlssNrSkinMask::Decide), makes the mask if there is a fresh map, and
//    hands the resolve the texture (or nothing: the colour test, said once in the log and in the menu);
//  - the input styles' "faces only" read the mask of the call before (they run before the model, so this call's map
//    does not exist yet), and the colour test when there is none.
// The tap's score buffer is written by the model's own kernels on the game's list and overwritten by the next call, and
// nothing orders that against our read, so a global UAV barrier goes in front of the first kernel. It stays in the
// common state: the compute shader reads it through an SRV (implicit promotion), the tap never transitions it.

namespace
{
struct SkinMaskFrame
{
    DlssNr_Dx12* pass = nullptr;
    ID3D12GraphicsCommandList* cmd = nullptr;
    ID3D12Device* device = nullptr;
    unsigned int source = 0; // [DlssNr] SkinMaskSource, clamped
    float stability = 0.0f;  // [DlssNr] SkinMaskStability, clamped (0 = the raw scores, as before)
    unsigned int width = 0, height = 0;    // the resolve's size = the mask's
    unsigned int modelW = 0, modelH = 0;   // the model's picture
    ID3D12Resource* picture = nullptr;     // the frame as the resolve sees it (shader resource state)
    ID3D12Resource* motion = nullptr;      // the game's vectors (shader resource state), may be null
    unsigned int motionW = 0, motionH = 0, motionBaseX = 0, motionBaseY = 0;
    const DlssNr::Spatial::Layout* packed = nullptr; // Compress screen edges: the model's picture is the packed one
    float mvScaleX = 1.0f, mvScaleY = 1.0f;
    bool passthrough = true;
    float whitePoint = 1.0f;
    bool modelRan = false;    // the model ran in this call
    unsigned long long evalBefore = 0;
    bool reset = false;
};

// The reader's state as the player has to act on it (box now, value at start, reader running); published for the menu
DlssNrSkinMask::ReaderState SkinMaskReaderNow()
{
    const auto state = DlssNrSkinMask::ReaderStateOf(Config::Instance()->DlssNrModelSkinMask.value_or_default(),
                                                     ModelTap::StartedOn(), ModelTap::Enabled());
    DlssNrSkinMask::gStatusReader = (uint32_t) state;
    return state;
}

void SkinMaskLogWhy(DlssNrSkinMask::Why why, unsigned int source)
{
    DlssNrSkinMask::gStatusWhy = (uint32_t) why;
    DlssNrSkinMask::gStatusSeen = true;
    const auto reader = SkinMaskReaderNow();
    // The reason and the reader's state: a fault after start changes the words without changing the reason
    static std::atomic<int> lastWhy { -1 };
    const int key = (int) why * 8 + (why == DlssNrSkinMask::Why::TapOff ? (int) reader : 0);
    const int before = lastWhy.load(std::memory_order_relaxed);
    if (key == before)
        return;
    const bool quiet = source == DlssNrSkinMask::kAuto && why == DlssNrSkinMask::Why::TapOff && before < 0;
    lastWhy.store(key, std::memory_order_relaxed);
    if (!quiet)
        LOG_INFO("DLSS-NR skin mask source: {}", DlssNrSkinMask::WhyText(why, reader));
}

// A route that does not run the mask pass says so: the status and the log name the colour test instead of keeping the
// last frame's word (once per change, like every other reason)
void SkinMaskNoteRoute(DlssNrSkinMask::Why why)
{
    if (why == DlssNrSkinMask::Why::ControlsOff)
    {
        DlssNrSkinMask::gStatusWhy = (uint32_t) why;
        DlssNrSkinMask::gStatusSeen = true;
        return;
    }
    // A cached frame of the edit cache comes and goes between ordinary frames: said once, the status follows each frame
    static std::atomic<bool> saidRoute { false };
    if (why == DlssNrSkinMask::Why::RouteSkipped && saidRoute.load(std::memory_order_relaxed))
    {
        DlssNrSkinMask::gStatusWhy = (uint32_t) why;
        DlssNrSkinMask::gStatusSeen = true;
        return;
    }
    if (why == DlssNrSkinMask::Why::RouteSkipped)
        saidRoute.store(true, std::memory_order_relaxed);
    SkinMaskLogWhy(why, DlssNrSkinMask::kModel);
}

// Once per Neural Rendering call, first thing (DlssNr_Dx12::Dispatch): the held mask gets a call older
void SkinMaskTick()
{
    const uint64_t now = GetTickCount64();
    g_nr.skinMaskAge = DlssNrSkinMask::AdvanceAge(g_nr.skinMaskAge, g_nr.skinMaskTickMs, now);
    g_nr.skinMaskTickMs = now;
}

// The masks (made again when the size changes), the guide, and where each one rests
bool SkinMaskEnsureTextures(ID3D12Device* device, unsigned int width, unsigned int height, unsigned int cols,
                            unsigned int rows)
{
    for (int i = 0; i < 2; ++i)
    {
        if (g_nr.skinMask[i] != nullptr && (g_nr.skinMask[i]->GetDesc().Width != width || g_nr.skinMask[i]->GetDesc().Height != height))
        {
            ParkNrResource(g_nr.skinMask[i]);
            g_nr.skinMaskAge = 0;
        }
        if (g_nr.skinMask[i] == nullptr)
        {
            g_nr.skinMask[i] = CreateScratch(device, DXGI_FORMAT_R32_FLOAT, width, height);
            g_nr.skinMaskState[i] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            g_nr.skinMaskAge = 0;
        }
        if (g_nr.skinMask[i] == nullptr)
            return false;
    }

    if (g_nr.skinTokens != nullptr &&
        (g_nr.skinTokens->GetDesc().Width != cols || g_nr.skinTokens->GetDesc().Height != rows))
        ParkNrResource(g_nr.skinTokens);
    if (g_nr.skinTokens == nullptr)
    {
        g_nr.skinTokens = CreateScratch(device, DXGI_FORMAT_R16G16B16A16_FLOAT, cols, rows);
        g_nr.skinTokensState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }
    return g_nr.skinTokens != nullptr;
}

constexpr D3D12_RESOURCE_STATES kSkinRest = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

// The two float buffers of filtered scores (made again when the grid changes; a new pair holds no old average)
bool SkinScoresEnsure(ID3D12Device* device, unsigned int count)
{
    for (int i = 0; i < 2; ++i)
    {
        if (g_nr.skinScores[i] != nullptr && g_nr.skinScores[i]->GetDesc().Width != (UINT64) count * sizeof(float))
        {
            ParkNrResource(g_nr.skinScores[i]);
            g_nr.skinScoresValid = false;
        }
        if (g_nr.skinScores[i] == nullptr)
        {
            D3D12_HEAP_PROPERTIES heap {};
            heap.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC desc {};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            desc.Width = (UINT64) count * sizeof(float);
            desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
            desc.SampleDesc.Count = 1;
            desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                            nullptr, IID_PPV_ARGS(&g_nr.skinScores[i]));
            g_nr.skinScoresState[i] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            g_nr.skinScoresValid = false;
        }
        if (g_nr.skinScores[i] == nullptr)
            return false;
    }
    return true;
}

// The plausibility rule's sampling (DlssNr_SkinPlausible.h). Every kSampleEvery-th fresh map the raw scores are copied
// into a readback buffer of ours; a copy is looked at kSamplesBehind samples later (32 fresh maps, long after the GPU
// finished it; the copy is of the model's own score buffer, which no fence of ours covers), and its spatial coherence
// goes to the rule. The verdict belongs to the model that made the map, not to a view: it lives outside the per-view
// state (SwapView does not carry it), it is dropped when the model, its network, storage or grid changes
// (and in Shutdown), and a verified read (a listed kernel set and the stock weights) is never judged. The buffers are
// made again when the grid grows (the old ones are parked until the GPU is done with them). Any failure here leaves the
// rule as it was: it never stops the mask.
void SkinPlausibilityReset()
{
    DlssNrSkinMask::Reset(g_nr.skinPlaus);
    for (auto& sample : g_nr.skinPlausSample)
        sample = {};
    g_nr.skinPlausFresh = 0;
    g_nr.skinPlausSamples = 0;
}

void SkinPlausibilityStep(const SkinMaskFrame& f, const ModelTap::Output& tap, bool fresh)
{
    using namespace DlssNrSkinMask;
    try
    {
        if (f.device != g_nr.skinPlausDevice)
        {
            for (ID3D12Resource*& buf : g_nr.skinPlausBuf)
                ParkNrResource(buf); // made on another device: no copy may go into it
            g_nr.skinPlausKey = 0;
            g_nr.skinPlausDevice = f.device;
        }
        if (Follow(g_nr.skinPlaus, g_nr.skinPlausKey, VerdictKey(tap.modelKey, tap.cols, tap.rows, tap.verified)))
            SkinPlausibilityReset(); // another model, network, storage, grid: the verdict and the pending samples go
        if (tap.verified)
            return;

        for (int i = 0; i < 4; ++i)
        {
            const auto sample = g_nr.skinPlausSample[i];
            if (sample.count == 0 || g_nr.skinPlausSamples < sample.stamp + kSamplesBehind ||
                g_nr.skinPlausBuf[i] == nullptr)
                continue;
            g_nr.skinPlausSample[i].count = 0;
            const D3D12_RANGE range { 0, (SIZE_T) sample.count * sizeof(float) };
            void* mapped = nullptr;
            if (FAILED(g_nr.skinPlausBuf[i]->Map(0, &range, &mapped)) || mapped == nullptr)
                continue;
            const Verdict verdict = Judge((const float*) mapped, sample.cols, sample.rows, sample.picCols, sample.picRows);
            const D3D12_RANGE none { 0, 0 };
            g_nr.skinPlausBuf[i]->Unmap(0, &none);
            const bool wasBad = g_nr.skinPlaus.bad;
            if (Feed(g_nr.skinPlaus, verdict) && !g_nr.skinPlaus.said)
            {
                g_nr.skinPlaus.said = true;
                if (verdict.finite)
                    LOG_WARN("DLSS-NR skin mask: the model's scores look like noise for this model (neighbouring tokens "
                             "differ {:.2f} times as much as far-apart ones, {} samples in a row): the skin controls "
                             "use the colour test until they look right again",
                             verdict.ratio, kBadRun);
                else
                    LOG_WARN("DLSS-NR skin mask: the model's scores are not numbers ({} samples in a row): the skin "
                             "controls use the colour test until they look right again",
                             kBadRun);
            }
            else if (wasBad && !g_nr.skinPlaus.bad)
                LOG_INFO("DLSS-NR skin mask: the model's scores look right again: the model's mask is used");
        }
        if (!fresh || ++g_nr.skinPlausFresh % kSampleEvery != 0)
            return;
        const uint32_t count = tap.cols * tap.rows;
        if (count == 0 || count > kMaxSampleTokens || tap.scores == nullptr || f.cmd == nullptr)
            return;
        const int slot = (int) (g_nr.skinPlausSamples % 4);
        if (g_nr.skinPlausBuf[slot] != nullptr && g_nr.skinPlausBuf[slot]->GetDesc().Width < (UINT64) count * sizeof(float))
            ParkNrResource(g_nr.skinPlausBuf[slot]);
        if (g_nr.skinPlausBuf[slot] == nullptr)
        {
            D3D12_HEAP_PROPERTIES heap {};
            heap.Type = D3D12_HEAP_TYPE_READBACK;
            D3D12_RESOURCE_DESC desc {};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            desc.Width = (UINT64) count * sizeof(float);
            desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
            desc.SampleDesc.Count = 1;
            desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            if (FAILED(f.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                         D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                         IID_PPV_ARGS(&g_nr.skinPlausBuf[slot]))))
                return;
        }
        // The model's CUDA kernel wrote the scores on this list: order the copy after them (null UAV barrier, see the
        // note at the mask pass)
        D3D12_RESOURCE_BARRIER uav {};
        uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        f.cmd->ResourceBarrier(1, &uav);
        f.cmd->CopyBufferRegion(g_nr.skinPlausBuf[slot], 0, tap.scores, 0, (UINT64) count * sizeof(float));
        auto& sample = g_nr.skinPlausSample[slot];
        sample.count = count;
        sample.cols = tap.cols;
        sample.rows = tap.rows;
        sample.picCols = (f.modelW + 15) / 16; // the picture's own tokens; the rest of the grid is padding
        sample.picRows = (f.modelH + 15) / 16;
        sample.stamp = g_nr.skinPlausSamples;
        ++g_nr.skinPlausSamples;
    }
    catch (...)
    {
    }
}

// The mask for this call's resolve: the made one (or one held over a call without the model), or null for the colour test
ID3D12Resource* SkinMaskPrepare(const SkinMaskFrame& f)
{
    using namespace DlssNrSkinMask;

    // (the age has moved already: SkinMaskTick, at the top of the call)
    ModelTap::Output tap {};
    // only a read made on OUR device: a second device's reader is none of this call's
    const bool tapRunning =
        ClampSource(f.source) != kColour && ModelTap::GetOutput(tap, 0, f.device) && tap.scores != nullptr;

    Facts facts;
    facts.source = f.source;
    facts.d3d12 = State::Instance().api != Vulkan;
    facts.tapEnabled = ModelTap::Enabled();
    facts.tapRunning = tapRunning;
    facts.freshMap = tapRunning && f.modelRan && tap.evaluation > f.evalBefore;
    facts.gridFits = tapRunning && GridFits(tap.cols, tap.rows, f.modelW, f.modelH);
    facts.pass = f.pass != nullptr && f.picture != nullptr && f.width != 0 && f.height != 0;
    if (tapRunning)
        SkinPlausibilityStep(f, tap, facts.freshMap);
    // (a verified read never falls back: the rule does not even look at it)
    facts.implausible = tapRunning && Fallback(g_nr.skinPlaus, tap.verified);
    facts.heldAge = g_nr.skinMaskAge > 0 ? g_nr.skinMaskAge : 0xFFFFFFFFu;
    facts.heldSize = g_nr.skinMask[g_nr.skinMaskCurrent] != nullptr &&
                     g_nr.skinMask[g_nr.skinMaskCurrent]->GetDesc().Width == f.width &&
                     g_nr.skinMask[g_nr.skinMaskCurrent]->GetDesc().Height == f.height;
    Decision decision = Decide(facts);

    if (decision.produce)
    {
        try
        {
            const int next = 1 - g_nr.skinMaskCurrent;
            bool ok = f.pass->SkinMaskReady() && SkinMaskEnsureTextures(f.device, f.width, f.height, tap.cols, tap.rows);
            // Old mask: only the one made by the call before, and never across a reset or a size change
            const bool history = ok && g_nr.skinMaskAge >= 2 && g_nr.skinMaskAge <= kMaxHeldEvaluations && !f.reset &&
                                 g_nr.skinMask[g_nr.skinMaskCurrent] != nullptr;
            if (ok)
            {
                Constants c {};
                c.Width = f.width;
                c.Height = f.height;
                c.Cols = tap.cols;
                c.Rows = tap.rows;
                c.ModelW = (float) f.modelW;
                c.ModelH = (float) f.modelH;
                c.RampCentre = kRampCentre;
                c.RampWidth = kRampWidth;
                c.WhiteInv = f.passthrough || !(f.whitePoint > 0.0f) ? 0.0f : 1.0f / f.whitePoint;
                c.RangeSigma = kRangeSigma;
                c.HasHistory = history ? 1u : 0u;
                c.HistoryWeight = kHistoryWeight;
                c.HistoryClamp = kHistoryClamp;
                c.HasMotion = (f.motion != nullptr && f.motionW != 0 && f.motionH != 0) ? 1u : 0u;
                c.MotionW = f.motionW;
                c.MotionH = f.motionH;
                c.MotionBaseX = f.motionBaseX;
                c.MotionBaseY = f.motionBaseY;
                c.MvToUvX = f.motionW != 0 ? f.mvScaleX / (float) f.motionW : 0.0f;
                c.MvToUvY = f.motionH != 0 ? f.mvScaleY / (float) f.motionH : 0.0f;
                if (f.packed != nullptr)
                    SetWarp(c, pw::MakeShaderConstants(f.packed->warp));

                ID3D12Resource* scores = tap.scores;
                ID3D12Resource* const out = g_nr.skinMask[next];
                ID3D12Resource* const old = g_nr.skinMask[g_nr.skinMaskCurrent];
                // The model's kernels wrote the scores on this list: order our read after them. pResource is null ON
                // PURPOSE: a null UAV barrier covers every UAV, and the model's CUDA kernel writes (through NvAPI) are
                // invisible to D3D12, so a named resource would not cover them. Proven by the torn-read GPU test (9216
                // torn reads without the barrier, 0 with) and the NBA run 5 maps; do not name a resource here.
                D3D12_RESOURCE_BARRIER uav {};
                uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                f.cmd->ResourceBarrier(1, &uav);

                // Stability: the scores go through a running average per token first (DlssNr_SkinMask.h). Any failure
                // falls back to the raw scores, which is the behaviour without the setting.
                bool filtered = false;
                if (f.stability > 0.0f && SkinScoresEnsure(f.device, tap.cols * tap.rows))
                {
                    const int newer = 1 - g_nr.skinScoresCurrent;
                    ID3D12Resource* const prior = g_nr.skinScores[g_nr.skinScoresCurrent];
                    ID3D12Resource* const fresh = g_nr.skinScores[newer];
                    const bool hasOld = history && g_nr.skinScoresValid;

                    DlssNrSkinMask::ScoreConstants sc {};
                    sc.Cols = tap.cols;
                    sc.Rows = tap.rows;
                    sc.HasOld = hasOld ? 1u : 0u;
                    // (the packed layout's token grid does not lie on the native frame: no motion read there, the
                    // jump gate alone guards a moving token)
                    sc.HasMotion = (f.packed == nullptr && f.motion != nullptr && f.motionW != 0 && f.motionH != 0) ? 1u : 0u;
                    sc.MotionW = f.motionW;
                    sc.MotionH = f.motionH;
                    sc.MotionBaseX = f.motionBaseX;
                    sc.MotionBaseY = f.motionBaseY;
                    sc.ModelW = (float) f.modelW;
                    sc.ModelH = (float) f.modelH;
                    sc.MvToUvX = c.MvToUvX;
                    sc.MvToUvY = c.MvToUvY;
                    sc.Memory = DlssNrSkinMask::StabilityMemory(f.stability);
                    sc.JumpLo = DlssNrSkinMask::kJumpLo;
                    sc.JumpHi = DlssNrSkinMask::kJumpHi;
                    sc.MoveLo = DlssNrSkinMask::kMoveLo;
                    sc.MoveHi = DlssNrSkinMask::kMoveHi;

                    Barrier(f.cmd, prior, g_nr.skinScoresState[g_nr.skinScoresCurrent], kSkinRest);
                    g_nr.skinScoresState[g_nr.skinScoresCurrent] = kSkinRest;
                    Barrier(f.cmd, fresh, g_nr.skinScoresState[newer], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    g_nr.skinScoresState[newer] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                    filtered = f.pass->DispatchScoreFilter(f.cmd, sc, tap.scores, hasOld ? prior : tap.scores, f.motion, fresh);
                    D3D12_RESOURCE_BARRIER scoreDone {};
                    scoreDone.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                    scoreDone.UAV.pResource = fresh;
                    f.cmd->ResourceBarrier(1, &scoreDone);
                    Barrier(f.cmd, fresh, g_nr.skinScoresState[newer], kSkinRest);
                    g_nr.skinScoresState[newer] = kSkinRest;
                    if (filtered)
                    {
                        scores = fresh;
                        g_nr.skinScoresCurrent = newer;
                    }
                }
                g_nr.skinScoresValid = filtered; // the next call's old average exists only if this call made one

                Barrier(f.cmd, g_nr.skinTokens, g_nr.skinTokensState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                g_nr.skinTokensState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                Barrier(f.cmd, old, g_nr.skinMaskState[g_nr.skinMaskCurrent], kSkinRest);
                g_nr.skinMaskState[g_nr.skinMaskCurrent] = kSkinRest;
                Barrier(f.cmd, out, g_nr.skinMaskState[next], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                g_nr.skinMaskState[next] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

                ok = f.pass->DispatchSkinMask(f.cmd, c, scores, f.picture, f.motion, old, g_nr.skinTokens, out,
                                              [&]
                                              {
                                                  D3D12_RESOURCE_BARRIER guideDone {};
                                                  guideDone.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                                                  guideDone.UAV.pResource = g_nr.skinTokens;
                                                  f.cmd->ResourceBarrier(1, &guideDone);
                                                  Barrier(f.cmd, g_nr.skinTokens, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                          kSkinRest);
                                                  g_nr.skinTokensState = kSkinRest;
                                              });
                // Back to rest whatever happened: the textures must never be left in a state the next call does not expect
                Barrier(f.cmd, g_nr.skinTokens, g_nr.skinTokensState, kSkinRest);
                g_nr.skinTokensState = kSkinRest;
                Barrier(f.cmd, out, g_nr.skinMaskState[next], kSkinRest);
                g_nr.skinMaskState[next] = kSkinRest;
                if (ok)
                {
                    g_nr.skinMaskCurrent = next;
                    g_nr.skinMaskAge = 1;
                }
            }
            if (!ok)
            {
                decision = Decision {};
                decision.why = Why::PassFailed;
            }
        }
        catch (...)
        {
            decision = Decision {};
            decision.why = Why::PassFailed;
        }
    }

    SkinMaskLogWhy(decision.why, f.source);
    if (!decision.model)
        return nullptr;

    ID3D12Resource* const mask = g_nr.skinMask[g_nr.skinMaskCurrent];
    if (mask == nullptr)
        return nullptr;
    Barrier(f.cmd, mask, g_nr.skinMaskState[g_nr.skinMaskCurrent], kSkinRest);
    g_nr.skinMaskState[g_nr.skinMaskCurrent] = kSkinRest;
    return mask;
}

// The mask the per-region look reads: the same held mask, with the look's own age limit (kMaxHeldAgeForLook), and what
// was found, for the menu and the log (the look says what it really used, not what the mask source would do elsewhere)
ID3D12Resource* SkinMaskForLook(unsigned int source, DlssNrSkinMask::LookMask& use)
{
    using namespace DlssNrSkinMask;
    ID3D12Resource* const mask = g_nr.skinMask[g_nr.skinMaskCurrent];
    const bool atRest = mask != nullptr && g_nr.skinMaskState[g_nr.skinMaskCurrent] == kSkinRest;
    use = LookMaskUse(source, g_nr.skinMaskAge, atRest);
    return use == LookMask::Used ? mask : nullptr;
}

// The mask the input styles read: the one the call before made, when the source asks for the model's
ID3D12Resource* SkinMaskForStyle(unsigned int source)
{
    using namespace DlssNrSkinMask;
    if (ClampSource(source) == kColour || !StyleMaskUsable(g_nr.skinMaskAge))
        return nullptr;
    ID3D12Resource* const mask = g_nr.skinMask[g_nr.skinMaskCurrent];
    return mask != nullptr && g_nr.skinMaskState[g_nr.skinMaskCurrent] == kSkinRest ? mask : nullptr;
}
} // namespace

namespace
{
// The skin pass family's root signature (the mask kernels, the score filter and the skin softening share it)
HRESULT CreateSkinPassRootSignature(ID3D12Device* device, ID3D12RootSignature** out)
{
    D3D12_STATIC_SAMPLER_DESC sampler {};
    sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.MaxLOD = D3D12_FLOAT32_MAX;
    sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    CD3DX12_DESCRIPTOR_RANGE1 ranges[3] = {
        CD3DX12_DESCRIPTOR_RANGE1(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 5, 0),
        CD3DX12_DESCRIPTOR_RANGE1(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0),
        CD3DX12_DESCRIPTOR_RANGE1(D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 0),
    };
    CD3DX12_ROOT_PARAMETER1 parameter {};
    parameter.InitAsDescriptorTable(_countof(ranges), ranges);
    CD3DX12_VERSIONED_ROOT_SIGNATURE_DESC rootDesc {};
    rootDesc.Init_1_1(1, &parameter, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE);

    Microsoft::WRL::ComPtr<ID3DBlob> blob, error;
    HRESULT hr = D3D12SerializeVersionedRootSignature(&rootDesc, &blob, &error);
    if (SUCCEEDED(hr))
        hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                          IID_PPV_ARGS(out));

    return hr;
}
} // namespace

bool DlssNr_Dx12::SkinMaskPipelineReady()
{
    if (_skinPipelineFailed || !_init || _device == nullptr)
        return false;
    if (_skinUpPipeline != nullptr)
        return true;

    ID3D12PipelineState* tokens = nullptr;
    ID3D12PipelineState* up = nullptr;
    HRESULT hr = S_OK;
    // The skin softening's worker may have built all of it already (a shader build takes seconds)
    if (!AdoptPrebuiltSkin(tokens, up))
    {
        hr = CreateSkinPassRootSignature(_device, &_skinRootSignature);
        if (SUCCEEDED(hr) && _skinRootSignature != nullptr)
        {
            D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc {};
            psoDesc.pRootSignature = _skinRootSignature;
            psoDesc.CS = CD3DX12_SHADER_BYTECODE(dlssnr_skinmask_tokens_cso, sizeof(dlssnr_skinmask_tokens_cso));
            hr = _device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&tokens));
            if (SUCCEEDED(hr))
            {
                psoDesc.CS = CD3DX12_SHADER_BYTECODE(dlssnr_skinmask_up_cso, sizeof(dlssnr_skinmask_up_cso));
                hr = _device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&up));
            }
        }
    }

    bool heaps = SUCCEEDED(hr) && tokens != nullptr && up != nullptr;
    for (uint32_t i = 0; heaps && i < kSkinHeapCount; ++i)
    {
        heaps = _skinHeaps[i].Initialize(_device, 5, 2, 1);
        if (!heaps)
            break;
        const D3D12_RESOURCE_DESC cbDesc = CD3DX12_RESOURCE_DESC::Buffer(sizeof(DlssNrSkinMask::Constants));
        const auto props = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_UPLOAD);
        heaps = SUCCEEDED(_device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &cbDesc,
                                                           D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                           IID_PPV_ARGS(&_skinConstantBuffers[i])));
    }

    if (!heaps)
    {
        _skinPipelineFailed = true;
        if (tokens)
            tokens->Release();
        if (up)
            up->Release();
        LOG_WARN("DLSS-NR: the skin mask pass could not be built; the colour test is used");
        return false;
    }

    _skinTokensPipeline = tokens;
    _skinUpPipeline = up;
    return true;
}

bool DlssNr_Dx12::ScoreFilterPipelineReady()
{
    if (_scorePipeline != nullptr)
        return true;
    if (_scorePipelineFailed || !SkinMaskPipelineReady() || _skinRootSignature == nullptr)
        return false;
    if (AdoptPrebuiltScore())
        return true;

    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc {};
    psoDesc.pRootSignature = _skinRootSignature;
    psoDesc.CS = CD3DX12_SHADER_BYTECODE(dlssnr_skinscore_cso, sizeof(dlssnr_skinscore_cso));
    ID3D12PipelineState* pso = nullptr;
    if (FAILED(_device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&pso))) || pso == nullptr)
    {
        _scorePipelineFailed = true;
        LOG_WARN("DLSS-NR: the skin score filter could not be built; the raw scores are used");
        return false;
    }
    _scorePipeline = pso;
    return true;
}

bool DlssNr_Dx12::DispatchScoreFilter(ID3D12GraphicsCommandList* cmd, const DlssNrSkinMask::ScoreConstants& constants,
                                      ID3D12Resource* raw, ID3D12Resource* old, ID3D12Resource* motion,
                                      ID3D12Resource* out)
{
    if (cmd == nullptr || raw == nullptr || old == nullptr || out == nullptr || constants.Cols == 0 ||
        constants.Rows == 0 || !ScoreFilterPipelineReady())
        return false;

    const uint32_t slot = _skinHeapIndex;
    _skinHeapIndex = (_skinHeapIndex + 1) % kSkinHeapCount;
    FrameDescriptorHeap& heap = _skinHeaps[slot];

    const UINT count = constants.Cols * constants.Rows;
    D3D12_SHADER_RESOURCE_VIEW_DESC buffer {};
    buffer.Format = DXGI_FORMAT_R32_FLOAT;
    buffer.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    buffer.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    buffer.Buffer.NumElements = count;
    _device->CreateShaderResourceView(raw, &buffer, heap.GetSrvCPU(0));
    _device->CreateShaderResourceView(old, &buffer, heap.GetSrvCPU(1));
    // The motion texture, or a null view of one (never read: HasMotion is 0)
    if (motion != nullptr)
        CreateShaderResourceView(_device, motion, heap.GetSrvCPU(2));
    else
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC none {};
        none.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        none.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        none.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        none.Texture2D.MipLevels = 1;
        _device->CreateShaderResourceView(nullptr, &none, heap.GetSrvCPU(2));
    }
    D3D12_SHADER_RESOURCE_VIEW_DESC nullTexture {};
    nullTexture.Format = DXGI_FORMAT_R32_FLOAT;
    nullTexture.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    nullTexture.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    nullTexture.Texture2D.MipLevels = 1;
    _device->CreateShaderResourceView(nullptr, &nullTexture, heap.GetSrvCPU(3));
    _device->CreateShaderResourceView(nullptr, &nullTexture, heap.GetSrvCPU(4));
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
    uav.Format = DXGI_FORMAT_R32_FLOAT;
    uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uav.Buffer.NumElements = count;
    _device->CreateUnorderedAccessView(out, nullptr, &uav, heap.GetUavCPU(0));
    _device->CreateUnorderedAccessView(out, nullptr, &uav, heap.GetUavCPU(1));
    if (!CreateConstantsBuffer(_device, _skinConstantBuffers[slot], constants, heap.GetCbvCPU(0)))
        return false;

    ID3D12DescriptorHeap* heaps[] = { heap.GetHeapCSU() };
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(_skinRootSignature);
    cmd->SetPipelineState(_scorePipeline);
    cmd->SetComputeRootDescriptorTable(0, heap.GetTableGPUStart());
    cmd->Dispatch((constants.Cols + 7) / 8, (constants.Rows + 7) / 8, 1);
    return true;
}

bool DlssNr_Dx12::DispatchSkinMaskKernel(ID3D12GraphicsCommandList* cmd, bool tokens,
                                         const DlssNrSkinMask::Constants& constants, ID3D12Resource* scores,
                                         ID3D12Resource* picture, ID3D12Resource* motion, ID3D12Resource* oldMask,
                                         ID3D12Resource* guide, ID3D12Resource* out, unsigned int groupsX,
                                         unsigned int groupsY)
{
    const uint32_t slot = _skinHeapIndex;
    _skinHeapIndex = (_skinHeapIndex + 1) % kSkinHeapCount;
    FrameDescriptorHeap& heap = _skinHeaps[slot];

    D3D12_SHADER_RESOURCE_VIEW_DESC buffer {};
    buffer.Format = DXGI_FORMAT_R32_FLOAT;
    buffer.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    buffer.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    buffer.Buffer.NumElements = constants.Cols * constants.Rows;
    _device->CreateShaderResourceView(scores, &buffer, heap.GetSrvCPU(0));

    // Every slot gets a valid view of something the kernel is not about to write; unread ones are never touched
    ID3D12Resource* const srvs[4] = { picture, tokens || motion == nullptr ? picture : motion,
                                      tokens ? picture : oldMask, tokens ? picture : guide };
    for (uint32_t i = 0; i < 4; ++i)
        CreateShaderResourceView(_device, srvs[i], heap.GetSrvCPU(1 + i));
    ID3D12Resource* const target = tokens ? guide : out;
    CreateUnorderedAccessView(_device, target, heap.GetUavCPU(0), 0);
    CreateUnorderedAccessView(_device, target, heap.GetUavCPU(1), 0);
    if (!CreateConstantsBuffer(_device, _skinConstantBuffers[slot], constants, heap.GetCbvCPU(0)))
        return false;

    ID3D12DescriptorHeap* heaps[] = { heap.GetHeapCSU() };
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(_skinRootSignature);
    cmd->SetPipelineState(tokens ? _skinTokensPipeline : _skinUpPipeline);
    cmd->SetComputeRootDescriptorTable(0, heap.GetTableGPUStart());
    cmd->Dispatch(groupsX, groupsY, 1);
    return true;
}

bool DlssNr_Dx12::DispatchSkinMask(ID3D12GraphicsCommandList* cmd, const DlssNrSkinMask::Constants& constants,
                                   ID3D12Resource* scores, ID3D12Resource* picture, ID3D12Resource* motion,
                                   ID3D12Resource* oldMask, ID3D12Resource* guide, ID3D12Resource* mask,
                                   const std::function<void()>& betweenKernels)
{
    if (!SkinMaskPipelineReady() || cmd == nullptr || scores == nullptr || picture == nullptr || guide == nullptr ||
        mask == nullptr || oldMask == nullptr || constants.Cols == 0 || constants.Rows == 0)
        return false;

    if (!DispatchSkinMaskKernel(cmd, true, constants, scores, picture, motion, oldMask, guide, mask, constants.Cols,
                                constants.Rows))
        return false;
    if (betweenKernels)
        betweenKernels();
    return DispatchSkinMaskKernel(cmd, false, constants, scores, picture, motion, oldMask, guide, mask,
                                  (constants.Width + 7) / 8, (constants.Height + 7) / 8);
}
