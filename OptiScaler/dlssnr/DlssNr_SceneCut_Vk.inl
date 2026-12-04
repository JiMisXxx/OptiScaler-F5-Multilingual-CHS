// Included by DlssNrFeature_Vk.cpp (inside namespace DlssNr), after g_vk. Scene cuts the game does not flag, for NR at
// a Vulkan game's own DLSS call: the Vulkan detector (shaders/dlssnr/DlssNrSceneCut_Vk.h) on the frame NR's encode
// wrote (g_vk.proxy, display-referred whatever the game's encoding, as D3D12's g_nr.colorCopy), and what a found cut
// means decided by the same DlssNrSceneCut::Policy as D3D12 (shaders/dlssnr/DlssNr_SceneCut.inl).
//
// Unlike D3D12 it runs only with [DlssNr] SceneCut=2 (the menu's checkbox): SceneCut=1, the default, records nothing on
// this path, so a player who never ticks it gets the same frames as before. Not checked in a game yet.
//
// The answer of a detect is read kReadbackLag detects later (no fence: the commands are in the game's command buffer),
// and a reset it asks for is made on the evaluate it is read in, before the model takes g_vk.reset.

namespace SceneCutVk
{
std::unique_ptr<DlssNrSceneCut_Vk> detector;
VkDevice detectorDevice = VK_NULL_HANDLE;
bool failed = false; // made and failed on detectorDevice: not tried again until the device changes

unsigned long long evaluates = 0; // NR evaluates seen here, the clock the policy counts in
DlssNrSceneCut::Policy policy;
DlssNrSceneCut::Mode lastMode = DlssNrSceneCut::Mode::Count;
bool resetPending = false;
bool detectedLast = false; // the detector ran on the last evaluate (else the next one must not compare with it)
bool detectedThis = false;
unsigned long long lateBy = 0;
// The evaluate each readback slot's detect judged
unsigned long long evaluateOfDetect[DlssNrSceneCut_Vk::kReadbackSlots] = {};

std::mutex publishedLock;
SceneCutInfo published;

void Publish()
{
    SceneCutInfo info;
    info.found = policy.found;
    info.flagged = policy.flagged;
    info.silent = policy.silent;
    info.resets = policy.resets;
    info.lateBy = lateBy;
    info.running = detectedLast;
    info.failed = failed;
    std::lock_guard<std::mutex> lock(publishedLock);
    published = info;
}

// Where the evaluate reads the game's reset flag: the answer read back now, the game's reset noted, and whether this
// evaluate resets the model for a cut found earlier.
bool Begin(const Config& cfg, bool gameReset)
{
    const DlssNrSceneCut::Mode mode = DlssNrSceneCut::ModeFrom(cfg.DlssNrSceneCut.value_or_default());
    ++evaluates;

    // The last evaluate did not detect (the mode, a failure, an early return): its histograms are not the last frame's
    detectedLast = detectedThis;
    detectedThis = false;

    if (!detectedLast && detector)
        detector->Reset();

    if (mode != lastMode)
    {
        lastMode = mode;
        resetPending = false;
        policy.Forget();
    }

    if (gameReset)
        policy.GameReset(evaluates);

    if (mode != DlssNrSceneCut::Mode::Act || !detector)
    {
        Publish();
        return false;
    }

    DlssNrSceneCut_Vk::Answer answer;

    if (detector->TakeOldest(answer) && answer.cut)
    {
        const unsigned long long cut = evaluateOfDetect[answer.detect % DlssNrSceneCut_Vk::kReadbackSlots];
        const DlssNrSceneCut::Outcome outcome = policy.Found(cut, evaluates, mode);
        lateBy = evaluates - cut;
        resetPending = resetPending || outcome.reset;

        if (policy.found <= 20 || policy.found % 50 == 0)
            LOG_INFO("DLSS-NR Vulkan scene cut found (divergence {:.2f}, read {} evaluates later): {}; {} found so far, "
                     "{} flagged by the game",
                     answer.divergence, lateBy,
                     outcome.gameFlagged ? "the game flagged it too"
                     : outcome.reset     ? "the game did not flag it, the model resets now"
                                         : "the game did not flag it, a reset was made moments ago",
                     policy.found, policy.flagged);
    }

    const bool reset = resetPending;
    resetPending = false;
    Publish();
    return reset;
}

// After NR's encode wrote `proxy` (in GENERAL) on `cmd`: the detector on it, with SceneCut=2 only.
void Detect(VkCommandBuffer cmd, VkDevice device, VkPhysicalDevice physical, const Config& cfg, VkImageView proxy,
            uint32_t width, uint32_t height)
{
    if (DlssNrSceneCut::ModeFrom(cfg.DlssNrSceneCut.value_or_default()) != DlssNrSceneCut::Mode::Act)
        return;

    if (!detector || detectorDevice != device)
    {
        if (failed && detectorDevice == device)
            return;

        // Another device: the old one's objects went with its NR objects (Release); this one starts over
        detector.release();
        detectorDevice = device;
        failed = false;
        detector = std::make_unique<DlssNrSceneCut_Vk>("DLSS-NR VK scene cuts", device, physical);

        if (!detector->Ready())
        {
            LOG_WARN("DLSS-NR Vulkan scene cuts: the detector could not be made; scene cuts are left to the game");
            detector.reset();
            failed = true;
            Publish();
            return;
        }
    }

    detectedThis = detector->DetectColor(cmd, proxy, VK_IMAGE_LAYOUT_GENERAL, width, height, DlssNrSceneCut::kThreshold);

    if (detectedThis)
        evaluateOfDetect[detector->Detects() % DlssNrSceneCut_Vk::kReadbackSlots] = evaluates;
}

// With NR's other objects: `deviceAlive`, the device is idle (drained); otherwise it is gone, and with it everything
// the detector made, which is then abandoned, never destroyed.
void Release(bool deviceAlive)
{
    if (deviceAlive)
        detector.reset();
    else
        detector.release();

    detectorDevice = VK_NULL_HANDLE;
    failed = false;
    detectedLast = detectedThis = false;
    resetPending = false;
    Publish();
}

SceneCutInfo Status()
{
    std::lock_guard<std::mutex> lock(publishedLock);
    return published;
}
} // namespace SceneCutVk
