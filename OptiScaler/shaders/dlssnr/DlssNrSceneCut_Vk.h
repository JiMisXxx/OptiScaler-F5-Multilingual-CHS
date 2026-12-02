#pragma once

// The scene-cut detector on native Vulkan: the D3D12 detector's shaders (motion/SceneCut_Hlsl.h, built to SPIR-V by
// tools/compile_scenecut_vk.ps1) on a Vulkan device, for NR at a Vulkan game's own DLSS call
// (dlssnr/DlssNr_SceneCut_Vk.inl decides what a found cut means, with the same DlssNrSceneCut::Policy as D3D12).
//
// Per detect: a small luma of the colour (at most kColorLumaWidth wide, LUMA_MODE 1: the picture NR's encode wrote,
// gamma-encoded), its 3x3 tile histograms, their divergence from the last frame's; the 2x1 flag is copied into a
// host-visible readback ring. Recorded into the caller's command buffer, which this class cannot fence (the game's), so
// each ring slot gets a sentinel before its copy is recorded and is read kReadbackLag detects later: a slot whose
// sentinel is still there was never executed and is skipped, never read as a cut.
//
// Images stay in GENERAL. The state starts cleared (D3D12's committed textures start zeroed; Vulkan images do not),
// which the histogram counts rely on: cleared on every detect until a read-back answer shows a detect ran. Objects are
// destroyed only with the device idle (the destructor: the caller drains first) or with the device gone. The 1x1
// distrust is written (the shader always does) but nothing on Vulkan reads it yet.

#include "SysUtils.h"
#include <shaders/Shader_Vk.h>

#include <cstdint>

class DlssNrSceneCut_Vk : public Shader_Vk
{
  public:
    static constexpr uint32_t kColorLumaWidth = 640; // as SceneCutDx12::kColorLumaWidth
    static constexpr uint32_t kReadbackLag = 8;      // detects between a slot's copy and its read
    static constexpr uint32_t kReadbackSlots = kReadbackLag + 1;

    DlssNrSceneCut_Vk(std::string InName, VkDevice InDevice, VkPhysicalDevice InPhysicalDevice);
    ~DlssNrSceneCut_Vk();

    bool Ready() const { return _init; }

    // Forget the last frame (a skipped evaluate, a reset the caller knows of): the next detect only stores.
    void Reset() { _prevValid = false; }

    // The answer of the detect kReadbackLag detects ago, read before DetectColor writes over the slot after it. False
    // when there is none (too early, never executed, the detector was remade since).
    struct Answer
    {
        bool cut = false;
        float divergence = 0.0f;
        uint64_t detect = 0; // the detect it judged (DetectColor's count)
    };
    bool TakeOldest(Answer& out);

    // Records the detector on `color` (a sampled view, `width` x `height`, in `layout`, written before this by a
    // compute shader of the same command buffer) into `cmd`, and the flag's copy into the ring. `threshold`:
    // DlssNrSceneCut:: kThreshold. False when nothing was recorded (too small, an image could not be made): the caller
    // then Resets.
    bool DetectColor(VkCommandBuffer cmd, VkImageView color, VkImageLayout layout, uint32_t width, uint32_t height,
                     float threshold);

    uint64_t Detects() const { return _detects; }

  private:
    struct Constants // the cbuffer S of SceneCut_Hlsl.h
    {
        uint32_t sizeX, sizeY;
        uint32_t hasPrevious;
        float threshold;
        uint32_t colorX, colorY;
        uint32_t step;
        float whiteNits;
    };

    struct Image
    {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t width = 0, height = 0;
    };

    // Constants and descriptor sets: three dispatches a detect, for kFramesInFlight detects in flight, twice over
    static constexpr uint32_t kFramesInFlight = 3;
    static constexpr uint32_t kSlots = 3 * kFramesInFlight * 2;
    static constexpr uint32_t kStateRows = 19; // 9 tiles' counts, 9 smoothed histograms, the scratch row
    static constexpr uint32_t kSentinel = 0xFFFFFFFFu;

    bool MakeImage(Image& image, uint32_t width, uint32_t height, VkFormat format);
    void DestroyImage(Image& image);
    bool Dispatch(VkCommandBuffer cmd, VkPipeline pipeline, VkImageView read, VkImageLayout readLayout,
                  VkImageView storage, const Constants& constants, uint32_t groupsX, uint32_t groupsY);

    VkPipeline _luma = VK_NULL_HANDLE, _hist = VK_NULL_HANDLE, _diverge = VK_NULL_HANDLE;
    VkDeviceSize _slotStride = 0;
    uint32_t _slot = 0;

    Image _state, _flag, _distrust, _lumaImage;
    // A luma replaced at a size change, destroyed once kFramesInFlight more detects were recorded
    Image _retiredLuma;
    uint32_t _retiredAfter = 0;
    // The state, flag and distrust are cleared in every detect until an answer read back shows one ran on the GPU: the
    // clear is recorded into the game's command buffer, which the game may drop, and a state never cleared would keep a
    // stray finished-groups count (SceneDiverge's x = 255 of the scratch row) and never decide again
    bool _clearConfirmed = false;

    VkBuffer _readback = VK_NULL_HANDLE;
    VkDeviceMemory _readbackMemory = VK_NULL_HANDLE;
    uint32_t* _mapped = nullptr; // kReadbackSlots x 2 words
    uint64_t _slotDetect[kReadbackSlots] = {};

    uint64_t _detects = 0;
    bool _prevValid = false;
};
