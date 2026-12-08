#pragma once
#include <d3d12.h>
#include "IFeature.h"
#include "ForwardedTransitions.h"

#include "SysUtils.h"
#include <Util.h>
#include <menu/menu_dx12.h>
#include <shaders/output_scaling/OS_Dx12.h>
#include <shaders/rcas/RCAS_Dx12.h>
#include <shaders/bias/Bias_Dx12.h>
#include <shaders/magnifier/Magnifier_Dx12.h>
#include <shaders/f5lut/F5Lut_Dx12.h>
#include <shaders/fakehdr/FakeHdr_Dx12.h>
#include <shaders/resource_copy/RC_Dx12.h>
#include <gpu_time/GpuTime_Dx12.h>

class IFeature_Dx12 : public virtual IFeature
{
  private:
    struct ShaderPass
    {
        // Requests the target buffer it needs to write to. Returns the buffer the PREVIOUS stage must write to
        std::function<ID3D12Resource*(ID3D12Resource* nextOutput)> Setup;

        // Runs the shader
        std::function<bool(ID3D12Resource* input, ID3D12Resource* output)> Dispatch;

        // Internal state tracked by the pipeline setup loop
        ID3D12Resource* inputBuffer = nullptr;
        ID3D12Resource* outputBuffer = nullptr;
    };

    std::vector<std::tuple<ID3D12Resource*, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES>> _barrierTransitions;

    void RestoreBarriers(ID3D12GraphicsCommandList* InCommandList);

    // PadToMaxUpscaleSize quirk, the inputs padded to the max upscale size's render size and the output crop
    enum PadSlot : uint8_t
    {
        PadColor,
        PadDepth,
        PadMV,
        PadMask,
        PadReactive,
        PadTransparency,
        PadOutput,
        PadSlotCount
    };

    std::array<std::unique_ptr<RC_Dx12>, PadSlotCount> PadCopy;
    bool _padWarned = false;

    // Padding costs the bigger size's work every frame, an upscale size kept this long gets its own upscaler
    static constexpr uint32_t PadStableFrames = 60;
    uint32_t _padStableFrames = 0;
    uint32_t _padLastUpscaleWidth = 0;
    uint32_t _padLastUpscaleHeight = 0;

    // Recreates for an upscale size padding can't reach or one that stayed the same, true when this frame can't run
    bool CheckPadRecreation(NVSDK_NGX_Parameter* InParameters, uint32_t InUpscaleWidth, uint32_t InUpscaleHeight);

    // Game's resources and render size the padding replaced, restored after EvaluateInternal
    struct PadRestore
    {
        std::vector<std::tuple<const char*, ID3D12Resource*, ID3D12Resource*>> Resources; // Name, game's, padded
        unsigned int RenderWidth = 0;
        unsigned int RenderHeight = 0;
    };

    bool IsPadBuffer(ID3D12Resource* InResource) const;
    ID3D12Resource* PadInput(ID3D12GraphicsCommandList* InCommandList, ID3D12Resource* InResource, PadSlot InSlot,
                             uint32_t InWidth, uint32_t InHeight, uint32_t InPadWidth, uint32_t InPadHeight);

    // Replaces the inputs and the render size with padded ones, false when the upscale size needs no padding.
    // A failed padding turns it off and recreates the upscaler for the upscale size.
    bool PadInputs(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters, uint32_t InUpscaleWidth,
                   uint32_t InUpscaleHeight, PadRestore& OutRestore);
    void RestorePadding(NVSDK_NGX_Parameter* InParameters, const PadRestore& InRestore);

  protected:
    ID3D12Device* Device = nullptr;
    // The in-upscaler menu (old overlay), shared by every feature and kept past them: menu/MenuLifetimeRule.h
    static inline std::unique_ptr<Menu_Dx12> Imgui = nullptr;
    // Imgui is drawn on the render thread and retired or destroyed on another (Util::DelayedDestroy). Recursive: a
    // feature destroyed while the menu is drawn.
    static inline std::recursive_mutex ImguiMutex;
    // A retired menu is waiting for its delay: no new one until it is gone (ImGui's DX12 backend is a global)
    static inline std::atomic<bool> ImguiRetiring = false;
    // Live D3D12 features: the menu goes with the last one
    static inline std::atomic<int> LiveFeatures = 0;

    // A menu taken out of use, destroyed by Util::DelayedDestroy once its lists are off the GPU
    struct RetiredImgui
    {
        explicit RetiredImgui(std::unique_ptr<Menu_Dx12> menu) : menu(std::move(menu)) {}
        ~RetiredImgui();
        std::unique_ptr<Menu_Dx12> menu;
    };

    // ImguiMutex held
    static void RetireImgui(const char* why);
    std::unique_ptr<OS_Dx12> OutputScaler = nullptr;
    std::unique_ptr<RCAS_Dx12> RCAS = nullptr;
    std::unique_ptr<Bias_Dx12> Bias = nullptr;
    std::unique_ptr<Magnifier_Dx12> Magnifier = nullptr;
    std::unique_ptr<F5Lut_Dx12> F5Lut = nullptr;
    std::unique_ptr<FakeHdr_Dx12> FakeHdr = nullptr;

    std::unique_ptr<GpuTime_Dx12> UpscalerTime = nullptr;

    // Created on the first view that doesn't start at (0, 0)
    std::array<std::unique_ptr<RC_Dx12>, (size_t) SubrectSlot::Count> SubrectCopy;
    std::array<ID3D12Resource*, (size_t) SubrectSlot::Count> _subrectCopied {}; // This frame's copies

    // Sharpening left for after Neural Rendering (PostNrSharpen below), until RunDeferredSharpen
    bool _sharpenDeferred = false;
    RcasConstants _deferredRcas {};
    ID3D12Resource* _deferredMotion = nullptr;
    ID3D12Resource* _deferredDepth = nullptr;
    ID3D12Resource* _deferredOutput = nullptr;
    // The motion and depth transitions the backend forwarded (game state, forwarded state): undone when Evaluate ends,
    // so the deferred run puts them in again around its dispatch
    std::vector<ForwardedTransitions::Transition> _deferredTransitions;

    void ResourceBarrier(ID3D12GraphicsCommandList* InCommandList, ID3D12Resource* InResource,
                         D3D12_RESOURCE_STATES InBeforeState, D3D12_RESOURCE_STATES InAfterState) const;

    // Recorded transitions are undone by Evaluate after the shader passes
    void ForwardBarrier(ID3D12GraphicsCommandList* InCommandList, ID3D12Resource* InResource,
                        D3D12_RESOURCE_STATES InBeforeState, D3D12_RESOURCE_STATES InAfterState);

    // Warns once when the subrect doesn't fit the resource, logs it once and creates its copy shader
    bool CheckSubrect(SubrectSlot InSlot, const Subrect& InRect, ID3D12Resource* InResource);

    // Resource for backends without subrect support, a copy of the view when it doesn't start at (0, 0).
    // Call after the barrier forwarding, the copy is ours and must not get ForwardBarrier.
    ID3D12Resource* SubrectInput(ID3D12GraphicsCommandList* InCommandList, ID3D12Resource* InResource,
                                 SubrectSlot InSlot);

    // Masks with integer formats can't be read as float, they are treated as not given
    ID3D12Resource* MaskInput(ID3D12Resource* InResource);

    virtual bool InitInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters) = 0;
    virtual bool EvaluateInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters) = 0;

  public:
    bool Init(ID3D12Device* InDevice, ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters);
    bool Evaluate(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters);

    // The D3D11-on-D3D12 and Vulkan-on-D3D12 bridges run this feature's evaluate on their shared D3D12 output and
    // apply the look themselves on the game's side (their own FakeHdr pass), so the pass here is skipped: with
    // OptiScaler's own parameter block both would otherwise run, and the inner one writes the shared output the
    // bridges cannot write safely. The virtual upscaler sets it too: NativeDriver has put the look on the picture.
    bool FakeHdrHostedOutside = false;

    // Runs the sharpening the last Evaluate left for after Neural Rendering, on the output it wrote. outputState: the
    // state the output is in at this point, when the caller knows it (else [Hotfix] OutputResourceBarrier, or unordered
    // access)
    void RunDeferredSharpen(ID3D12GraphicsCommandList* InCommandList,
                            std::optional<D3D12_RESOURCE_STATES> outputState = std::nullopt);

    API Api() const override { return API::DX12; }
    std::optional<double> ReadUpscalerTime(void* commandQueue) override;
    void ReadDetailedGpuTimes(void* commandQueue, std::vector<DetailedGpuTime>& detailedGpuTimes) override;

    IFeature_Dx12(unsigned int InHandleId, NVSDK_NGX_Parameter* InParameters);

    ~IFeature_Dx12();
};

// Sharpening after Neural Rendering ([Sharpness] AfterNeuralRendering). A caller that runs Neural Rendering's
// after-upscale pass right after an OptiScaler upscaler evaluate opens a Scope around the evaluate and calls Run after
// the pass: the evaluate then leaves its sharpening (RCAS, depth aware, Neural) for Run, on the same command list.
// Callers without a Scope (D3D11 and Vulkan through the D3D12 bridge) keep the sharpening where it always was.
namespace PostNrSharpen
{
inline thread_local bool allowed = false;
inline thread_local IFeature_Dx12* pending = nullptr;

struct Scope
{
    explicit Scope(bool allow)
    {
        allowed = allow;
        pending = nullptr;
    }
    ~Scope() { allowed = false; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

inline void Run(ID3D12GraphicsCommandList* cmd, std::optional<D3D12_RESOURCE_STATES> outputState = std::nullopt)
{
    if (IFeature_Dx12* feature = std::exchange(pending, nullptr))
        feature->RunDeferredSharpen(cmd, outputState);
}
} // namespace PostNrSharpen
