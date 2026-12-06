#pragma once

#include <string>

// Model tap (D3D12): reads one tensor of NVIDIA's Neural Rendering model while it runs and keeps a skin score per
// token.
//
// The model's kernels are launched through NvAPI on the game's command list. The tap sits in the wrapper
// DlssNrNative.cpp already has around those calls (kernel creation, launch, buffer ranges). It recognises the kernel
// that writes the decoder's 1/16 stage output, and right behind it launches a small kernel of ours that turns the 256
// channels of every token into one score (a fitted linear readout, ModelTapData.h): high on skin, low elsewhere. The
// scores go to a buffer of ours. Nothing of the model is changed.
//
// APIs: Direct3D 12 games, and Direct3D 11 games whose Neural Rendering runs on the paired Direct3D 12 device (DLSS on
// 12), because both launch the model's kernels the same way. The Direct3D 11 case has not been run yet. Vulkan has no
// tap (one log line when it is on).
//
// Off unless [DlssNr] ModelSkinMask=true (read once at start). When off nothing is hooked, created or allocated: the
// wrapper calls return at once. When on, it never takes the game down: anything it does not recognise or cannot do
// leaves the model alone, says why once in the log, and a run of failures switches it off for that model file
// (ModelTapCore.h). The barrier between the model's kernels is only used for kernel sets that were tested
// (the profile table, ModelTapProfiles.h); any other model stays unread, with one log line that gives its kernel set.
//
// Two networks have a readout: the main one (Model A) and the small one (Model B, ModelTapDataB.h), told apart by the
// number of blocks before the writer. Model B's kernel set is not on its tested list yet (a placeholder that never
// matches), so it is learned but not read until a game run has named its set in the log.
//
// Reading the scores (for the stories that use them): GetOutput gives the buffer and the grid of the latest read of one
// pass (pass 0 unless Pass2Preset / Pass3Preset run more passes in one frame; every pass has its own buffer). The
// buffer holds one float per token in raster order (row by row, cols x rows tokens, one token = 16 x 16 pixels of the
// model's input), skin about 0..1.
//
// Contract for a consumer:
//  - The buffer is written by a kernel launched through NvAPI on the game's own command list during the model's
//    evaluation, so it is written when that list runs on the GPU.
//  - The next evaluation of the same pass overwrites it, and nothing orders that against a reader that is still in
//    flight from an earlier frame. A consumer must record its own UAV barrier before it reads (a barrier on the buffer
//    or a global one), or read from a command list that is submitted after the model's.
//  - It lives in the default heap, is created in the COMMON state and is never transitioned by the tap: read it as a
//    shader resource (implicit promotion from COMMON). Do not assume more than the latest evaluation's map is in it.
//  - It is kept until process exit.
struct ID3D12GraphicsCommandList;
struct ID3D12Device;
struct ID3D12Resource;

namespace ModelTap
{
// The NvAPI functions the model's wrapper holds (originals), handed over by DlssNrNative.cpp
struct NvApi
{
    void* createModule = nullptr;   // NvAPI_D3D12_CreateCuModule
    void* createFunction = nullptr; // NvAPI_D3D12_CreateCuFunction
    void* launch = nullptr;         // NvAPI_D3D12_LaunchCuKernelChain
};

// [DlssNr] ModelSkinMask, read once. Cheap: one atomic load.
bool Enabled();

// NvAPI_QueryInterface asks for NvAPI_D3D12_CaptureUAVInfo (the model gets its big buffer's address range with it):
// returns our wrapper, or `original` unchanged when the tap is off.
void* WrapCaptureUav(void* original);

// The model made a kernel (after the original call succeeded) / a kernel or a whole module was destroyed
void OnCreateFunction(const NvApi& api, void* device, void* module, const char* name, void* function);
void OnDestroyFunction(void* function);
void OnDestroyModule(void* module);

// One Neural Rendering pass is about to be recorded on `list` (DlssNrNative::BeginEvaluate): `feature` names the pass.
// `pass` is the renderer's own index of the pass in the frame (0 = first); -1 = unknown, then the pass is the feature's
// place in the order the features appeared (wrong after the model was made again: the new features come after the old)
void OnBeginEvaluate(const void* feature, ID3D12GraphicsCommandList* list, int pass = -1);

// A launch call went out (after the original call succeeded). `launches` points to `count`
// NVAPI_CU_KERNEL_LAUNCH_PARAMS.
void OnLaunch(const NvApi& api, ID3D12GraphicsCommandList* list, const void* launches, unsigned count);

// A graphics API the tap does not serve is running the model (one log line when the tap is on)
void NoteUnsupportedApi(const char* api);

struct Output
{
    ID3D12Device* device = nullptr;
    ID3D12Resource* scores = nullptr; // float per token, see above
    unsigned long long gpuAddress = 0;
    unsigned cols = 0, rows = 0;       // token grid of the latest read
    unsigned long long evaluation = 0; // counts up with every read of this pass; 0 = nothing read yet
    int pass = 0;
};
constexpr int kPasses = 3;
// The latest read of `pass` (0..2) on `onlyDevice` (any device when null). False when nothing was read yet (or the tap
// is off).
bool GetOutput(Output& out, int pass = 0, ID3D12Device* onlyDevice = nullptr);

// One line for the log / menu: what the tap is doing and why not
std::string Status();

#ifdef MODEL_TAP_TESTING
// Seams for tests/model_tap_glue_gpu.cpp only (never compiled into the game)
namespace Testing
{
void SetRecords(const void* recEntries,
                int n); // the weight records that name the model (a test's own, before the first model)
void AllowKernelSet(unsigned long long hash); // widen the tested list
unsigned long long LastKernelSet();           // kernel set of the latest learned shape
void FaultNextAnalysis();                     // the next launch analysis raises an access violation
bool WaitWeights(int ms);                     // true once every model file has its readout answer
bool LockIsFree();                            // the tap's lock can be taken by the calling thread right now
void SetInstallProbe(
    void (*fn)(void* trampoline)); // runs after the view hook's trampoline is built, before the patch is live
bool ViewTrampolineSet();          // the view hook's trampoline is stored
void FailViewInstalls(int n);      // the next n tries to install the view hook are refused (as if Detours were busy)
} // namespace Testing
#endif
} // namespace ModelTap
