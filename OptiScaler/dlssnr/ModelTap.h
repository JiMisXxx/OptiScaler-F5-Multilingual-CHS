#pragma once

// Model tap (D3D12 only): reads one tensor of NVIDIA's Neural Rendering model while it runs and keeps a skin score per
// token.
//
// The model's kernels are launched through NvAPI on the game's command list. The tap sits in the wrapper
// DlssNrNative.cpp already has around those calls (kernel creation, launch, buffer ranges). It recognises the kernel
// that writes the decoder's 1/16 stage output, and right behind it launches a small kernel of ours that turns the 256
// channels of every token into one score (a fitted linear readout, ModelTapData.h): high on skin, low elsewhere. The
// scores go to a buffer of ours. Nothing of the model is changed.
//
// Off unless [DlssNr] ModelSkinMask=true (read once at start). When off nothing is hooked, created or allocated: the
// wrapper calls return at once. When on, it never takes the game down: anything it does not recognise or cannot do
// leaves the model alone, says why once in the log, and a run of failures switches it off for that model file
// (ModelTapCore.h).
//
// Reading the scores (for the stories that use them): GetOutput gives the buffer and the grid of the latest read. The
// buffer holds one float per token in raster order (row by row, cols x rows tokens, one token = 16 x 16 pixels of the
// model's input), skin about 0..1, written by a kernel launched through NvAPI on the game's own command list during the
// model's evaluation. It lives in the default heap, is created in the COMMON state and is never transitioned by the
// tap: read it as a shader resource in a command list that is submitted after the model's (implicit promotion from
// COMMON), and do not assume more than the latest evaluation's map is in it. It is kept until process exit.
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

// The model made a kernel (after the original call succeeded) / a kernel was destroyed
void OnCreateFunction(const NvApi& api, void* device, const char* name, void* function);
void OnDestroyFunction(void* function);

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
    unsigned long long evaluation = 0; // counts up with every read; 0 = nothing read yet
};
// The latest read on any device. False when nothing was read yet (or the tap is off).
bool GetOutput(Output& out);

// One line for the log / menu: what the tap is doing and why not
const char* Status();
} // namespace ModelTap
