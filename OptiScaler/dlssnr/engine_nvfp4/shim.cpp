// nr_engine_*.dll: the NVFP4, INT8 and FP8 Neural Rendering engines as one plugin source.
//
// A third party's host (wilsjo/ and wilsjo_0103/, GPL-3.0, copied unmodified, see their SOURCE.txt) records one whole
// Model A pass on the caller's command list through the driver's CUDA-on-D3D12 entry points, from 4-bit, INT8 or FP8
// kernels and weights the player supplies. Two builds of this file: the NVFP4 + INT8 plugin (host v0.10.1) and the FP8
// plugin (host v0.10.3.1, NR_ENGINE_FP8_BUILD). Which kind this copy of the DLL runs is told once, before anything
// else, by nr_engine_set_kind (no call = NVFP4, what the first packs did); a plugin refuses a kind it is not built for.
// Every set folder has its own copy of the DLL.
// This file gives it the shape of OptiScaler's Neural Rendering forwarder (dlssnr_call_create / _evaluate_v2
// / _release / _error), so the pipeline can call it the way it calls the forwarder, plus a few exports the engine needs
// (nr_engine_*).
//
// What this file adds on top of the host:
//   - the input mapping (sizes, motion units, styles) and the refusals the host would turn into a lost device,
//   - the Reuse bottleneck (vit_reuse.h), decided per evaluation by the caller; the 4-bit plan only (the INT8 and FP8
//     plans do not hand their launches over by name, so every evaluation of those runs in full),
//   - a try/catch around every export: nothing leaves this DLL as an exception.
//
// Lifetime: features are created with callerTracksGpuLifetime = true, so a feature's objects are freed by its release
// call. The caller calls dlssnr_call_release only once no command list that recorded it can still run (OptiScaler parks
// it behind a fence), and nr_engine_release_device after the last feature of a device is released.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

#include "NrFfnV2.h"
#include "NrFourBitPlan.h"
#include "NrHost.h"
#include "NrNet4.h"
#include "NrSwin4.h"

#include "vit_reuse.h"

#define NR_ENGINE_API extern "C" __declspec(dllexport)

// The host's own hook for the Reuse bottleneck: it calls this for every launch of its 4-bit plan.
namespace NrPassBorrow
{
NvAPI_Status SubmitOwned(NrFourBitPlan::Launch submit, const char* name, ID3D12GraphicsCommandList* list,
                         const NVAPI_CU_KERNEL_LAUNCH_PARAMS* kernels, NvU32 count)
{
    return NrEngine::Reuse::Submit(submit, name, list, kernels, count);
}
} // namespace NrPassBorrow

namespace
{
namespace fs = std::filesystem;
using Microsoft::WRL::ComPtr;

// Weight sets of the host: NVFP4 0 = the trained Original set, 10 / 11 = the 4K 2xPass / 3xPass-in-one sets; INT8 1..4
// (Original, 2xPass, and the two alternate-training ones); FP8 5 / 6 (2xPass / 3xPass) and any other the pack lists.
// The host checks the number against what its kind has.
constexpr unsigned kMaxSet = 63;

enum class Kind
{
    Nvfp4 = 0,
    Int8 = 1,
    Fp8 = 2
};
// What this build can run: the FP8 plugin runs the FP8 plan of its newer host only; the other one runs NVFP4 and INT8
#ifdef NR_ENGINE_FP8_BUILD
constexpr const char* kBuildKinds = "FP8";
bool BuildServes(Kind k) { return k == Kind::Fp8; }
#else
constexpr const char* kBuildKinds = "NVFP4 and INT8";
bool BuildServes(Kind k) { return k != Kind::Fp8; }
#endif
Kind g_kind = BuildServes(Kind::Nvfp4) ? Kind::Nvfp4 : Kind::Fp8;
const char* Label() { return g_kind == Kind::Int8 ? "INT8" : g_kind == Kind::Fp8 ? "FP8" : "NVFP4"; }
bool FourBit() { return g_kind == Kind::Nvfp4; }

struct Feature
{
    std::unique_ptr<NrHost::Host> host;
    NrEngine::Reuse::Saved reuse;
    ID3D12Device* device = nullptr;
    unsigned width = 0, height = 0, set = 0;
};

std::recursive_mutex g_mutex; // the exports are called from the render thread; this keeps tools and tests honest
std::set<Feature*> g_features;
fs::path g_pack;
unsigned g_set = 0;
bool g_layersOn = false;
std::string g_error, g_status = "engine: not started";
void (*g_userLog)(const char*) = nullptr;
thread_local int t_reuse = 0; // see nr_engine_set_reuse

void Log(const char* line)
{
    if (g_userLog)
        g_userLog(line);
    else
        fprintf(stderr, "%s\n", line);
}

void SetStatus(const std::string& s) { g_status = std::string(Label()) + " engine: " + s; }

// Turns the pack's layers on, once per process: the order and options are the host's own documented use. A second pack
// folder would need a restart: the layers keep their kernels and weights for the life of the process.
void EnsureLayers(const fs::path& pack)
{
    if (g_layersOn)
    {
        if (fs::weakly_canonical(pack) != fs::weakly_canonical(g_pack))
            throw std::runtime_error("the kernel pack folder changed; restart the game");

        return;
    }

    NrHost::SetLog(Log);
    NrSwin4::SetLog(Log);
    NrNet4::SetLog(Log);
    NrFfnV2::SetLog(Log);

    NrFfnV2::Options f;
    f.modelFolders = true;
    f.trained = true;
    f.assets = pack;
    f.minTokens = 0;
    NrFfnV2::Enable(f);

    NrSwin4::Options w;
    w.assets = pack / L"swin4";
    w.widths = 12;
    w.set = 1;
    NrSwin4::Enable(w);

    NrNet4::Options n;
    n.assets = pack;
    n.family[NrNet4::Split].groups = 63;
    n.family[NrNet4::Vit].groups = 7;
    n.family[NrNet4::Split].trained = n.family[NrNet4::Vit].trained = true;
    NrNet4::Enable(n);

    g_pack = pack;
    g_layersOn = true;
}

// Surfaces the host can read and write. Views use the resource's own format, so a typeless surface is an invalid view
// and removes the device; anything else is refused here with a reason.
bool SupportedFormat(DXGI_FORMAT f)
{
    return f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R8G8B8A8_UNORM || f == DXGI_FORMAT_R10G10B10A2_UNORM;
}

bool SupportedMotionFormat(DXGI_FORMAT f)
{
    return f == DXGI_FORMAT_R16G16_FLOAT || f == DXGI_FORMAT_R32G32_FLOAT || f == DXGI_FORMAT_R16G16B16A16_FLOAT;
}

std::string Describe(const std::exception& e)
{
    std::string s = e.what();
    // the host ends its messages with a sentence about its own standalone program
    const auto tail = s.find(" Nothing was shown.");

    if (tail != std::string::npos)
        s.erase(tail);

    return s;
}

struct Layers
{
    static void End(ID3D12GraphicsCommandList* list) noexcept
    {
        NrFfnV2::EndEvaluation(list);
        NrSwin4::EndEvaluation(list);
        NrNet4::EndEvaluation(list);
    }
};
} // namespace

// ---- exports
// ---------------------------------------------------------------------------------------------------------------

// Where the pack is and which weight set the next created features use (0 = Original, 10 = 2xPass, 11 = 3xPass). Takes
// effect at the next create; features that exist keep theirs. Returns 1, or 0 with nr_engine_error / dlssnr_call_error
// saying why.
NR_ENGINE_API int nr_engine_configure(const wchar_t* packDir, int weightSet)
{
    try
    {
        std::lock_guard<std::recursive_mutex> lock(g_mutex);
        g_error.clear();

        if (!packDir || !*packDir)
            throw std::runtime_error("no kernel pack folder");

        if (weightSet < 0 || weightSet > (int) kMaxSet)
            throw std::runtime_error("weight set out of range");

        const fs::path pack = fs::path(packDir);

        if (g_layersOn && fs::weakly_canonical(pack) != fs::weakly_canonical(g_pack))
            throw std::runtime_error("the kernel pack folder changed; restart the game");

        g_pack = pack;
        g_set = (unsigned) weightSet;
        return 1;
    }
    catch (const std::exception& e)
    {
        g_error = Describe(e);
        return 0;
    }
    catch (...)
    {
        g_error = "unknown error";
        return 0;
    }
}

// Which engine this copy of the DLL is: 0 NVFP4, 1 INT8, 2 FP8. Once, before the first create; a different kind after
// features exist is refused (the layers and the host state of the first kind are in the process), and so is a kind this
// build does not run. Returns 1, or 0 with dlssnr_call_error saying why.
NR_ENGINE_API int nr_engine_set_kind(int kind)
{
    try
    {
        std::lock_guard<std::recursive_mutex> lock(g_mutex);

        g_error.clear();

        if (kind < 0 || kind > 2)
        {
            g_error = "unknown engine kind";
            return 0;
        }

        if (!BuildServes((Kind) kind))
        {
            g_error = std::string("this plugin runs ") + kBuildKinds + " only";
            return 0;
        }

        if ((Kind) kind != g_kind && (!g_features.empty() || g_layersOn))
        {
            g_error = "the engine kind cannot change after a feature was made";
            return 0;
        }

        g_kind = (Kind) kind;
        return 1;
    }
    catch (...)
    {
        return 0;
    }
}

// The driver's own nvapi_QueryInterface where the process hooks it (so the engine's launches are not seen by the hook's
// layers). Before the first create. Null = the system's nvapi64.dll.
NR_ENGINE_API void nr_engine_set_driver_query(void* query)
{
    try
    {
        {
            std::lock_guard<std::mutex> lock(NrEngine::g_queryMutex);
            NrEngine::g_driverQuery = query;
        }
        NrHost::SetDriverQuery(query);
    }
    catch (...)
    {
    }
}

NR_ENGINE_API void nr_engine_set_log(void (*log)(const char* line)) { g_userLog = log; }

NR_ENGINE_API const char* dlssnr_call_error() { return g_error.c_str(); }

// Same shape as the forwarder's create. Used from it: device, width, height (the model's size; at least 64). The NGX
// snippet and data paths, the capability block, the preset and the look values are the NVIDIA runtime's: here the
// weight set comes from nr_engine_configure and the look values arrive with each evaluation. `cmd` is not used: the
// host uploads its weights on its own queue.
NR_ENGINE_API void* dlssnr_call_create(const wchar_t* snippetPath, const wchar_t* dataPath, ID3D12Device* device,
                                       ID3D12GraphicsCommandList* cmd, void* capabilityParams, unsigned int width,
                                       unsigned int height, int preset, float intensity, int style,
                                       float localStructure, float localTone, float skinStructure, int useAutoMask,
                                       int uiCorrection)
{
    (void) snippetPath;
    (void) dataPath;
    (void) cmd;
    (void) capabilityParams;
    (void) preset;
    (void) intensity;
    (void) style;
    (void) localStructure;
    (void) localTone;
    (void) skinStructure;
    (void) useAutoMask;
    (void) uiCorrection;

    try
    {
        std::lock_guard<std::recursive_mutex> lock(g_mutex);
        g_error.clear();

        if (!device)
            throw std::runtime_error("no device");

        if (g_pack.empty())
            throw std::runtime_error("no kernel pack folder (nr_engine_configure was not called)");

        NrHost::Options options;

        if (!BuildServes(g_kind))
            throw std::runtime_error(std::string("this plugin runs ") + kBuildKinds + " only");

        if (g_kind == Kind::Nvfp4)
        {
            EnsureLayers(g_pack);
            options = NrHost::FourBitOptions(g_pack, false);
        }
        else if (g_kind == Kind::Int8)
        {
            NrHost::SetLog(Log);
            options = NrHost::Int8Options(g_pack);
        }
        else
        {
#ifdef NR_ENGINE_FP8_BUILD
            NrHost::SetLog(Log);
            options = NrHost::Fp8Options(g_pack);
#else
            throw std::runtime_error("this plugin does not run FP8");
#endif
        }

        options.callerTracksGpuLifetime = true;
        auto feature = std::make_unique<Feature>();
        feature->host = NrHost::Host::Create(device, options, width, height, g_set);
        feature->device = device;
        feature->width = width;
        feature->height = height;
        feature->set = g_set;
        Feature* raw = feature.release();
        g_features.insert(raw);
        SetStatus(raw->host->Status());
        return raw;
    }
    catch (const std::exception& e)
    {
        g_error = Describe(e);
        SetStatus(g_error);
        return nullptr;
    }
    catch (...)
    {
        g_error = "unknown error";
        return nullptr;
    }
}

// Same shape as the forwarder's evaluate. Used: color, motion, output, width / height (must be the feature's own size),
// the motion size and base, reset, mvScale, and the look values. Not used: depth and its subrect, the capability block,
// depthInverted. Returns 1, or 0 with dlssnr_call_error saying why.
//
// Motion: the host reads the whole motion texture and divides the scale by the picture's width, so a motion texture
// whose subrect is the whole texture works with mvScale * picture / motion size (checked against the NVIDIA runtime,
// tests in the plugin's bench). A subrect that is not the whole texture cannot be cropped without a copy: the host
// crops it first, and a motion that still does not fit is an error the host reads (no silent frame without history).
NR_ENGINE_API int dlssnr_call_evaluate_v2(ID3D12GraphicsCommandList* cmd, void* featureHandle, void* capabilityParams,
                                          ID3D12Resource* color, ID3D12Resource* depth, ID3D12Resource* motion,
                                          ID3D12Resource* output, unsigned int width, unsigned int height,
                                          unsigned int guideWidth, unsigned int guideHeight, unsigned int motionWidth,
                                          unsigned int motionHeight, unsigned int depthBaseX, unsigned int depthBaseY,
                                          unsigned int motionBaseX, unsigned int motionBaseY, int depthInverted,
                                          int reset, float intensity, int style, float localStructure, float localTone,
                                          float skinStructure, int useAutoMask, float mvScaleX, float mvScaleY)
{
    (void) capabilityParams;
    (void) depth;
    (void) guideWidth;
    (void) guideHeight;
    (void) depthBaseX;
    (void) depthBaseY;
    (void) depthInverted;

    const int reuseMode = t_reuse;
    t_reuse = 0; // one evaluation only
    bool layersToEnd = false;

    try
    {
        std::lock_guard<std::recursive_mutex> lock(g_mutex);
        g_error.clear();
        const auto it = g_features.find(static_cast<Feature*>(featureHandle));

        if (!cmd || it == g_features.end())
            throw std::runtime_error("invalid engine feature");

        Feature& f = **it;

        if (!color || !output)
            throw std::runtime_error("no colour or output resource");

        if (width != f.width || height != f.height)
            throw std::runtime_error("the evaluation's size differs from the feature's");

        const D3D12_RESOURCE_DESC cd = color->GetDesc(), od = output->GetDesc();

        if (!SupportedFormat(cd.Format) || !SupportedFormat(od.Format))
            throw std::runtime_error(
                "unsupported colour or output format (the engine takes RGBA16F, RGBA8 or R10G10B10A2)");

        // The motion texture: the whole texture or none
        ID3D12Resource* usableMotion = nullptr;
        float mvx = mvScaleX, mvy = mvScaleY;

        if (motion)
        {
            const D3D12_RESOURCE_DESC md = motion->GetDesc();
            const bool whole = motionBaseX == 0 && motionBaseY == 0 && motionWidth > 0 && motionHeight > 0 &&
                               md.Width == motionWidth && md.Height == motionHeight && SupportedMotionFormat(md.Format);

            if (whole)
            {
                usableMotion = motion;
                mvx = mvScaleX * (float) f.width / (float) motionWidth;
                mvy = mvScaleY * (float) f.height / (float) motionHeight;
            }
        }

        // The host crops a sub-rectangle into its own texture before it gets here: one that still does not fill its
        // texture (or has a format the engine cannot read) is said, not quietly turned into a frame without history
        if (motion && !usableMotion)
            throw std::runtime_error(
                "the motion vectors do not fill their texture or are in an unsupported format (the host crops a "
                "sub-rectangle first; the engine takes RG16F or RG32F)");

        NrHost::Settings s;
        s.style = (unsigned) std::clamp(style, 0, 2);
        s.intensity = intensity;
        s.structure = localStructure;
        s.tone = localTone;
        s.skin = skinStructure;
        s.autoMask = useAutoMask != 0;
        s.mvScaleX = mvx;
        s.mvScaleY = mvy;

        // Reuse: never on a reset frame, never without usable motion (that evaluation is a reset frame inside the
        // host), and only after a full evaluation's result is saved. A reset or an evaluation that fails drops the
        // saved result.
        const bool resetFrame = reset != 0 || !usableMotion;

        if (resetFrame)
            f.reuse.valid = false;

        // The INT8 and FP8 plans never reach the Reuse hook and have no 4-bit layers to close
        const bool fourBit = FourBit();
        layersToEnd = fourBit;

        if (fourBit)
            NrEngine::Reuse::Begin(&f.reuse, reuseMode == 1 && !resetFrame, reuseMode != 0);

        try
        {
            f.host->Evaluate(cmd, color, usableMotion, output, s, reset != 0);
        }
        catch (...)
        {
            if (fourBit)
            {
                NrEngine::Reuse::End();
                f.reuse.valid = false;
                Layers::End(cmd);
            }

            layersToEnd = false;
            throw;
        }

        if (fourBit)
        {
            NrEngine::Reuse::End();
            Layers::End(cmd);
        }

        layersToEnd = false;
        return 1;
    }
    catch (const std::exception& e)
    {
        g_error = Describe(e);
        SetStatus(g_error);

        if (layersToEnd)
            Layers::End(cmd);

        return 0;
    }
    catch (...)
    {
        g_error = "unknown error";
        return 0;
    }
}

// Frees one feature. The caller guarantees no command list that recorded it can still run.
NR_ENGINE_API void dlssnr_call_release(void* featureHandle)
{
    try
    {
        std::unique_ptr<Feature> owned;
        {
            std::lock_guard<std::recursive_mutex> lock(g_mutex);
            const auto it = g_features.find(static_cast<Feature*>(featureHandle));

            if (it == g_features.end())
                return;

            owned.reset(*it);
            g_features.erase(it);
        }
        owned.reset(); // the host's objects and the saved ViT output go here, outside the lock
    }
    catch (...)
    {
    }
}

// 1 when the engine made this feature (the pipeline routes evaluate and release by this).
NR_ENGINE_API int nr_engine_owns(void* featureHandle)
{
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    return g_features.count(static_cast<Feature*>(featureHandle)) ? 1 : 0;
}

// What the next evaluation on this calling thread does with the ViT bottleneck; the setting is consumed by that
// evaluation, and not calling it means 0:
//   0  compute it and keep nothing (Reuse off: no copy, no cost),
//   1  reuse the result of an earlier evaluation of this feature,
//   2  compute it and keep it for a later evaluation that asks for 1.
// The engine refuses a 1 on its own on a reset frame, without usable motion, and before a computed result is kept: that
// evaluation is then computed and kept (as a 2), so a caller can ask for 1 on every second evaluation without tracking
// any of that.
NR_ENGINE_API void nr_engine_set_reuse(int mode) { t_reuse = mode < 0 ? 0 : mode > 2 ? 2 : mode; }

// After the last feature of a device is released and the GPU can no longer run lists that used the device's engine
// objects: frees the kernels, weights and the copy kernel of that device.
NR_ENGINE_API void nr_engine_release_device(ID3D12Device* device)
{
    try
    {
        NrEngine::Reuse::ReleaseDevice(device);
        NrFfnV2::ReleaseDevice(device);
        NrSwin4::ReleaseDevice(device);
        NrNet4::ReleaseDevice(device);
        NrHost::ReleaseDevice(device);
    }
    catch (...)
    {
    }
}

// Buffers of resolutions no live feature of the device needs: set aside now, freed with nr_engine_free_retired once
// the GPU is done with every list recorded before this call returned. Returns the ticket to free (0 = nothing).
NR_ENGINE_API unsigned long long nr_engine_retire_idle(ID3D12Device* device, unsigned keep, unsigned recent)
{
    try
    {
        return NrFfnV2::RetireIdleSizes(device, keep, recent);
    }
    catch (...)
    {
        return 0;
    }
}

NR_ENGINE_API void nr_engine_free_retired(ID3D12Device* device, unsigned long long ticket)
{
    try
    {
        NrFfnV2::FreeRetired(device, ticket);
    }
    catch (...)
    {
    }
}

// A line of text for the menu: what the engine is doing or why it is not. Valid until the next call.
NR_ENGINE_API const char* nr_engine_status()
{
    static std::string copy;
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    copy = g_status;

    for (const Feature* f : g_features)
    {
        if (!FourBit())
            break;

        char tail[160];
        snprintf(tail, sizeof tail, " | Reuse bottleneck: saved %llu, restored %llu", f->reuse.saves,
                 f->reuse.restores);
        copy += tail;
        break;
    }

    return copy.c_str();
}

// Counters of one feature, for tests: the saved results, the restored ones and the launches left out.
NR_ENGINE_API int nr_engine_reuse_counters(void* featureHandle, unsigned long long* saves, unsigned long long* restores,
                                           unsigned long long* dropped)
{
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    const auto it = g_features.find(static_cast<Feature*>(featureHandle));

    if (it == g_features.end())
        return 0;

    if (saves)
        *saves = (*it)->reuse.saves;

    if (restores)
        *restores = (*it)->reuse.restores;

    if (dropped)
        *dropped = (*it)->reuse.dropped;

    return 1;
}
