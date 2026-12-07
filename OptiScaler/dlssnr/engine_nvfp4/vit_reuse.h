#pragma once

// Reuse bottleneck inside the NVFP4 engine: on a reused evaluation the 42 cc_vit_1d_* launches of the host's plan are
// left out.
//
// Why a plain skip is not enough: the host plans the memory of its tensors by liveness, so the ViT run's 2-D result
// (the output of cc_vit_1d_repack_1d_to_2d, read by the decoder's first kernel) shares its place with five early
// tensors of the same evaluation and with decoder tensors of the evaluation before. Left where it was, the decoder
// reads someone else's data (37 dB against a full evaluation instead of 49 dB). So a computed run copies that 2-D
// result into a buffer of ours right after its last kernel, and a skipped run copies it back to where that kernel would
// have written it. The copy is OptiScaler's own grid-stride kernel (DlssNrVitCopyKernel.h), addressed by GPU virtual
// address, launched through the driver's own NvAPI entry points (not the hooked ones), so the host's arena needs no
// resource handle and nothing of the host's files is touched.
//
// The decision (which evaluations are reused) is the caller's, through nr_engine_set_reuse; this file only refuses what
// is unsafe: never before a full evaluation's result is saved (create, reset, a failed evaluation, a failed copy).

#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <nvapi.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

#include "DlssNrVitCopyKernel.h"
#include "wilsjo/NrFourBitPlan.h"

namespace NrEngine
{
// The driver's own nvapi_QueryInterface (set by the caller when the process hooks it, else the system's nvapi64.dll).
inline std::mutex g_queryMutex;
inline void* g_driverQuery = nullptr;

using QueryFn = void*(__cdecl*) (unsigned);

inline QueryFn DriverQuery()
{
    std::lock_guard<std::mutex> lock(g_queryMutex);

    if (g_driverQuery)
        return reinterpret_cast<QueryFn>(g_driverQuery);

    static QueryFn system = []
    {
        HMODULE m = LoadLibraryExW(L"nvapi64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return m ? reinterpret_cast<QueryFn>(GetProcAddress(m, "nvapi_QueryInterface")) : nullptr;
    }();
    return system;
}

namespace Reuse
{
using Microsoft::WRL::ComPtr;

// The saved 2-D result of one feature's last computed ViT run.
struct Saved
{
    ComPtr<ID3D12Resource> buffer;
    uint64_t bytes = 0, dst = 0;
    bool valid = false; // a full evaluation ran and its result is saved
    std::string failure;
    unsigned long long saves = 0, restores = 0,
                       dropped = 0; // dropped: launches left out (all but the restored last one)
};

struct Api
{
    decltype(&NvAPI_D3D12_CreateCuModule) createModule = nullptr;
    decltype(&NvAPI_D3D12_CreateCuFunction) createFunction = nullptr;
    decltype(&NvAPI_D3D12_LaunchCuKernelChain) launch = nullptr;
    decltype(&NvAPI_D3D12_DestroyCuModule) destroyModule = nullptr;
    decltype(&NvAPI_D3D12_DestroyCuFunction) destroyFunction = nullptr;
};

struct DeviceKernel
{
    NVDX_ObjectHandle module = nullptr, function = nullptr;
    bool failed = false;
};

inline thread_local Saved* t_feature = nullptr;
inline thread_local bool t_skip = false;
inline thread_local bool t_save = false; // this evaluation keeps a copy of its ViT result for a later reused one
inline std::mutex g_mutex;
inline std::map<ID3D12Device*, DeviceKernel> g_kernels;

inline bool LoadApi(Api& a)
{
    const QueryFn q = DriverQuery();

    if (!q)
        return false;

    a.createModule = reinterpret_cast<decltype(a.createModule)>(q(0xad1a677d));
    a.createFunction = reinterpret_cast<decltype(a.createFunction)>(q(0xe2436e22));
    a.launch = reinterpret_cast<decltype(a.launch)>(q(0x24973538));
    a.destroyModule = reinterpret_cast<decltype(a.destroyModule)>(q(0x41c65285));
    a.destroyFunction = reinterpret_cast<decltype(a.destroyFunction)>(q(0xdf295ea6));
    return a.createModule && a.createFunction && a.launch && a.destroyModule && a.destroyFunction;
}

inline void UavBarrier(ID3D12GraphicsCommandList* l)
{
    D3D12_RESOURCE_BARRIER b {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    l->ResourceBarrier(1, &b);
}

// One copy of `bytes` bytes (a multiple of 16) from VA `src` to VA `dst`, with a UAV barrier on each side.
inline bool Copy(ID3D12GraphicsCommandList* l, ID3D12Device* dev, uint64_t dst, uint64_t src, uint64_t bytes)
{
    Api api;

    if (!LoadApi(api))
        return false;

    NVDX_ObjectHandle fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        DeviceKernel& k = g_kernels[dev];

        if (k.failed)
            return false;

        if (!k.function)
        {
            if (api.createModule(dev, DlssNrVitCopyKernel::fatbin, (NvU32) sizeof DlssNrVitCopyKernel::fatbin,
                                 &k.module) != NVAPI_OK ||
                api.createFunction(dev, k.module, "nr_vit_copy16", &k.function) != NVAPI_OK)
            {
                if (k.module)
                    api.destroyModule(dev, k.module);

                k = {};
                k.failed = true;
                return false;
            }
        }

        fn = k.function;
    }

    struct
    {
        uint64_t dst, src, n;
    } p { dst, src, bytes / 16 };
    NVAPI_CU_KERNEL_LAUNCH_PARAMS lp {};
    lp.hFunction = fn;
    lp.gridDim = { (NvU32) std::min<uint64_t>((p.n + 255) / 256, 1024), 1, 1 };
    lp.blockDim = { 256, 1, 1 };
    lp.pParams = &p;
    lp.paramSize = sizeof p;
    UavBarrier(l);
    const bool ok = api.launch(l, &lp, 1) == NVAPI_OK;
    UavBarrier(l);
    return ok;
}

// After the GPU can no longer run lists that used this device's copy kernel.
inline void ReleaseDevice(ID3D12Device* dev)
{
    Api api;
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = g_kernels.find(dev);

    if (it == g_kernels.end())
        return;

    if (it->second.module && LoadApi(api))
    {
        if (it->second.function)
            api.destroyFunction(dev, it->second.function);

        api.destroyModule(dev, it->second.module);
    }

    g_kernels.erase(it);
}

// Around one evaluation of one feature. `skip` is honoured only when a full evaluation's result is saved. `save`: a
// computed run copies its result for a later reused evaluation (not asked for when Reuse is off, so Reuse off costs
// nothing).
inline void Begin(Saved* f, bool skip, bool save)
{
    t_feature = f;
    t_skip = skip && f && f->valid;
    t_save = save && !t_skip;
}

inline bool Skipping() { return t_skip; }

inline void End()
{
    t_feature = nullptr;
    t_skip = false;
    t_save = false;
}

// The launch parameters of cc_vit_1d_repack_1d_to_2d: {u64 src, u64 dst, u32 rows, u32 cols}. The 2-D result is rows x
// cols tokens x 1024 bytes (checked against the host's plan: tensor "tile 6 1024" = R6 * C6 * 1024 bytes).
inline const char* CheckOutput(const NVAPI_CU_KERNEL_LAUNCH_PARAMS* k, uint64_t& dst, uint64_t& bytes)
{
    struct P
    {
        uint64_t src, dst;
        uint32_t rows, cols;
    } p {};

    if (!k || !k->pParams || k->paramSize != sizeof p)
        return "unexpected parameters of the ViT run's last kernel";

    memcpy(&p, k->pParams, sizeof p);
    const uint64_t tokens = (uint64_t) p.rows * p.cols;

    if (p.dst == 0 || (p.dst & 15) != 0 || tokens == 0 || tokens > 16384)
        return "unexpected size or place of the ViT output";

    dst = p.dst;
    bytes = tokens * 1024;
    return nullptr;
}

inline bool IsVit(const char* name) { return name && strncmp(name, "cc_vit_1d_", 10) == 0; }

// The host calls this for every launch it records (NrPassBorrow::SubmitOwned, below in shim.cpp).
inline NvAPI_Status Submit(NrFourBitPlan::Launch submit, const char* name, ID3D12GraphicsCommandList* l,
                           const NVAPI_CU_KERNEL_LAUNCH_PARAMS* k, NvU32 n)
{
    Saved* f = t_feature;

    if (!f || !IsVit(name))
        return submit(l, k, n);

    const bool last = strncmp(name + 10, "repack_1d_to_2d", 15) == 0;
    ComPtr<ID3D12Device> dev;

    if (t_skip)
    {
        if (!last)
        {
            ++f->dropped;
            return NVAPI_OK; // the run's other launches are left out
        }

        uint64_t dst = 0, bytes = 0;

        if (CheckOutput(k, dst, bytes) || dst != f->dst || bytes != f->bytes || !f->buffer ||
            FAILED(l->GetDevice(IID_PPV_ARGS(&dev))) ||
            !Copy(l, dev.Get(), dst, f->buffer->GetGPUVirtualAddress(), bytes))
        {
            // 41 launches are already left out: this evaluation cannot be completed
            f->failure = "the saved ViT output could not be restored";
            f->valid = false;
            return NVAPI_ERROR;
        }

        ++f->restores;
        return NVAPI_OK;
    }

    const NvAPI_Status r = submit(l, k, n);

    if (r != NVAPI_OK || !last)
        return r;

    // A computed run keeps a copy of its 2-D result when asked to. A failure here only means the next evaluation is
    // computed too.
    f->valid = false;

    if (!t_save)
        return r;

    uint64_t dst = 0, bytes = 0;

    if (const char* why = CheckOutput(k, dst, bytes))
    {
        f->failure = why;
        return r;
    }

    if (FAILED(l->GetDevice(IID_PPV_ARGS(&dev))))
        return r;

    // A host has one size for life, so the size never changes; if it did, an earlier list may still read the old
    // buffer, so it is not replaced
    if (f->buffer && f->bytes != bytes)
    {
        f->failure = "the ViT output changed size";
        return r;
    }

    if (!f->buffer)
    {
        D3D12_HEAP_PROPERTIES hp {};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC d {};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = bytes;
        d.Height = 1;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.SampleDesc.Count = 1;
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        ComPtr<ID3D12Resource> nb;

        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                nullptr, IID_PPV_ARGS(&nb))))
        {
            f->failure = "no memory for the saved ViT output";
            return r;
        }

        f->buffer = nb;
        f->bytes = bytes;
    }

    if (!Copy(l, dev.Get(), f->buffer->GetGPUVirtualAddress(), dst, bytes))
    {
        f->failure = "the ViT output could not be saved";
        return r;
    }

    f->dst = dst;
    f->valid = true;
    ++f->saves;
    return r;
}
} // namespace Reuse
} // namespace NrEngine
