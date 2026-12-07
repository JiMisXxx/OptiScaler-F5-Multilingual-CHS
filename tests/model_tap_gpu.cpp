// GPU test for the model tap's readout kernel (dlssnr/ModelTapKernel.h) on a real NVIDIA GPU through NvAPI's D3D12 CUDA interop. Not in CI
// (needs an NVIDIA GPU and nvapi64.dll). No NVIDIA model file is involved: the tensor is written by a stand-in kernel of our own.
//
//   1. exact:    tensor bytes made on the CPU (random fp8 values, the model's layout), our kernel run through NvAPI, scores compared with
//                the CPU reference (ModelTapCore.h) -> must agree to float rounding.
//   2. barrier:  a stand-in writer fills the whole tensor with 1.0, but its second half only after a long spin. Our kernel is launched right
//                behind it on the same command list, once WITHOUT and once WITH a UAV barrier in between, as the tap does. With the barrier
//                every score must be complete. Without it the dispatches may overlap and the second half is torn; if this GPU happens to
//                serialise them the test says so (the barrier case is still checked). The barrier case failing is a FAIL.
//
// Build: cl /nologo /std:c++20 /EHsc /W4 /D_CRT_SECURE_NO_WARNINGS tests\model_tap_gpu.cpp /Fe:model_tap_gpu.exe d3d12.lib dxguid.lib
// Run:   model_tap_gpu.exe        (exit code 0 = pass, 3 = no NVIDIA GPU / NvAPI: not run)
#include <windows.h>
#include <d3d12.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../OptiScaler/dlssnr/ModelTapCore.h"
#include "../OptiScaler/dlssnr/ModelTapData.h"
#include "../OptiScaler/dlssnr/ModelTapKernel.h"

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxguid.lib")

struct NvDim3
{
    unsigned x, y, z;
};
struct NvLaunch
{
    void* fn;
    NvDim3 grid, block;
    unsigned smem;
    const void* params;
    unsigned paramSize;
};
struct NvUavInfo
{
    unsigned version, surfaceHandle;
    unsigned long long va, size, flags;
};
#pragma pack(push, 1)
struct ReadParams
{
    unsigned long long src, dst;
    unsigned ntok, nfrag;
    float bias, gain;
    float w[256];
};
struct WriteParams
{
    unsigned long long dst;
    unsigned chunks;
    unsigned pad;
    unsigned long long spin;
};
#pragma pack(pop)

// Stand-in writer: one thread per 16 bytes, writes 0x38 (fp8 1.0) everywhere; chunks in the upper half of the tensor wait `spin` clock ticks first.
static const char* kWriterPtx = R"PTX(
.version 7.0
.target sm_75
.address_size 64
.visible .entry slow_writer(.param .u64 p_dst, .param .u32 p_chunks, .param .u32 p_pad, .param .u64 p_spin)
{
    .reg .pred %p, %q;
    .reg .b32 %t, %bx, %bd, %tx, %n, %half;
    .reg .b64 %dst, %a, %spin, %c0, %c1, %w, %t64;
    ld.param.u64 %dst, [p_dst];
    ld.param.u32 %n, [p_chunks];
    ld.param.u64 %spin, [p_spin];
    mov.u32 %bx, %ctaid.x;
    mov.u32 %bd, %ntid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %t, %bx, %bd, %tx;
    setp.ge.u32 %p, %t, %n;
    @%p bra done;
    shr.u32 %half, %n, 1;
    setp.lt.u32 %q, %t, %half;
    @%q bra write;
    mov.u64 %c0, %clock64;
wait:
    mov.u64 %c1, %clock64;
    sub.u64 %w, %c1, %c0;
    setp.lt.u64 %p, %w, %spin;
    @%p bra wait;
write:
    cvt.u64.u32 %t64, %t;
    shl.b64 %t64, %t64, 4;
    add.u64 %a, %dst, %t64;
    mov.u64 %w, 0x3838383838383838;
    st.global.u64 [%a], %w;
    st.global.u64 [%a+8], %w;
done:
    ret;
}
)PTX";

static ID3D12Device* dev;
static ID3D12CommandQueue* q;
static ID3D12CommandAllocator* al;
static ID3D12GraphicsCommandList* cl;
static ID3D12Fence* fence;
static UINT64 fv;
static HANDLE ev;
static HRESULT Flush()
{
    cl->Close();
    ID3D12CommandList* l[] = { cl };
    q->ExecuteCommandLists(1, l);
    q->Signal(fence, ++fv);
    if (fence->GetCompletedValue() < fv)
    {
        fence->SetEventOnCompletion(fv, ev);
        WaitForSingleObject(ev, 20000);
    }
    al->Reset();
    cl->Reset(al, nullptr);
    return dev->GetDeviceRemovedReason();
}
static D3D12_RESOURCE_DESC BufDesc(UINT64 n, D3D12_RESOURCE_FLAGS f)
{
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = n;
    d.Height = d.DepthOrArraySize = d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = f;
    return d;
}

int main()
{
    using namespace ModelTap;
    HMODULE nvapi = LoadLibraryA("nvapi64.dll");
    typedef void* (*QI)(unsigned);
    QI qi = nvapi ? (QI) GetProcAddress(nvapi, "nvapi_QueryInterface") : nullptr;
    if (!qi || FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev))))
    {
        std::printf("no nvapi64.dll or no D3D12 device: not run\n");
        return 3;
    }
    if (((int (*)()) qi(0x0150e828))() != 0) // NvAPI_Initialize
    {
        std::printf("NvAPI_Initialize failed: not run\n");
        return 3;
    }
    auto cmod = (int (*)(void*, const void*, unsigned, void**)) qi(0xad1a677d);
    auto cfn = (int (*)(void*, void*, const char*, void**)) qi(0xe2436e22);
    auto chain = (int (*)(void*, const NvLaunch*, unsigned)) qi(0x24973538);
    auto cap = (int (*)(void*, NvUavInfo*)) qi(0x6e5ea9db);
    if (!cmod || !cfn || !chain)
    {
        std::printf("NvAPI has no CUDA interop here: not run\n");
        return 3;
    }
    D3D12_COMMAND_QUEUE_DESC qd = {};
    dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al));
    dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al, nullptr, IID_PPV_ARGS(&cl));
    dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);

    // our readout kernel, joined from its pieces as the tap does
    std::string ptx;
    for (unsigned i = 0; i < ModelTapKernel::kPtxPieceCount; i++)
        ptx += ModelTapKernel::kPtxPieces[i];
    void *modR = nullptr, *fnR = nullptr, *modW = nullptr, *fnW = nullptr;
    int r1 = cmod(dev, ptx.data(), (unsigned) ptx.size(), &modR);
    int r2 = r1 == 0 ? cfn(dev, modR, "model_tap_read", &fnR) : -1;
    std::string wp = kWriterPtx;
    int r3 = cmod(dev, wp.data(), (unsigned) wp.size(), &modW);
    int r4 = r3 == 0 ? cfn(dev, modW, "slow_writer", &fnW) : -1;
    std::printf("modules: readout %d/%d, stand-in writer %d/%d\n", r1, r2, r3, r4);
    if (r1 || r2 || r3 || r4)
    {
        std::printf("RESULT: FAIL - the driver refused a module\n");
        return 1;
    }

    const unsigned rows = 72, cols = 128, ntok = rows * cols, nfrag = ntok / 32;
    const UINT64 tensorBytes = (UINT64) ntok * 256, scoreBytes = (UINT64) ntok * 4, scoreOff = (tensorBytes + 0xffff) & ~0xffffull,
                 total = scoreOff + ((scoreBytes + 0xffff) & ~0xffffull);
    D3D12_HEAP_PROPERTIES hpD = {}, hpU = {}, hpR = {};
    hpD.Type = D3D12_HEAP_TYPE_DEFAULT;
    hpU.Type = D3D12_HEAP_TYPE_UPLOAD;
    hpR.Type = D3D12_HEAP_TYPE_READBACK;
    ID3D12Resource *arena = nullptr, *up = nullptr, *rb = nullptr;
    auto d = BufDesc(total, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    dev->CreateCommittedResource(&hpD, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&arena));
    auto d2 = BufDesc(total, D3D12_RESOURCE_FLAG_NONE);
    dev->CreateCommittedResource(&hpU, D3D12_HEAP_FLAG_NONE, &d2, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up));
    dev->CreateCommittedResource(&hpR, D3D12_HEAP_FLAG_NONE, &d2, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb));
    if (!arena || !up || !rb)
    {
        std::printf("buffers not created\n");
        return 2;
    }
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 1;
    ID3D12DescriptorHeap* heap = nullptr;
    dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap));
    NvUavInfo info = {};
    info.version = (unsigned) sizeof info | (2u << 16);
    if (cap)
        cap(dev, &info);
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = DXGI_FORMAT_R32_TYPELESS;
    u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.NumElements = (UINT) (total / 4);
    u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    dev->CreateUnorderedAccessView(arena, nullptr, &u, heap->GetCPUDescriptorHandleForHeapStart());
    const unsigned long long va = arena->GetGPUVirtualAddress();
    std::printf("arena at 0x%llx, CaptureUAVInfo says 0x%llx (%s)\n", va, info.va, info.va == va ? "equal" : "DIFFERENT");

    float w[256];
    for (int k = 0; k < 256; k++)
        w[k] = ModelTapData::kWeights[LogicalOf(k)];
    auto readParams = [&]()
    {
        ReadParams p = {};
        p.src = va;
        p.dst = va + scoreOff;
        p.ntok = ntok;
        p.nfrag = nfrag;
        p.bias = ModelTapData::kBias;
        p.gain = ModelTapData::kGain;
        std::memcpy(p.w, w, sizeof w);
        return p;
    };
    auto fetch = [&](std::vector<float>& out)
    {
        D3D12_RESOURCE_BARRIER br = {};
        br.Transition.pResource = arena;
        br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        br.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        br.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        cl->ResourceBarrier(1, &br);
        cl->CopyBufferRegion(rb, 0, arena, scoreOff, scoreBytes);
        std::swap(br.Transition.StateBefore, br.Transition.StateAfter);
        cl->ResourceBarrier(1, &br);
        Flush();
        out.resize(ntok);
        void* m = nullptr;
        D3D12_RANGE rg = { 0, (SIZE_T) scoreBytes };
        rb->Map(0, &rg, &m);
        std::memcpy(out.data(), m, scoreBytes);
        D3D12_RANGE none = {};
        rb->Unmap(0, &none);
    };
    bool ok = true;

    // ---- 1. exact ----
    {
        std::vector<unsigned char> ten(tensorBytes);
        unsigned x = 12345;
        for (auto& b : ten)
        {
            x = x * 1664525u + 1013904223u;
            b = (unsigned char) (x >> 24);
            if ((b & 0x78) == 0x78)
                b &= 0xBF; // avoid the fp8 NaN codes (exponent and mantissa all ones)
        }
        unsigned char* m = nullptr;
        up->Map(0, nullptr, (void**) &m);
        std::memcpy(m, ten.data(), ten.size());
        std::memset(m + scoreOff, 0xEE, scoreBytes);
        up->Unmap(0, nullptr);
        cl->CopyBufferRegion(arena, 0, up, 0, total);
        D3D12_RESOURCE_BARRIER br = {};
        br.Transition.pResource = arena;
        br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        br.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        br.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        cl->ResourceBarrier(1, &br);
        Flush();
        ReadParams p = readParams();
        NvLaunch k = { fnR, { (ntok + 127) / 128, 1, 1 }, { 128, 1, 1 }, 0, &p, (unsigned) sizeof p };
        const int rc = chain(cl, &k, 1);
        std::vector<float> got;
        fetch(got);
        double mx = 0;
        size_t bad = 0;
        for (unsigned t = 0; t < ntok; t++)
        {
            const double ref = ReferenceScore(ten.data(), ntok, t, w, p.bias, p.gain), diff = std::fabs(got[t] - ref);
            if (!(diff == diff))
                bad++;
            else
                mx = (std::max)(mx, diff / (std::max)(1.0, std::fabs(ref)));
        }
        const bool good = rc == 0 && !bad && mx < 1e-4 && SUCCEEDED(dev->GetDeviceRemovedReason());
        std::printf("exact: launch %d, %u tokens, max relative difference to the CPU reference %.3g, non-finite %zu -> %s\n", rc, ntok, mx,
                    bad, good ? "PASS" : "FAIL");
        ok &= good;
    }

    // ---- 2. barrier ----
    {
        double want = ModelTapData::kBias;
        for (int k = 0; k < 256; k++)
            want += (double) w[k] * 1.0;
        auto run = [&](bool barrier, const char* label)
        {
            // clear the scores to a marker, then writer + (barrier) + reader on the same list
            unsigned char* m = nullptr;
            up->Map(0, nullptr, (void**) &m);
            std::memset(m, 0, tensorBytes);
            std::memset(m + scoreOff, 0xEE, scoreBytes);
            up->Unmap(0, nullptr);
            D3D12_RESOURCE_BARRIER br = {};
            br.Transition.pResource = arena;
            br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            br.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            br.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
            cl->ResourceBarrier(1, &br);
            cl->CopyBufferRegion(arena, 0, up, 0, total);
            std::swap(br.Transition.StateBefore, br.Transition.StateAfter);
            cl->ResourceBarrier(1, &br);
            Flush();
            WriteParams wpar = { va, ntok * 16, 0, 400ull * 1000 * 1000 }; // ~ 0.2 s of spin on the late half
            NvLaunch kw = { fnW, { (ntok * 16 + 127) / 128, 1, 1 }, { 128, 1, 1 }, 0, &wpar, (unsigned) sizeof wpar };
            ReadParams p = readParams();
            NvLaunch kr = { fnR, { (ntok + 127) / 128, 1, 1 }, { 128, 1, 1 }, 0, &p, (unsigned) sizeof p };
            int rc = chain(cl, &kw, 1);
            if (barrier)
            {
                D3D12_RESOURCE_BARRIER ub = {};
                ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                cl->ResourceBarrier(1, &ub);
            }
            rc |= chain(cl, &kr, 1);
            std::vector<float> got;
            fetch(got);
            size_t torn = 0, good = 0;
            for (unsigned t = 0; t < ntok; t++)
            {
                if (std::fabs(got[t] - want) < 1e-3)
                    good++;
                else
                    torn++;
            }
            std::printf("%s: launch %d, complete scores %zu, torn %zu of %u\n", label, rc, good, torn, ntok);
            return std::make_pair(rc == 0 ? torn : (size_t) ntok, SUCCEEDED(dev->GetDeviceRemovedReason()));
        };
        const auto without = run(false, "without a barrier");
        const auto with = run(true, "with a UAV barrier   ");
        const bool good = with.first == 0 && with.second;
        std::printf("barrier: %s; the case without a barrier was %s -> %s\n", good ? "every score complete with it" : "TORN WITH IT",
                    without.first ? "torn (the dispatches overlapped, the barrier is needed)" : "not torn on this GPU (inconclusive)",
                    good ? "PASS" : "FAIL");
        ok &= good;
    }
    std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
