#pragma once

// Reuse of the ViT bottleneck of NVIDIA's own DLSS-NR model.
//
// One NR evaluation launches its kernels on the game's command list: through NvAPI on D3D12, through
// VK_NVX_binary_import's vkCmdCuLaunchKernelNVX on Vulkan (one launch per call, see Filter::One). The ViT bottleneck
// (blocks 31-38, the coarsest and most stable level of the network) is one contiguous run of those launches, from
// cc_vit_1d_repack_2d_to_1d through cc_vit_1d_repack_1d_to_2d, and about a fifth of the evaluation. Leaving that run
// out on some frames leaves the previous frame's result in its output buffer, which the next kernel reads (on the plain
// set: in its 1-D result, see below).
//
// Why dropping the run is safe (checked on a real capture, fp8 kernels): the run's sync counters are referenced by no
// kernel outside it, so nothing that is kept can wait on something that was dropped; and its output buffer is written
// only by its last kernel. Anything that does not look like that turns the feature off for the session instead of
// guessing. The caller records a UAV barrier where a skipped run ends (before its kept last kernel on the plain set,
// see below), so the kernels on either side of the gap cannot overlap on the GPU.
//
// The plain fp16 kernels (used by some modified DLSS-NR DLLs) lay the network's memory out differently: the run's 2-D
// output, which the decoder reads, shares memory with an early full-size activation that is rewritten every evaluation.
// Only the run's 1-D result, the input of its last kernel (repack_1d_to_2d), keeps its own memory. So on that set a
// skipped run keeps its last kernel, which rebuilds the 2-D output from the kept 1-D result. That kernel takes only its
// source, its destination and two sizes (checked on a plain capture): it waits on no sync counter, so it can run
// without the rest of the run. The fp8 set drops it: there the 2-D output keeps its own memory, and nothing says the
// 1-D result does.
//
// Whether that 1-D result keeps its memory depends on the DLL: some plain builds keep it, and in others a decoder
// buffer starts inside it (checked on captures), so keeping the last kernel rebuilds from foreign data. Hence copy mode
// (Begin's `copySets`): for the kernel sets named there the caller keeps its own copy of the 2-D output, so the DLL's
// memory layout no longer matters. D3D12 uses it for the plain set (and the fp8 set when [DlssNr] VitReuseCopyFp8
// asks); Vulkan games (natively, and through the D3D12 bridge) for both sets, since on Vulkan the kept result was
// overwritten between frames on the fp8 set too (see DlssNrNative_Vk.cpp). A computed run asks for a save right after
// its last kernel; a skipped run drops its last kernel too and asks for a restore where it was. Only the decoder's
// first kernel reads the 2-D output (checked on 310.8 and 310.9 captures, both sets), so that copy is the whole state
// the decoder needs. A skipped run also needs the run's first launch to match the computed one (`sig`, from its
// parameters), so a moved or resized network is computed again instead of restored into the wrong place. One ViT run
// per evaluation: a second one in copy mode turns the feature off.
//
// This header is only the decision: which launch of an evaluation is dropped. It knows nothing about NvAPI, so
// tests/nr_vit_reuse_smoke.cpp exercises it on the host.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace DlssNrVitReuse
{
enum class Role : uint8_t
{
    None = 0, // any other kernel
    Start,    // first kernel of the ViT run
    Inner,    // any other kernel of the ViT run
    End,      // last kernel of the ViT run
};

// Names of both kernel variants (the fp8 ones carry a _fp8 suffix), so the plain fp16 kernels match too.
inline Role RoleOf(const char* name)
{
    constexpr char prefix[] = "cc_vit_1d_";
    constexpr size_t prefixLen = sizeof(prefix) - 1;

    if (name == nullptr || strncmp(name, prefix, prefixLen) != 0)
        return Role::None;

    const char* rest = name + prefixLen;

    if (strncmp(rest, "repack_2d_to_1d", 15) == 0)
        return Role::Start;

    if (strncmp(rest, "repack_1d_to_2d", 15) == 0)
        return Role::End;

    return Role::Inner;
}

// Which kernel set a kernel belongs to: the fp8 ones carry the _fp8 suffix, the plain fp16 ones (used by some modified DLSS-NR DLLs) do not.
// Each set has its own Reuse setting.
enum class KernelSet : uint8_t
{
    Unknown = 0, // no ViT run seen yet
    Fp8,
    Plain,
};

// Begin's `copySets`: which kernel sets reuse through the caller's copy (copy mode, see the top).
constexpr unsigned kCopyPlain = 1;
constexpr unsigned kCopyFp8 = 2;

inline unsigned CopyBit(KernelSet set) { return set == KernelSet::Plain ? kCopyPlain : set == KernelSet::Fp8 ? kCopyFp8 : 0; }

// The sets a frame reuses through the copy: always the plain set; the fp8 set on Vulkan, and on D3D12 only when
// [DlssNr] VitReuseCopyFp8 asks (otherwise a skipped fp8 run keeps the DLL's own result, as before)
inline unsigned CopySets(bool vulkan, bool copyFp8Asked)
{
    return kCopyPlain | (vulkan || copyFp8Asked ? kCopyFp8 : 0u);
}

inline KernelSet SetOf(const char* name)
{
    if (name == nullptr)
        return KernelSet::Unknown;

    constexpr char suffix[] = "_fp8";
    constexpr size_t suffixLen = sizeof(suffix) - 1;
    const size_t len = strlen(name);
    return len >= suffixLen && strcmp(name + len - suffixLen, suffix) == 0 ? KernelSet::Fp8 : KernelSet::Plain;
}

// Copy mode: the 2-D output named by the run's last launch (cc_vit_1d_repack_1d_to_2d[_fp8]), whose parameters are {u64 src, u64 dst,
// u32 rows, u32 cols}: rows x cols tokens x 1024 channels, fp16 on the plain set and fp8 on the fp8 set, one 32-bit word per thread
// (checked on 310.8 and 310.9 captures of both sets, both networks). That layout is checked against the launch's own thread count, the token
// count is capped and the place must be 16-byte aligned (the copy moves 16 bytes at a time), before anything is written into the DLL's
// memory. Returns why not, or nullptr with `dst` and `bytes` set.
inline const char* CheckOutput(const void* params, size_t size, uint64_t threads, KernelSet set, uint64_t& dst, uint64_t& bytes)
{
    struct Params
    {
        uint64_t src, dst;
        uint32_t rows, cols;
    } p {};

    if (params == nullptr || size != sizeof p)
        return "unexpected parameters of the ViT run's last kernel";

    memcpy(&p, params, sizeof p);
    const uint64_t tokens = (uint64_t) p.rows * p.cols;
    const uint64_t element = set == KernelSet::Plain ? 2 : 1;

    if (p.dst == 0 || (p.dst & 15) != 0 || tokens == 0 || tokens > 16384 || threads * 4 != tokens * 1024 * element)
        return "unexpected size or place of the ViT output";

    dst = p.dst;
    bytes = tokens * 1024 * element;
    return nullptr;
}

// Vulkan: a launch's parameters come as a CUDA "extra" list {1 (buffer pointer), buffer, 2 (&buffer size), &size, 0 (end)}. Scans at most
// `count` entries when the caller gives more than one (the model passes 1 and ends the list with 0). Returns false for anything else.
inline bool ExtraParams(const void* const* extras, uint32_t count, const void*& params, size_t& size)
{
    params = nullptr;
    size = 0;

    if (extras == nullptr)
        return false;

    const unsigned limit = count > 1 && count < 16 ? count : 16;
    unsigned i = 0;

    for (; i < limit; i += 2)
    {
        const uintptr_t key = (uintptr_t) extras[i];

        if (key == 0)
            break;

        if (i + 1 >= limit)
            return false;

        if (key == 1)
            params = extras[i + 1];
        else if (key == 2 && extras[i + 1] != nullptr)
            size = *static_cast<const size_t*>(extras[i + 1]);
        else
            return false;
    }

    return params != nullptr && size != 0;
}

// The ViT run's kernels by handle, from their names at creation (Vulkan: vkCreateCuFunctionNVX). A handle can come back
// for another kernel after a destroy that was never seen (a lost device abandons its kernels), so a create always
// replaces what the handle meant before, and a kernel outside the run is simply absent.
template <class Handle> class Kernels
{
  public:
    void Created(Handle handle, const char* name)
    {
        const Role role = RoleOf(name);
        std::lock_guard<std::mutex> lock(mutex_);

        if (role == Role::None)
            roles_.erase(handle);
        else
            roles_[handle] = { role, SetOf(name) };
    }

    void Destroyed(Handle handle)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        roles_.erase(handle);
    }

    void Clear()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        roles_.clear();
    }

    std::pair<Role, KernelSet> Find(Handle handle) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = roles_.find(handle);
        return it != roles_.end() ? it->second : std::pair { Role::None, KernelSet::Unknown };
    }

  private:
    mutable std::mutex mutex_;
    std::unordered_map<Handle, std::pair<Role, KernelSet>> roles_;
};

// Copy work the caller records for a run in copy mode, at the position Split / One reports (see the top).
enum class Copy : uint8_t
{
    None = 0,
    Save,    // right after the run's last kernel: copy its 2-D output into the caller's buffer
    Restore, // where the skipped last kernel was: copy the caller's buffer back into the 2-D output
};

// Feed it the launches of one model evaluation, in order, between Begin and End. One Filter serves every feature (every
// pass); the evaluation in progress belongs to the calling thread, so launches from any other thread pass untouched.
class Filter
{
  public:
    // Start of one model evaluation of `feature`. `every` is how often the run is computed (1 = always) for the fp8 kernel set,
    // `everyPlain` for the plain fp16 one (0 = the same as `every`); the run's first launch tells which set it is. `reset` forces it.
    // `slot` (the frame number; negative = none) anchors the cycle to the frame: a pass computes when slot % every == 0.
    // Every pass of a frame gets the same slot, so all passes compute on the same frame and all reuse on the next. Offsetting
    // each pass by its index (v0.1.19 pre-release) flickered on camera motion at 3 passes: a pass then built its bottleneck
    // on a pass that was reusing, so the picture used data two frames old, like every = 3.
    // The cycle is anchored to the frame, so a pass that had to start over (reset, lost cache) falls back into its own
    // phase on the next due frame. A pass never goes longer than every - 1 reused evaluations, anchored or not.
    // `copySets` (kCopyPlain, kCopyFp8): the kernel sets whose save and restore copies the caller records (copy mode, see the top); the
    // others keep their own rule (the plain set keeps the run's last kernel, the fp8 set drops it).
    void Begin(const void* feature, bool reset, unsigned every, long long slot = -1, unsigned everyPlain = 0, unsigned copySets = 0)
    {
        Ctx& c = ctx();
        c = Ctx {};
        c.active = true;
        c.key = feature;
        c.reset = reset;
        c.every = every < 1 ? 1 : every;
        c.everyPlain = everyPlain < 1 ? c.every : everyPlain;
        c.slot = slot;
        c.copySets = copySets;
    }

    bool Evaluating() const { return ctx().active; }
    const void* Feature() const { return ctx().key; } // of the evaluation in progress (the caller's copy is kept per feature)

    // True when this launch is to be dropped. Must be called for every launch of the evaluation, in order. `set` is the launch's
    // kernel set and `sig` a digest of its parameters; only the run's first launch uses them.
    bool Drop(Role role, KernelSet set = KernelSet::Fp8, uint64_t sig = 0)
    {
        Ctx& c = ctx();

        if (!c.active)
            return false;

        switch (role)
        {
        case Role::Start:
        {
            if (c.inRange) // a second start: not the order the checks were made for
            {
                c.anomaly = true;
                return c.skipping;
            }

            c.inRange = true;
            c.set = set;
            lastSet_ = set;

            const unsigned every = set == KernelSet::Plain ? c.everyPlain : c.every;

            // copy mode keeps one copy per feature: a second run in the same evaluation would overwrite it
            const bool copySet = (c.copySets & CopyBit(set)) != 0;

            if (copySet && c.runs > 0)
                c.anomaly = true;

            ++c.runs;
            c.copy = copySet && every > 1 && !disabled_ && !c.anomaly;
            c.sig = sig;
            std::lock_guard<std::mutex> lock(mutex_);
            Entry& e = entries_[c.key];
            const bool due = c.slot >= 0 && c.slot % every == 0;
            const bool sameRun = !c.copy || (e.copied && e.sig == sig);
            const bool skip = !disabled_ && every > 1 && e.valid && sameRun && !c.reset && !due && e.skips + 1 < every;

            if (skip)
            {
                ++e.skips;
                c.skipping = true;
                return true;
            }

            // computed in full: the cache is valid again only once the run has been seen to the end
            e.skips = 0;
            e.valid = false;
            e.copied = false;
            return false;
        }
        case Role::Inner:
            return c.inRange && c.skipping;

        case Role::End:
        {
            if (!c.inRange)
            {
                c.anomaly = true;
                return false;
            }

            c.inRange = false;

            if (c.skipping)
            {
                c.skipping = false;
                c.gap = true;
                ++reused_;

                if (c.copy)
                {
                    c.pending = Copy::Restore; // in its place: the caller's copy of the 2-D output
                    ++restored_;
                    return true;
                }

                return c.set != KernelSet::Plain; // the plain set keeps it: it rebuilds the 2-D output (see the top)
            }

            std::lock_guard<std::mutex> lock(mutex_);
            Entry& e = entries_[c.key];
            e.valid = true;
            ++computed_;

            if (c.copy)
            {
                e.copied = true;
                e.sig = c.sig;
                c.pending = Copy::Save;
            }

            return false;
        }
        default:
            // Another kernel in the middle of a skipped run. It is kept (it is not ours to remove), the rest of the run is
            // still dropped so nothing waits on a half-dropped chain, and the feature goes off afterwards.
            if (c.skipping)
                c.anomaly = true;

            return false;
        }
    }

    // True once, right after the Drop call for the last launch of a skipped run, whether that launch was dropped or kept: the
    // caller's barrier goes where that launch is (before it when it is kept).
    bool TakeGap()
    {
        Ctx& c = ctx();
        const bool gap = c.gap;
        c.gap = false;
        return gap;
    }

    // True once, right after the Drop call that asked for it: the copy to record (see Copy). A restore goes where the barrier goes, a
    // save right after the run's last kernel.
    Copy TakeCopy()
    {
        Ctx& c = ctx();
        const Copy copy = c.pending;
        c.pending = Copy::None;
        return copy;
    }

    // One launch call of the evaluation: `kept` gets the launches that go out, in order. `gap` is where in `kept` the barrier goes
    // (the last launch of a skipped run was there, or is there when it is kept), or -1 when that launch was not in this call.
    // True when the call needs that treatment (something dropped, or a barrier or copy to record); false = launch the call unchanged.
    // `roleOf(launch)` gives a launch's std::pair<Role, KernelSet>, `sigOf(launch)` the digest Drop takes. In copy mode `copy` says which
    // copy goes at `copyAt` in `kept` (a restore: at `gap`; a save: right after the run's last kernel), and `copyFrom` is the index in
    // `launches` of that last kernel, whose parameters name the 2-D output.
    template <class T, class RoleOfLaunch, class SigOfLaunch>
    bool Split(const T* launches, size_t count, RoleOfLaunch roleOf, SigOfLaunch sigOf, std::vector<T>& kept, std::ptrdiff_t& gap,
               Copy& copy, std::ptrdiff_t& copyAt, std::ptrdiff_t& copyFrom)
    {
        bool any = false;

        for (size_t i = 0; i < count; ++i)
        {
            const std::pair<Role, KernelSet> rs = roleOf(launches[i]);
            const bool drop = Drop(rs.first, rs.second, rs.first == Role::Start ? sigOf(launches[i]) : 0);

            if (TakeGap())
            {
                any = true;
                gap = (std::ptrdiff_t) kept.size();
            }

            if (drop)
                any = true;
            else
                kept.push_back(launches[i]);

            if (const Copy pending = TakeCopy(); pending != Copy::None)
            {
                any = true;
                copy = pending;
                copyAt = (std::ptrdiff_t) kept.size(); // a restore: the dropped kernel's place; a save: after the kept one
                copyFrom = (std::ptrdiff_t) i;
            }
        }

        return any;
    }

    // Without copy mode (Begin's copySets 0) no copy is ever asked for.
    template <class T, class RoleOfLaunch>
    bool Split(const T* launches, size_t count, RoleOfLaunch roleOf, std::vector<T>& kept, std::ptrdiff_t& gap)
    {
        Copy copy = Copy::None;
        std::ptrdiff_t copyAt = -1, copyFrom = -1;
        return Split(launches, count, roleOf, [](const T&) { return uint64_t(0); }, kept, gap, copy, copyAt, copyFrom);
    }

    // One launch per call, as Vulkan's vkCmdCuLaunchKernelNVX does: whether to record the barrier before it (or, when
    // it is dropped, where it would have been) and whether it goes out. The same decisions as Split over the same
    // launches.
    // In copy mode `copy` is the copy to record with this launch: a save right after it, a restore in its place (with the barrier).
    struct Single
    {
        bool barrier = false;
        bool launch = true;
        Copy copy = Copy::None;
    };

    Single One(Role role, KernelSet set, uint64_t sig = 0)
    {
        Single s;
        s.launch = !Drop(role, set, sig);
        s.barrier = TakeGap();
        s.copy = TakeCopy();
        return s;
    }

    // End of the evaluation. False when what was launched did not look like the expected order; the feature is then off
    // for the rest of the session.
    bool End()
    {
        Ctx& c = ctx();

        if (!c.active)
            return true;

        if (c.inRange)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            entries_[c.key].valid = false;
        }

        const bool wellFormed = !c.inRange && !c.anomaly;

        if (!wellFormed)
            disabled_ = true;

        c = Ctx {};
        return wellFormed;
    }

    // The caller could not record a copy that was asked for: no kept result can be trusted, and the feature goes off for the session.
    void Disable(const char* reason)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
        reason_ = reason ? reason : "";
        disabled_ = true;
    }

    // The modules were destroyed: no cached result can be trusted any more.
    void Clear()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
    }

    // A different kernel set was latched: the kernels are learned again, so what turned Reuse off for the old ones is
    // forgotten (it is safe: nothing kept is trusted, and a copy that cannot be recorded turns it off again)
    void Reenable()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
        reason_.clear();
        disabled_ = false;
    }

    bool Disabled() const { return disabled_; }
    KernelSet LastSet() const { return lastSet_; } // the kernel set of the last ViT run seen (the copy's, during a copy)
    unsigned long long Computed() const { return computed_; }
    unsigned long long Reused() const { return reused_; }
    unsigned long long Restored() const { return restored_; } // reused evaluations served from the caller's copy (copy mode)

    std::string Status() const
    {
        char buf[160];

        if (disabled_)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return "off for this session (" + (reason_.empty() ? std::string("unexpected NR launch order") : reason_) + ")";
        }

        snprintf(buf, sizeof buf, "computed %llu, reused %llu (%llu from a copy)", (unsigned long long) computed_,
                 (unsigned long long) reused_, (unsigned long long) restored_);
        return buf;
    }

  private:
    struct Entry
    {
        bool valid = false;  // the output buffer holds a complete result
        unsigned skips = 0;  // consecutive evaluations that reused it
        bool copied = false; // copy mode: the caller saved that result
        uint64_t sig = 0;    // copy mode: the digest of the run's first launch when it was saved
    };

    struct Ctx
    {
        bool active = false;
        const void* key = nullptr;
        bool reset = false;
        unsigned every = 1;
        unsigned everyPlain = 1;
        long long slot = -1;
        bool inRange = false;
        bool skipping = false;
        bool anomaly = false;
        bool gap = false;                   // see TakeGap
        KernelSet set = KernelSet::Unknown; // of the run in progress
        unsigned copySets = 0;              // see Begin
        bool copy = false;                  // the run in progress is in copy mode
        unsigned runs = 0;                  // ViT runs started in this evaluation
        uint64_t sig = 0;                   // of the run in progress
        Copy pending = Copy::None;          // see TakeCopy
    };

    static Ctx& ctx()
    {
        static thread_local Ctx c;
        return c;
    }

    mutable std::mutex mutex_;
    std::unordered_map<const void*, Entry> entries_;
    std::string reason_; // why Disable turned it off
    std::atomic<bool> disabled_ { false };
    std::atomic<KernelSet> lastSet_ { KernelSet::Unknown };
    std::atomic<unsigned long long> computed_ { 0 };
    std::atomic<unsigned long long> reused_ { 0 };
    std::atomic<unsigned long long> restored_ { 0 };
};
} // namespace DlssNrVitReuse
