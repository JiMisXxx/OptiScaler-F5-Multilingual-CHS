#pragma once

// Model tap, the part that is plain logic (no Windows, no GPU, so tests/model_tap_core_smoke.cpp runs it): how the
// model's kernels are recognised, how a tensor of the model is laid out, and the state machine that decides when our
// readout may run and when it must stay off.
//
// What the tap does: while the Neural Rendering model runs, one of its tensors (the decoder's 1/16 stage output, 256
// channels, one fp8 byte per value) is read by a small kernel of ours, right after the kernel that writes it, into a
// score buffer: one skin score per token. See ModelTap.h for the GPU side. This file decides, from the launches it is
// shown, whether that is safe.
//
// The rule that shapes everything here: anything unexpected means "do nothing this time", one log line per reason, and
// a run of failures switches the reader off for that model file. A launch is acted on only after its evaluation shape
// has been seen LearnCount times with the expected follower, because the follower is only known afterwards.
//
// Tested kernel sets: the reader puts a barrier between kernels that hand work to each other through flags of their
// own, and that is proven only on the kernels listed in the profile table (ModelTapProfiles.h). A shape whose kernel
// set (KernelSetHash below) is on that list, with the stock weight records, is a verified read. Any other shape that
// passes the structural checks is read as well while [DlssNr] ModelSkinMaskAnyModel is on (the default), tagged
// "unverified model": it must also launch its writer where the guessed network does (profile table), else it is taken
// as an unknown network and not read. With the option off an unlisted set is learned but never read. The log gives the
// hash either way so it can be added after a test run.
//
// Passes: with several Neural Rendering passes in one frame (Pass2Preset / Pass3Preset) every pass is a feature of its
// own with its own tensor address, so the address alternates A, B, A, B on the same model file. The glue names the pass
// of every launch; the address, the slot check and the score buffer are kept per pass.
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ModelTapProfiles.h"

namespace ModelTap
{
enum class Kind : unsigned char
{
    Other = 0,
    Clear,    // counter clear at the start of an evaluation
    Up256,    // 256-channel upsample of the decoder
    Chain256, // chained 256-channel block
    Writer,   // writes the 1/16 stage output (the tensor we read)
    Reader,   // 128-channel upsample, the next launch after the writer, reading the same pointer
    Post,     // end of the evaluation
    Pre,      // start of the evaluation
};

struct FnInfo
{
    Kind kind = Kind::Other;
    unsigned char elem = 1;          // bytes per value: 1 = the fp8 kernels, 2 = the plain fp16 ones
    bool cc = false;                 // one of the model's kernels at all
    unsigned char mod = 0;           // index of the model file that made it (0 = unknown)
    unsigned long long nameHash = 0; // FNV-1a of the kernel's name (stable across runs, unlike the function handle)
};

inline unsigned long long NameHash(const char* s)
{
    unsigned long long h = 1469598103934665603ull;
    for (; *s; ++s)
    {
        h ^= (unsigned char) *s;
        h *= 1099511628211ull;
    }
    return h;
}

inline bool EndsWith(const char* s, const char* e)
{
    const size_t a = std::strlen(s), b = std::strlen(e);
    return a >= b && !std::strcmp(s + a - b, e);
}

// The kind of a kernel from its name (names look like "cc_..._fused_swin_<heads>h_<channels>_<n>_<role>[_fp8]")
inline FnInfo Classify(const char* n)
{
    FnInfo f;
    if (!n || std::strncmp(n, "cc_", 3))
        return f;
    f.cc = true;
    f.nameHash = NameHash(n);
    f.elem = EndsWith(n, "_fp8") ? 1 : 2;
    if (!std::strcmp(n, "cc_cb_clear"))
    {
        f.kind = Kind::Clear;
        f.elem = 1;
        return f;
    }
    if (std::strstr(n, "_post_block_"))
    {
        f.kind = Kind::Post;
        return f;
    }
    if (std::strstr(n, "_pre_block_"))
    {
        f.kind = Kind::Pre;
        return f;
    }
    const char* s = std::strstr(n, "_fused_swin_");
    if (!s)
        return f;
    s += 12;
    int heads = 0, ch = 0, nn = 0, used = 0;
    if (std::sscanf(s, "%dh_%d_%d_%n", &heads, &ch, &nn, &used) < 3 || !used)
        return f;
    const char* role = s + used;
    if (ch == 256 && !std::strncmp(role, "outview", 7))
        f.kind = Kind::Writer;
    else if (ch == 256 && !std::strncmp(role, "upsample", 8))
        f.kind = Kind::Up256;
    else if (ch == 256 && !std::strncmp(role, "chained", 7))
        f.kind = Kind::Chain256;
    else if (ch == 128 && !std::strncmp(role, "upsample", 8))
        f.kind = Kind::Reader;
    return f;
}

// ---- tensor layout ("low view", one fp8 e4m3 byte per value) ----
// The tensor holds 16 channel tiles of 16 bytes per token. Tile ct of token t sits at
//   ((ct * nfrag + (t >> 5)) * 512 + (t & 31) * 16) + j        (nfrag = ntok / 32, j = channel within the tile)
// so 32 tokens form a fragment of 512 bytes per tile. Token grids that are not a multiple of 128 wide still use raster
// order in fragments of 32.
inline size_t ByteIndex(unsigned ntok, unsigned t, unsigned bufferChannel)
{
    const size_t nfrag = ntok / 32, ct = bufferChannel >> 4, j = bufferChannel & 15;
    return (ct * nfrag + (t >> 5)) * 512 + (size_t) (t & 31) * 16 + j;
}

// The plain fp16 form of the same tensor (kernels without the _fp8 suffix, used by some modified DLSS-NR DLLs): the
// same tile scheme with 8 two-byte values per 16-byte tile, so 32 channel tiles per token, and the same channel
// permutation applied to the buffer channel index. This was assumed, not seen on a capture, and it held in a game run:
// on such a model (Model A) the mask was judged as good as with the stock one. A different layout would give a wrong
// mask; the plausibility rule (DlssNr_SkinPlausible.h) catches noise and scrambled token order, not a channel mix-up.
inline size_t ByteIndex16(unsigned ntok, unsigned t, unsigned bufferChannel)
{
    const size_t nfrag = ntok / 32, ct = bufferChannel >> 3, j = bufferChannel & 7;
    return (ct * nfrag + (t >> 5)) * 512 + (size_t) (t & 31) * 16 + j * 2;
}

inline float DecodeF16(unsigned short h)
{
    const unsigned s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0)
        v = std::ldexp((float) m, -24);
    else if (e == 31)
        v = m ? 0.f : 65504.f; // the kernel's cvt gives inf/NaN; the readout never sees them from a model
    else
        v = std::ldexp((float) (m + 1024), (int) e - 25);
    return s ? -v : v;
}

// Buffer channel index -> logical channel (the readout weights are stored in logical order, the kernel gets them in
// buffer order)
inline int LogicalOf(int k)
{
    const int j = k & 31;
    const int c5 = (j & 1) | (((j >> 2) & 1) << 1) | (((j >> 3) & 1) << 2) | (((j >> 1) & 1) << 3) | (j & 16);
    return 32 * (k >> 5) + c5;
}

// fp8 e4m3 (bias 7, no infinity) the way the kernel decodes it: +-m * 2^(e - 10) with m = 8 + mantissa (normal) or
// mantissa (subnormal)
inline float DecodeE4M3(unsigned char b)
{
    unsigned m = b & 7, e = (b >> 3) & 15;
    if (e != 0)
        m += 8;
    e = (std::max) (e, 1u);
    float v = (float) m;
    for (unsigned i = e; i < 10; i++)
        v *= 0.5f;
    for (unsigned i = 10; i < e; i++)
        v *= 2.0f;
    return (b & 0x80) ? -v : v;
}

// The score of one token, as the kernel computes it (weights in buffer channel order; same order of additions, plain
// multiply-add)
inline float ReferenceScore(const unsigned char* tensor, unsigned ntok, unsigned t, const float* wBuffer, float bias,
                            float gain)
{
    float acc = 0.f;
    for (unsigned k = 0; k < 256; k++)
        acc += DecodeE4M3(tensor[ByteIndex(ntok, t, k)]) * wBuffer[k];
    return acc * gain + bias;
}

// The same for the fp16 form
inline float ReferenceScore16(const unsigned char* tensor, unsigned ntok, unsigned t, const float* wBuffer, float bias,
                              float gain)
{
    float acc = 0.f;
    for (unsigned k = 0; k < 256; k++)
    {
        unsigned short h;
        std::memcpy(&h, tensor + ByteIndex16(ntok, t, k), 2);
        acc += DecodeF16(h) * wBuffer[k];
    }
    return acc * gain + bias;
}

// ---- why the reader does not run ----
enum Reason : unsigned char
{
    R_NONE = 0,
    R_PARAMSIZE,
    R_GRID,
    R_GRIDLAUNCH,
    R_RANGE,
    R_FP16,
    R_MULTI,
    R_NOWEIGHTS,
    R_MODULE,
    R_BUFFERS,
    R_FOLLOWER,
    R_TWOWRITERS,
    R_BLOCKS,
    R_SLOT,
    R_FAULT,
    R_NOWRITER,
    R_NODEVICE,
    R_CHAINEX,
    R_LAUNCHFAIL,
    R_TOKENS,
    R_UNKNOWNMOD,
    R_BARRIER,
    R_DEVICE,
    R_ALIGN,
    R_PASSES,
    R_NOVIEWHOOK,
    R_COUNT
};
inline const char* ReasonText(Reason r)
{
    static const char* t[R_COUNT] = {
        "",
        "writer launch has an unexpected parameter size",
        "token grid in the writer's parameters is out of bounds",
        "writer's launch grid does not agree with its token grid",
        "tensor does not lie inside an address range the model was seen to obtain",
        "our readout kernel for plain fp16 tensors could not be made: plain FP16 models are not read (the stock fp8 "
        "reader is not affected)",
        "several kernels in one NvAPI call: the reader needs one launch per call",
        "no readout for a loaded model file",
        "our kernel module could not be created on this GPU / driver",
        "our buffers could not be created",
        "the launch after the writer is not the 128-channel upsample reading the same pointer",
        "more than one writer-like launch in one evaluation",
        "the 1/16 decoder stage does not have the block count of a network the reader knows (main or small): no "
        "readout for it",
        "the tensor address keeps changing within one pass (a second evaluation slot, or the model re-creating its "
        "buffers): reads are skipped until it holds still",
        "a fault inside the tap's own code",
        "an evaluation ended without the writer launch",
        "no D3D12 device from the command list",
        "the model launches through the Ex chain call: not handled",
        "launching our kernel failed",
        "token count is not a multiple of 32: layout unknown",
        "the model file that made these kernels could not be told (no model DLL frame on the call stack: they are not "
        "a "
        "model file's)",
        "a barrier could not be recorded on the command list",
        "the command list belongs to another device than our buffers",
        "the tensor address is not 16-byte aligned: our kernel's loads would fault",
        "more passes than the tap serves",
        "the view-creation hook is not in place yet (the model's buffer ranges are unknown): waiting, not a failure",
    };
    return r < R_COUNT ? t[r] : "";
}

// The writer's launch as the tracker sees it
struct Launch
{
    unsigned long long fn = 0; // the function handle (stands for the kernel's name)
    unsigned gx = 1, gy = 1, gz = 1;
    const void* params = nullptr;
    unsigned paramSize = 0;
    int pass =
        0; // Neural Rendering pass of the evaluation this launch belongs to (0..kPasses-1; -1 = more than served)
};

// What the tracker needs to know from outside. All calls come from the launching thread.
struct Host
{
    virtual ~Host() = default;
    // Copies n bytes of the game's memory (a guarded read: false when it cannot be read)
    virtual bool Copy(void* dst, const void* src, size_t n) = 0;
    // The tensor [p, p + bytes) lies inside an address range the model was seen to obtain. `newestOnly`: only the
    // newest range that contains p may decide (ranges of buffers the model freed stay in the list, and a new smaller
    // arena can sit inside an old big one): asked for reads that are not verified
    virtual bool InKnownRange(unsigned long long p, unsigned long long bytes, bool newestOnly) = 0;
    virtual bool ViewHookUp() { return true; } // the buffer ranges can be learned at all
    virtual int Weights(int mod) = 0;          // 0 not looked up yet, 1 ready, -1 none for this model file
    virtual bool OwnReady() = 0;               // our module and buffers exist
    virtual unsigned long long NowMs() = 0;
    virtual void Log(const char* line) = 0;
    virtual const char* ModId(int mod) = 0;
    // The model file for log lines that must stay short: its name without the folder
    virtual const char* ModName(int mod) { return ModId(mod); }
};

struct Action
{
    bool read = false; // launch our kernel now
    int mod = 0, pass = 0;
    int net = 0;           // which network's readout: 0 = the main network (Model A), 1 = the small one (Model B)
    bool verified = false; // a kernel set on the table AND the stock weight records: the read is of a verified model
    unsigned long long set = 0; // the kernel set of the evaluation shape (KernelSetHash)
    int elem = 1;          // bytes per value of the tensor: 1 = fp8 (stock kernels), 2 = fp16 (plain fp16 kernels)
    unsigned long long src = 0;
    unsigned ntok = 0, rows = 0, cols = 0;
};

// The kernel set of an evaluation shape, as a number: FNV-1a over the distinct names of the kernels launched from the
// counter clear up to the follower (each name as the 8 bytes of its own FNV-1a hash, in ascending order), then the
// writer's and the follower's parameter sizes. Distinct names, not launch order or count, so the evaluation with the
// bottleneck reused (fewer launches) and the full one give the same number when they use the same kernels. 0 means "too
// many names to tell", never allowed.
inline unsigned long long KernelSetHash(const unsigned long long* names, int n, bool overflow, unsigned writerParams,
                                        unsigned followerParams)
{
    if (overflow || n <= 0)
        return 0;
    std::vector<unsigned long long> v(names, names + n);
    std::sort(v.begin(), v.end());
    unsigned long long h = 1469598103934665603ull;
    auto mix = [&h](const void* d, size_t len)
    {
        const unsigned char* p = (const unsigned char*) d;
        for (size_t i = 0; i < len; i++)
        {
            h ^= p[i];
            h *= 1099511628211ull;
        }
    };
    for (unsigned long long x : v)
        mix(&x, 8);
    mix(&writerParams, 4);
    mix(&followerParams, 4);
    return h ? h : 1;
}

class Tracker
{
  public:
    static constexpr int kMaxMods = 8;
    static constexpr int kPasses = 3;
    static constexpr int kMaxTokens = 512 * 512;

    // stageBlocks: the main network's block count between the 256-channel upsample and the writer; stageBlocksB: the
    // small network's (-1 = no readout for it)
    Tracker(Host* host, unsigned stageBlocks, int failLimit = 5, int learnCount = 2, int stageBlocksB = -1)
        : host_(host), stageBlocks_(stageBlocks), stageBlocksB_(stageBlocksB), failLimit_((std::max) (1, failLimit)),
          learnCount_((std::max) (1, learnCount))
    {
    }

    // A kernel of the model was launched (already recorded by the original call, `one` kernel in the call). Fills
    // `act`.
    void OnLaunch(void* cl, const Launch& k, const FnInfo& fi, unsigned epoch, Action& act);
    // The result of our own launch for `act` (0 = recorded)
    void ReadResult(void* cl, const Action& act, int status);
    // The glue could not do what the action needs (no barrier, wrong device): counts as a failure of this model file
    void ReadRefused(void* cl, const Action& act, Reason why);
    // A call with several kernels from a model's function
    // (module 0 = a caller that is no model file: its launches are none of ours, nothing to switch off)
    void NoteMulti(int mod)
    {
        if (mod != 0)
            SwitchOff(mod, R_MULTI);
    }
    // One line per reason for the life of the process
    void Note(Reason r, const char* detail = "");
    bool Disabled(int mod) const { return mods_[mod].disabled; }
    long long Reads() const { return reads_; }
    // What the menu says: whether any model file's reader is switched off (and why), and how many evaluations of a
    // network we have no readout for were passed over (the small network, or another pass's other network)
    struct Summary
    {
        bool off = false;
        int failures = 0;
        Reason lastFailure = R_BLOCKS;
        int offCount = 0;    // model files switched off (the failures and reason are the first one's)
        bool direct = false; // the first one was switched off outright (a reason), not by a run of failures
        long long networksSkipped = 0;
        long long slotSkipped = 0; // reads skipped while the tensor address kept changing (self-healing, not off)
        int lastNet = -1;          // the network of the latest read: 0 = Model A, 1 = Model B, -1 = none yet
        unsigned unlistedNets = 0; // bit n: a shape of network n was learned whose kernel set is not on its tested list
        bool lastVerified = true;  // the latest read was of a verified model (table kernel set and stock weights)
        bool unknownLayout = false; // a network was met whose block count the reader does not know (see the hash line)
    };
    Summary Snapshot() const
    {
        Summary s;
        for (int i = 1; i < kMaxMods; i++) // 0 = a caller that is no model file: nothing of ours runs for it
            if (mods_[i].disabled)
            {
                const Mod& m = mods_[i];
                if (!s.off)
                {
                    s.failures = m.failRun;
                    s.lastFailure = m.lastFail;
                    s.direct = m.direct;
                }
                s.off = true;
                ++s.offCount;
            }
        s.networksSkipped = networksSkipped_;
        s.slotSkipped = slotSkipped_;
        s.lastNet = lastNet_;
        s.unlistedNets = unlistedNets_;
        s.lastVerified = lastVerified_;
        s.unknownLayout = unknownLayout_;
        return s;
    }
    static const char* TextOf(Reason r) { return ReasonText(r); }
    // The menu's one line. `reading`: a score buffer has been read; `any`: our own objects exist; `madeFailed`: our
    // kernel or buffers could not be made on some device
    static std::string StatusLine(const Summary& sum, bool reading, bool any, bool madeFailed = false)
    {
        char text[320];
        std::string off;
        if (sum.off)
        {
            if (sum.direct)
                std::snprintf(text, sizeof text, "off: %s", TextOf(sum.lastFailure));
            else
                std::snprintf(text, sizeof text, "off after %d failures in a row: %s", sum.failures,
                              TextOf(sum.lastFailure));
            off = text;
        }
        // A Model B kernel set that is not on its tested list: say so in words
        const std::string unlisted = (sum.unlistedNets & 2u)   ? "Model B: kernel set not recognised yet"
                                     : (sum.unlistedNets & 1u) ? "Model A: kernel set not recognised yet"
                                                               : "";
        if (reading)
        {
            const char* who = sum.lastNet == 1 ? "Model B" : "Model A";
            if (sum.networksSkipped > 0)
                std::snprintf(text, sizeof text,
                              "reading %s (%s; %lld evaluations of a network with no readout passed over)", who,
                              sum.lastVerified ? "stock" : "unverified model", sum.networksSkipped);
            else
                std::snprintf(text, sizeof text, "reading %s (%s)", who,
                              sum.lastVerified ? "stock" : "unverified model");
            std::string s = text;
            if (!unlisted.empty())
                s += "; " + unlisted;
            if (sum.slotSkipped > 0)
                s += "; " + std::to_string(sum.slotSkipped) + " reads skipped while the address kept changing";
            if (sum.off)
                s += "; " + std::to_string(sum.offCount) + " model file" + (sum.offCount > 1 ? "s" : "") + " off (" +
                     off + ")";
            return s;
        }
        if (sum.off)
        {
            std::string s = off + " (starts again when a model is created again or a shape is learned)";
            if (sum.offCount > 1)
                s += " (and " + std::to_string(sum.offCount - 1) + " more model file" + (sum.offCount > 2 ? "s" : "") +
                     " off)";
            return s;
        }
        if (madeFailed)
            return "our kernel or buffers could not be made on this GPU (see log)";
        if (!unlisted.empty())
            return "no reading yet: " + unlisted + " (see log)";
        if (sum.unknownLayout)
            return "no reading yet: a network with an unknown layout was met (the log has its hash line)";
        if (sum.networksSkipped > 0)
            return "no reading yet: the networks seen so far have no readout";
        return any ? "ready, not reading yet (see log)" : "waiting for the model";
    }
    bool Learned(int mod) const
    {
        for (int i = 0; i < mods_[mod].shapeN; i++)
            if (mods_[mod].shape[i].good >= learnCount_)
                return true;
        return false;
    }
    // Kernel sets: the one of the latest learned shape, and tests' ways to widen the tested list
    unsigned long long LastKernelSet() const { return lastSet_; }
    void AllowKernelSet(unsigned long long h) { extraAllowed_.push_back(h); }
    void AllowAnyKernelSet(bool on) { allowAny_ = on; }
    // [DlssNr] ModelSkinMaskAnyModel: read any model that passes the structural checks (default), or only models on the
    // table with the stock weight records
    void TryAnyModel(bool on) { tryAny_ = on; }
    bool TriesAnyModel() const { return tryAny_; }

  private:
    struct Shape
    {
        unsigned long long hash = 0;
        unsigned long long setHash = 0;
        int good = 0; // how often the follower was right (-1 = never use)
        int net = 0;  // 0 = main network, 1 = small network, -1 = a block count the reader does not know
        int elem = 1;
        bool verified = false; // the kernel set is on the table
        unsigned writerOrd = 0; // the writer's launch number in the evaluation (the first launch after the clear is 1)
        unsigned launches =
            0; // launches of the whole evaluation (counter clear to post block), 0 = not seen to the end
    };
    struct Mod
    {
        Shape shape[16];
        int shapeN = 0, failRun = 0, ptrSwitches[kPasses] = {};
        bool disabled = false, noWeightsSaid = false, multipassSaid = false;
        Reason lastFail = R_BLOCKS;
        bool direct = false; // switched off outright (SwitchOff), not by a run of failures
        unsigned passMask = 0;
        unsigned long long lastPtr[kPasses] = {}, switchWindow[kPasses] = {};
    };
    static constexpr int kNames = 256;
    struct Eval
    {
        void* cl = nullptr;
        bool active = false, writerSeen = false, awaitFollower = false, acted = false, namesOverflow = false,
             readAsked = false, failed = false;
        unsigned ordinal = 0, epoch = 0, writerParams = 0;
        int mod = 0, pass = 0, net = 0, elem = 1, chained256 = -1, nameN = 0;
        bool stockWeights = false;
        unsigned long long hash = 0, writerPtr = 0, writerHash = 0, lastTick = 0;
        unsigned long long names[kNames] = {};
    };

    static unsigned long long Fnv(unsigned long long h, const void* d, size_t n)
    {
        const unsigned char* p = (const unsigned char*) d;
        for (size_t i = 0; i < n; i++)
        {
            h ^= p[i];
            h *= 1099511628211ull;
        }
        return h;
    }
    Shape* FindShape(Mod& m, unsigned long long h, bool add)
    {
        for (int i = 0; i < m.shapeN; i++)
            if (m.shape[i].hash == h)
                return &m.shape[i];
        if (!add || m.shapeN >= 16)
            return nullptr;
        m.shape[m.shapeN] = Shape();
        m.shape[m.shapeN].hash = h;
        return &m.shape[m.shapeN++];
    }
    static void AddName(Eval* e, unsigned long long h)
    {
        for (int i = 0; i < e->nameN; i++)
            if (e->names[i] == h)
                return;
        if (e->nameN >= kNames)
            e->namesOverflow = true;
        else
            e->names[e->nameN++] = h;
    }
    // On the table (or widened by a test): the kernel set is one the reader was tested with
    bool SetVerified(unsigned long long h, int net) const
    {
        if (allowAny_)
            return true;
        if (!h || net < 0)
            return false;
        if (ProfileForSet(h, net) != nullptr)
            return true;
        for (unsigned long long a : extraAllowed_)
            if (a == h)
                return true;
        return false;
    }
    // May the reader read with this kernel set: a verified one, or any structurally sound one when trying any model
    bool SetAllowed(unsigned long long h, int net) const { return SetVerified(h, net) || (tryAny_ && net >= 0 && h); }
    void Say(const char* text);
    void Fail(int mod, Reason r, const char* detail = "");
    // a failure of this very evaluation: its (right) follower must not clear the run it just counted
    void FailE(Eval* e, int mod, Reason r, const char* detail = "")
    {
        e->failed = true;
        Fail(mod, r, detail);
    }
    void SwitchOff(int mod, Reason r);
    Eval* EvalFor(void* cl, bool start);

    Host* host_;
    unsigned stageBlocks_;
    int stageBlocksB_;
    int failLimit_, learnCount_;
    Mod mods_[kMaxMods];
    Eval eval_[8];
    unsigned shapeEpoch_ = 0;
    long long reads_ = 0, networksSkipped_ = 0, slotSkipped_ = 0;
    int lastNet_ = -1;
    bool lastVerified_ = true, unknownLayout_ = false, tryAny_ = true;
    unsigned unlistedNets_ = 0;
    unsigned reasonLogged_ = 0;
    unsigned long long lastSet_ = 0, setSaid_[8] = {}, hashSaid_[8] = {};
    int setSaidN_ = 0, hashSaidN_ = 0;
    bool allowAny_ = false;
    std::vector<unsigned long long> extraAllowed_;
};

inline void Tracker::Say(const char* text) { host_->Log(text); }

inline void Tracker::Note(Reason r, const char* detail)
{
    const unsigned bit = 1u << r;
    if (reasonLogged_ & bit)
        return;
    reasonLogged_ |= bit;
    char line[512];
    std::snprintf(line, sizeof line, "skipped: %s%s%s (logged once; later ones are only counted)", ReasonText(r),
                  detail[0] ? ": " : "", detail);
    host_->Log(line);
}

inline void Tracker::Fail(int mod, Reason r, const char* detail)
{
    Note(r, detail);
    Mod& m = mods_[mod];
    m.lastFail = r;
    m.direct = false;
    if (++m.failRun >= failLimit_ && !m.disabled)
    {
        m.disabled = true;
        char line[512];
        std::snprintf(line, sizeof line,
                      "reader switched off after %d failures in a row for model file %s (last: %s); it starts again "
                      "when a model is created again or an evaluation shape is learned",
                      m.failRun, host_->ModName(mod), ReasonText(r));
        host_->Log(line);
    }
}

inline void Tracker::SwitchOff(int mod, Reason r)
{
    Note(r);
    Mod& m = mods_[mod];
    if (!m.disabled)
    {
        m.disabled = true;
        m.lastFail = r;
        m.direct = true;
        char line[512];
        std::snprintf(line, sizeof line, "reader switched off for model file %s: %s", host_->ModName(mod),
                      ReasonText(r));
        host_->Log(line);
    }
}

inline Tracker::Eval* Tracker::EvalFor(void* cl, bool start)
{
    Eval* freeSlot = nullptr;
    Eval* oldest = &eval_[0];
    for (auto& e : eval_)
    {
        if (e.cl == cl && e.active)
        {
            if (start)
            { // a clear on a list that still has an evaluation open (its post block never came): begin afresh
                e = Eval();
                e.cl = cl;
                e.active = true;
            }
            return &e;
        }
        if (!e.active && !freeSlot)
            freeSlot = &e;
        if (e.lastTick < oldest->lastTick)
            oldest = &e;
    }
    if (!start)
        return nullptr;
    Eval* e = freeSlot ? freeSlot : oldest;
    *e = Eval();
    e->cl = cl;
    e->active = true;
    return e;
}

inline void Tracker::ReadResult(void* cl, const Action& act, int status)
{
    if (!act.read)
        return;
    char t[32];
    if (status != 0)
    {
        std::snprintf(t, sizeof t, "status %d", status);
        Fail(act.mod, R_LAUNCHFAIL, t);
        return;
    }
    if (Eval* e = EvalFor(cl, false))
        e->acted = true;
    lastNet_ = act.net;
    lastVerified_ = act.verified;
    ++reads_;
}

inline void Tracker::ReadRefused(void* cl, const Action& act, Reason why)
{
    (void) cl;
    if (act.read)
        Fail(act.mod, why);
}

inline void Tracker::OnLaunch(void* cl, const Launch& k, const FnInfo& fi, unsigned epoch, Action& act)
{
    act = Action();
    if (epoch != shapeEpoch_)
    { // new kernels or a new big buffer: every model file learns again, and one that was switched off gets another
      // chance
        shapeEpoch_ = epoch;
        for (auto& x : eval_)
            x.active = false;
        bool any = false;
        for (auto& m : mods_)
        {
            m.shapeN = 0;
            for (int p = 0; p < kPasses; p++)
            {
                m.ptrSwitches[p] = 0;
                m.lastPtr[p] = 0;
            }
            if (m.disabled)
            {
                m.disabled = false;
                m.failRun = 0;
                any = true;
            }
        }
        if (any)
            Say("a model was created again: the reader starts over");
    }
    if (fi.kind == Kind::Clear)
    {
        Eval* e = EvalFor(cl, true);
        e->epoch = epoch;
        e->mod = fi.mod;
        e->pass = k.pass;
        e->hash = Fnv(1469598103934665603ull, "clear", 5);
        e->hash = Fnv(e->hash, &fi.mod, 1);
        e->lastTick = host_->NowMs();
        AddName(e, fi.nameHash);
        if (k.pass > 0 && k.pass < kPasses)
        {
            Mod& m = mods_[fi.mod];
            m.passMask |= 1u << k.pass;
            if (!m.multipassSaid)
            {
                m.multipassSaid = true;
                char line[320];
                std::snprintf(line, sizeof line,
                              "model file %s runs several Neural Rendering passes in one frame (multipass): the "
                              "tensor address is followed and the scores kept per pass",
                              host_->ModName(fi.mod));
                host_->Log(line);
            }
        }
        return;
    }
    Eval* e = EvalFor(cl, false);
    if (!e)
        return;
    if (fi.mod != e->mod)
    { // a launch of another model file on this command list: this evaluation is not followed further
        e->active = false;
        return;
    }
    const int mi = e->mod;
    Mod& m = mods_[mi];
    e->ordinal++;
    e->lastTick = host_->NowMs();
    AddName(e, fi.nameHash); // every launch up to and including the follower makes the kernel set
    if (e->awaitFollower)
    { // the launch right after the writer decides whether that was really the stage output
        e->awaitFollower = false;
        unsigned long long q0 = 0;
        const bool have = k.params && k.paramSize >= 8 && host_->Copy(&q0, k.params, 8);
        const bool right = have && fi.kind == Kind::Reader && q0 == e->writerPtr;
        Shape* s = FindShape(m, e->writerHash, true);
        if (s)
        {
            s->net = e->net;
            s->elem = e->elem;
        }
        if (s)
        {
            if (right)
            {
                if (s->good >= 0 && s->good < 1000)
                {
                    if (s->good == 0)
                        s->setHash = KernelSetHash(e->names, e->nameN, e->namesOverflow, e->writerParams, k.paramSize);
                    s->good++;
                    if (s->good == learnCount_)
                    {
                        lastSet_ = s->setHash;
                        s->writerOrd = e->ordinal - 1;
                        char line[512];
                        s->verified = SetVerified(s->setHash, s->net);
                        // A shape that is not on the table is a guess: the network came from the block count alone
                        // (zero "chained" launches is taken for the small network). It must also launch its writer
                        // where that network does, else it is some other network and has no readout.
                        const bool launchFits =
                            s->verified || !tryAny_ || s->net < 0 || WriterLaunchFits(s->net, s->writerOrd);
                        if (!s->verified)
                        { // not on the table: the line to add (once per kernel set and storage), learned before
                          // anything is skipped
                            const unsigned long long key = s->setHash ^ ((unsigned long long) s->elem << 60);
                            bool said = false;
                            for (int i = 0; i < hashSaidN_; i++)
                                said |= hashSaid_[i] == key;
                            if (!said)
                            {
                                if (hashSaidN_ < 8)
                                    hashSaid_[hashSaidN_++] = key;
                                std::snprintf(line, sizeof line,
                                              "hash line: net=%c elem=%d launches=%u writer=%u set=0x%016llx file=%s",
                                              s->net == 1 ? 'B' : (s->net == 0 ? 'A' : '?'), s->elem, s->launches,
                                              e->ordinal - 1, s->setHash, host_->ModName(mi));
                                host_->Log(line);
                            }
                        }
                        if (m.disabled && launchFits && SetAllowed(s->setHash, s->net))
                        { // a shape of a known kernel set was learned after the reader gave up: it starts again
                            m.disabled = false;
                            m.failRun = 0;
                            Say("reader starts again: an evaluation shape was learned");
                        }
                        if (s->net < 0)
                        { // a block count the reader has no readout for: nothing to read, but the hash line is out
                            s->good = -1;
                            unknownLayout_ = true;
                        }
                        else if (!launchFits)
                        { // the writer is not where the guessed network has it: not a network the reader knows
                            s->good = -1;
                            unknownLayout_ = true;
                            bool said = false;
                            for (int i = 0; i < setSaidN_; i++)
                                said |= setSaid_[i] == s->setHash;
                            if (!said)
                            {
                                if (setSaidN_ < 8)
                                    setSaid_[setSaidN_++] = s->setHash;
                                std::snprintf(
                                    line, sizeof line,
                                    "kernel set %016llx (model file %s): taken for %s by its block count, but "
                                    "its writer is launch %u and %s has it at %u or %u: not a network the "
                                    "reader knows, no readout for it",
                                    s->setHash, host_->ModName(mi), s->net == 1 ? "Model B" : "Model A", s->writerOrd,
                                    s->net == 1 ? "Model B" : "Model A", ProfileForNet(s->net)->writerLaunches[0],
                                    ProfileForNet(s->net)->writerLaunches[1]);
                                host_->Log(line);
                            }
                        }
                        else if (!SetAllowed(s->setHash, s->net))
                        { // learned, but never read: the barrier has not been tested with these kernels
                            s->good = -1;
                            unlistedNets_ |= 1u << (s->net & 1);
                            bool said = false;
                            for (int i = 0; i < setSaidN_; i++)
                                said |= setSaid_[i] == s->setHash;
                            if (!said)
                            {
                                if (setSaidN_ < 8)
                                    setSaid_[setSaidN_++] = s->setHash;
                                std::snprintf(line, sizeof line,
                                              "kernel set not tested yet: %016llx (model file %s, %s, %u launches, "
                                              "the writer is launch %u): unknown kernel set, the reader stays off "
                                              "for it",
                                              s->setHash, host_->ModName(mi), s->net == 1 ? "Model B" : "Model A",
                                              s->launches, e->ordinal - 1);
                                host_->Log(line);
                            }
                        }
                        else
                        {
                            std::snprintf(line, sizeof line,
                                          "evaluation shape learned for model file %s (%s, profile %s%s, writer is "
                                          "launch %u of the evaluation, kernel set %016llx): reading starts",
                                          host_->ModName(mi), s->net == 1 ? "Model B" : "Model A", ProfileName(s->net),
                                          s->verified ? "" : ", unverified model", e->ordinal - 1, s->setHash);
                            host_->Log(line);
                        }
                    }
                }
            }
            else
                s->good = -1;
        }
        if (!right)
        {
            if (e->acted)
                Fail(mi, R_FOLLOWER);
            else
                Note(R_FOLLOWER);
        }
        else if (!e->failed && e->net >= 0 && (e->acted || !e->readAsked))
            m.failRun = 0; // a followed evaluation of a network we read was right, nothing failed in it (and our read,
                           // if one was asked for, went through). One we do not read (net < 0) proves nothing.
    }
    switch (fi.kind)
    {
    case Kind::Up256:
        e->chained256 = 0;
        break;
    case Kind::Chain256:
        if (e->chained256 >= 0)
            e->chained256++;
        break;
    case Kind::Post:
        if (!e->writerSeen)
            Note(R_NOWRITER);
        else if (Shape* ps = FindShape(m, e->writerHash, false))
            if (!ps->launches)
                ps->launches = e->ordinal + 1; // the counter clear is not counted in the ordinal
        e->active = false;
        break;
    case Kind::Writer:
    {
        if (e->writerSeen)
        {
            Shape* s = FindShape(m, e->writerHash, true);
            if (s)
                s->good = -1;
            FailE(e, mi, R_TWOWRITERS);
            break;
        }
        e->writerSeen = true;
        e->writerHash = e->hash; // the kernels launched from the clear up to this one
        if (mi == 0)
        {
            Note(R_UNKNOWNMOD);
            break;
        }
        const int w = host_->Weights(mi);
        if (w == -1 && !tryAny_)
        {
            if (!m.noWeightsSaid)
            {
                m.noWeightsSaid = true;
                char line[256];
                std::snprintf(line, sizeof line,
                              "evaluations of model file %s are skipped: no readout for it (other model files are not "
                              "affected)",
                              host_->ModName(mi));
                host_->Log(line);
            }
            break;
        }
        char t[160];
        unsigned char pb[88];
        if (k.paramSize != 88 || !k.params || !host_->Copy(pb, k.params, 88))
        {
            std::snprintf(t, sizeof t, "%u bytes", k.paramSize);
            FailE(e, mi, R_PARAMSIZE, t);
            break;
        }
        e->writerParams = k.paramSize;
        unsigned long long ptr;
        unsigned rows, cols;
        std::memcpy(&ptr, pb + 8, 8);
        std::memcpy(&rows, pb + 0x20, 4);
        std::memcpy(&cols, pb + 0x24, 4);
        std::snprintf(t, sizeof t, "%u x %u", cols, rows);
        if (rows < 8 || cols < 8 || rows > 512 || cols > 512 || (rows & 3) || (cols & 3))
        {
            FailE(e, mi, R_GRID, t);
            break;
        }
        const unsigned ntok = rows * cols;
        if (ntok % 32 || ntok > (unsigned) kMaxTokens)
        {
            FailE(e, mi, R_TOKENS, t);
            break;
        }
        if (!((k.gx == cols / 8 || k.gx == cols / 8 + 1) && (k.gy == rows / 8 || k.gy == rows / 8 + 1) && k.gz == 1))
        {
            FailE(e, mi, R_GRIDLAUNCH, t);
            break;
        }
        if (w == 0)
            break; // readout not looked up yet: only watch
        e->elem = fi.elem;
        e->stockWeights = w == 1; // the stock weight records are an informational tag when trying any model
        // Which network this is, from its block count: the main one (Model A) or the small one (Model B)
        int net = -1;
        if (e->chained256 == (int) stageBlocks_)
            net = 0;
        else if (stageBlocksB_ >= 0 && e->chained256 == stageBlocksB_)
            net = 1;
        if (net < 0)
        {
            std::snprintf(t, sizeof t, "%d blocks after the upsample, the readout expects %u (main) or %d (small)",
                          e->chained256, stageBlocks_, stageBlocksB_);
            // Not a failure: another network of the model (the small one, another pass's preset) has no readout, and
            // its evaluations come between the ones we do read. Said once, counted, never counted toward switching off.
            Note(R_BLOCKS, t);
            ++networksSkipped_;
            if (tryAny_)
            { // still followed, so the shape and its kernel set are learned and the hash line is printed
                e->writerPtr = ptr;
                e->net = -1;
                e->awaitFollower = true;
            }
            break;
        }
        e->writerPtr = ptr;
        e->net = net;
        e->awaitFollower = true;
        Shape* s = FindShape(m, e->writerHash, false);
        if (s)
            s->net = net;
        if (!s || s->good < learnCount_)
            break; // not learned yet: only watch
        if (m.disabled || !host_->OwnReady())
            break; // their own one-line reasons were logged where they arose
        if (e->pass < 0 || e->pass >= kPasses)
        {
            Note(R_PASSES);
            break;
        }
        if (ptr & 15)
        { // our kernel loads 8 bytes at a time: a misaligned address would be a device fault
            std::snprintf(t, sizeof t, "0x%llx", ptr);
            FailE(e, mi, R_ALIGN, t);
            break;
        }
        const unsigned long long bytes = (unsigned long long) ntok * 256 * fi.elem;
        const bool verifiedRead = s->verified && e->stockWeights;
        if (!host_->InKnownRange(ptr, bytes, !verifiedRead))
        {
            if (!host_->ViewHookUp())
            { // the ranges cannot be known yet: wait, this is no failure
                Note(R_NOVIEWHOOK);
                break;
            }
            std::snprintf(t, sizeof t, "0x%llx + %llu", ptr, bytes);
            FailE(e, mi, R_RANGE, t);
            break;
        }
        const int ps = e->pass;
        if (ptr != m.lastPtr[ps])
        { // the address may change when the model is resized; it must not flip back and forth within one pass of one
          // model file
            const unsigned long long now = host_->NowMs();
            if (now - m.switchWindow[ps] > 2000)
            {
                m.switchWindow[ps] = now;
                m.ptrSwitches[ps] = 0;
            }
            const unsigned long long prev = m.lastPtr[ps];
            m.lastPtr[ps] = ptr; // always current: reads resume as soon as the address holds still
            if (prev && ++m.ptrSwitches[ps] >= 3)
            { // not a failure and not a switch-off: this one evaluation is not read (its address may be a stale slot)
                Note(R_SLOT);
                ++slotSkipped_;
                break;
            }
        }
        act.read = true;
        e->readAsked = true;
        act.mod = mi;
        act.pass = ps;
        act.net = net;
        act.elem = fi.elem;
        act.verified = verifiedRead;
        act.set = s->setHash;
        act.src = ptr;
        act.ntok = ntok;
        act.rows = rows;
        act.cols = cols;
        break;
    }
    default:
        break;
    }
    if (e->active)
    {
        e->hash = Fnv(e->hash, &fi.kind, 1);
        e->hash = Fnv(e->hash, &k.fn, sizeof k.fn); // the function handle stands for the kernel's name
    }
}
} // namespace ModelTap
