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
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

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
    unsigned char elem = 1; // bytes per value: 1 = the fp8 kernels, 2 = the plain fp16 ones
    bool cc = false;        // one of the model's kernels at all
    unsigned char mod = 0;  // index of the model file that made it (0 = unknown)
};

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
        "the model stores 2 bytes per value (plain fp16 kernels): this reader only knows 1-byte fp8",
        "several kernels in one NvAPI call: the reader needs one launch per call",
        "no readout for a loaded model file",
        "our kernel module could not be created on this GPU / driver",
        "our buffers could not be created",
        "the launch after the writer is not the 128-channel upsample reading the same pointer",
        "more than one writer-like launch in one evaluation",
        "the 1/16 decoder stage does not have the main network's block count (small network?): no readout for it",
        "two different tensor addresses in turn (second evaluation slot): one output buffer cannot serve both",
        "a fault inside the tap's own code",
        "an evaluation ended without the writer launch",
        "no D3D12 device from the command list",
        "the model launches through the Ex chain call: not handled",
        "launching our kernel failed",
        "token count is not a multiple of 32: layout unknown",
        "the model file that made these kernels could not be told (no model DLL frame on the call stack, and more than "
        "one such file loaded)",
        "a barrier could not be recorded on the command list",
        "the command list belongs to another device than our buffers",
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
};

// What the tracker needs to know from outside. All calls come from the launching thread.
struct Host
{
    virtual ~Host() = default;
    virtual bool Readable(const void* p, size_t n) = 0;
    virtual bool InKnownRange(unsigned long long p, unsigned long long bytes) = 0;
    virtual int Weights(int mod) = 0; // 0 not looked up yet, 1 ready, -1 none for this model file
    virtual bool OwnReady() = 0;      // our module and buffers exist
    virtual unsigned long long NowMs() = 0;
    virtual void Log(const char* line) = 0;
    virtual const char* ModId(int mod) = 0;
};

struct Action
{
    bool read = false; // launch our kernel now
    int mod = 0;
    unsigned long long src = 0;
    unsigned ntok = 0, rows = 0, cols = 0;
};

class Tracker
{
  public:
    static constexpr int kMaxMods = 8;
    static constexpr int kMaxTokens = 512 * 512;

    Tracker(Host* host, unsigned stageBlocks, int failLimit = 5, int learnCount = 2)
        : host_(host), stageBlocks_(stageBlocks), failLimit_((std::max) (1, failLimit)),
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
    void NoteMulti(int mod) { SwitchOff(mod, R_MULTI); }
    // One line per reason for the life of the process
    void Note(Reason r, const char* detail = "");
    bool Disabled(int mod) const { return mods_[mod].disabled; }
    long long Reads() const { return reads_; }
    long long Evaluations() const { return evals_; }
    long long ReasonCount(Reason r) const { return reasonCount_[r]; }
    bool Learned(int mod) const
    {
        for (int i = 0; i < mods_[mod].shapeN; i++)
            if (mods_[mod].shape[i].good >= learnCount_)
                return true;
        return false;
    }

  private:
    struct Shape
    {
        unsigned long long hash = 0;
        int good = 0; // how often the follower was right (-1 = never use)
    };
    struct Mod
    {
        Shape shape[16];
        int shapeN = 0, failRun = 0, ptrSwitches = 0;
        bool disabled = false, noWeightsSaid = false;
        unsigned long long lastPtr = 0, switchWindow = 0;
    };
    struct Eval
    {
        void* cl = nullptr;
        bool active = false, writerSeen = false, awaitFollower = false, acted = false;
        unsigned ordinal = 0, epoch = 0;
        int mod = 0, chained256 = -1;
        unsigned long long hash = 0, writerPtr = 0, writerHash = 0, lastTick = 0;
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
        m.shape[m.shapeN].hash = h;
        m.shape[m.shapeN].good = 0;
        return &m.shape[m.shapeN++];
    }
    void Say(const char* text);
    void Fail(int mod, Reason r, const char* detail = "");
    void SwitchOff(int mod, Reason r);
    Eval* EvalFor(void* cl, bool start);

    Host* host_;
    unsigned stageBlocks_;
    int failLimit_, learnCount_;
    Mod mods_[kMaxMods];
    Eval eval_[8];
    unsigned shapeEpoch_ = 0;
    long long reads_ = 0, evals_ = 0, reasonCount_[R_COUNT] = {};
    unsigned reasonLogged_ = 0;
};

inline void Tracker::Say(const char* text) { host_->Log(text); }

inline void Tracker::Note(Reason r, const char* detail)
{
    ++reasonCount_[r];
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
    if (++m.failRun >= failLimit_ && !m.disabled)
    {
        m.disabled = true;
        char line[512];
        std::snprintf(line, sizeof line,
                      "reader switched off after %d failures in a row for model file %s (last: %s); it stays off until "
                      "the model is created again",
                      m.failRun, host_->ModId(mod), ReasonText(r));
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
        char line[512];
        std::snprintf(line, sizeof line, "reader switched off for model file %s: %s", host_->ModId(mod), ReasonText(r));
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
            return &e;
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
            m.ptrSwitches = 0;
            m.lastPtr = 0;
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
        e->hash = Fnv(1469598103934665603ull, "clear", 5);
        e->hash = Fnv(e->hash, &fi.mod, 1);
        e->lastTick = host_->NowMs();
        ++evals_;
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
    if (e->awaitFollower)
    { // the launch right after the writer decides whether that was really the stage output
        e->awaitFollower = false;
        unsigned long long q0 = 0;
        if (k.params && k.paramSize >= 8 && host_->Readable(k.params, 8))
            std::memcpy(&q0, k.params, 8);
        const bool right = fi.kind == Kind::Reader && q0 == e->writerPtr;
        Shape* s = FindShape(m, e->writerHash, true);
        if (s)
        {
            if (right)
            {
                if (s->good >= 0 && s->good < 1000)
                {
                    s->good++;
                    if (s->good == learnCount_)
                    {
                        char line[256];
                        std::snprintf(line, sizeof line,
                                      "evaluation shape learned for model file %s (writer is launch %u of the "
                                      "evaluation): reading starts",
                                      host_->ModId(mi), e->ordinal - 1);
                        host_->Log(line);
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
        else if (e->acted)
            m.failRun = 0;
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
        e->active = false;
        break;
    case Kind::Writer:
    {
        if (e->writerSeen)
        {
            Shape* s = FindShape(m, e->writerHash, true);
            if (s)
                s->good = -1;
            Fail(mi, R_TWOWRITERS);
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
        if (w == -1)
        {
            if (!m.noWeightsSaid)
            {
                m.noWeightsSaid = true;
                char line[256];
                std::snprintf(line, sizeof line,
                              "evaluations of model file %s are skipped: no readout for it (other model files are not "
                              "affected)",
                              host_->ModId(mi));
                host_->Log(line);
            }
            break;
        }
        if (fi.elem != 1)
        {
            Fail(mi, R_FP16);
            break;
        }
        char t[160];
        if (k.paramSize != 88 || !k.params || !host_->Readable(k.params, 88))
        {
            std::snprintf(t, sizeof t, "%u bytes", k.paramSize);
            Fail(mi, R_PARAMSIZE, t);
            break;
        }
        unsigned long long ptr;
        unsigned rows, cols;
        std::memcpy(&ptr, (const char*) k.params + 8, 8);
        std::memcpy(&rows, (const char*) k.params + 0x20, 4);
        std::memcpy(&cols, (const char*) k.params + 0x24, 4);
        std::snprintf(t, sizeof t, "%u x %u", cols, rows);
        if (rows < 8 || cols < 8 || rows > 512 || cols > 512 || (rows & 3) || (cols & 3))
        {
            Fail(mi, R_GRID, t);
            break;
        }
        const unsigned ntok = rows * cols;
        if (ntok % 32 || ntok > (unsigned) kMaxTokens)
        {
            Fail(mi, R_TOKENS, t);
            break;
        }
        if (!((k.gx == cols / 8 || k.gx == cols / 8 + 1) && (k.gy == rows / 8 || k.gy == rows / 8 + 1) && k.gz == 1))
        {
            Fail(mi, R_GRIDLAUNCH, t);
            break;
        }
        if (w != 1)
            break; // readout not looked up yet: only watch
        if (e->chained256 != (int) stageBlocks_)
        {
            std::snprintf(t, sizeof t, "%d blocks after the upsample, the readout expects %u", e->chained256,
                          stageBlocks_);
            Fail(mi, R_BLOCKS, t);
            break;
        }
        e->writerPtr = ptr;
        e->awaitFollower = true;
        Shape* s = FindShape(m, e->writerHash, false);
        if (!s || s->good < learnCount_)
            break; // not learned yet: only watch
        if (m.disabled || !host_->OwnReady())
            break; // their own one-line reasons were logged where they arose
        const unsigned long long bytes = (unsigned long long) ntok * 256;
        if (!host_->InKnownRange(ptr, bytes))
        {
            std::snprintf(t, sizeof t, "0x%llx + %llu", ptr, bytes);
            Fail(mi, R_RANGE, t);
            break;
        }
        if (ptr != m.lastPtr)
        { // the address may change when the model is resized; it must not flip back and forth within one model file
            const unsigned long long now = host_->NowMs();
            if (now - m.switchWindow > 2000)
            {
                m.switchWindow = now;
                m.ptrSwitches = 0;
            }
            if (m.lastPtr && ++m.ptrSwitches >= 3)
            {
                SwitchOff(mi, R_SLOT);
                break;
            }
            m.lastPtr = ptr;
        }
        act.read = true;
        act.mod = mi;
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
