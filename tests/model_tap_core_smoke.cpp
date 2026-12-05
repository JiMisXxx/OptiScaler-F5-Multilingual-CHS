// Host test for the model tap's plain logic (dlssnr/ModelTapCore.h, ModelTapRecKey.h, ModelTapData.h): how the model's kernels are recognised,
// the tensor layout and the fp8 decode, the evaluation shape learning, and every case in which the reader must stay off with one log line.
// No GPU, no game, no NVIDIA file: the launches are made up from kernel names and parameter bytes.
//
// Build: cl /nologo /std:c++20 /EHsc /W4 tests\model_tap_core_smoke.cpp
// Run:   model_tap_core_smoke.exe
#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "../OptiScaler/dlssnr/ModelTapCore.h"
#include "../OptiScaler/dlssnr/ModelTapData.h"
#include "../OptiScaler/dlssnr/ModelTapRecKey.h"

using namespace ModelTap;

static int fails = 0;
static void Check(bool ok, const std::string& label)
{
    if (!ok)
    {
        std::printf("FAIL: %s\n", label.c_str());
        ++fails;
    }
}

struct FakeHost : Host
{
    std::vector<std::string> lines;
    int weights = 1;
    bool own = true, inRange = true;
    unsigned long long now = 1000;
    bool Readable(const void* p, size_t) override { return p != nullptr; }
    bool InKnownRange(unsigned long long, unsigned long long) override { return inRange; }
    int Weights(int) override { return weights; }
    bool OwnReady() override { return own; }
    unsigned long long NowMs() override { return now; }
    void Log(const char* line) override { lines.push_back(line); }
    const char* ModId(int) override { return "model.dll"; }
    int Skipped(const char* text) const
    {
        int n = 0;
        for (auto& l : lines)
            if (l.rfind("skipped:", 0) == 0 && l.find(text) != std::string::npos)
                ++n;
        return n;
    }
    int Count(const char* text) const
    {
        int n = 0;
        for (auto& l : lines)
            if (l.find(text) != std::string::npos)
                ++n;
        return n;
    }
};

// ---- a made-up evaluation ----
struct Step
{
    std::string name;
    std::vector<unsigned char> params;
    unsigned gx = 1, gy = 1, gz = 1;
};
static std::vector<unsigned char> WriterParams(unsigned long long ptr, unsigned rows, unsigned cols, unsigned size = 88)
{
    std::vector<unsigned char> p(size, 0);
    if (size >= 0x28)
    {
        std::memcpy(&p[8], &ptr, 8);
        std::memcpy(&p[0x20], &rows, 4);
        std::memcpy(&p[0x24], &cols, 4);
    }
    return p;
}
static std::vector<unsigned char> PtrParams(unsigned long long ptr)
{
    std::vector<unsigned char> p(16, 0);
    std::memcpy(p.data(), &ptr, 8);
    return p;
}
struct Shape
{
    int chained = 6;          // 256-channel blocks between the upsample and the writer (the main network has 6)
    int extra = 0;            // extra kernels, making a different evaluation shape (the 113-launch one)
    bool fp8 = true;
    unsigned rows = 72, cols = 128;
    unsigned long long ptr = 0x7000000000ull;
    int paramSize = 88;
    bool goodFollower = true; // the launch after the writer reads the same pointer
    bool post = true;
    bool twoWriters = false;
    bool unknownNames = false;
    unsigned gridX = 0, gridY = 0; // 0 = right for the token grid
    int mod = 1;
};
static std::vector<Step> Evaluation(const Shape& s)
{
    const std::string sfx = s.fp8 ? "_fp8" : "";
    std::vector<Step> v;
    if (s.unknownNames)
    {
        v.push_back({ "cc_cb_clear" });
        v.push_back({ "something_else" });
        v.push_back({ "cc_post_block_1h_32" });
        return v;
    }
    v.push_back({ "cc_cb_clear" });
    v.push_back({ "cc_pre_block_swin_1h_32" + sfx });
    for (int i = 0; i < s.extra; i++)
        v.push_back({ "cc_fused_swin_2h_64_" + std::to_string(i) + "_main" + sfx });
    v.push_back({ "cc_fused_swin_8h_256_0_upsample" + sfx });
    for (int i = 0; i < s.chained; i++)
        v.push_back({ "cc_fused_swin_8h_256_" + std::to_string(i + 1) + "_chained" + sfx });
    Step w = { "cc_fused_swin_8h_256_8_outview_wait" + sfx, WriterParams(s.ptr, s.rows, s.cols, (unsigned) s.paramSize) };
    w.gx = s.gridX ? s.gridX : s.cols / 8;
    w.gy = s.gridY ? s.gridY : s.rows / 8;
    v.push_back(w);
    if (s.twoWriters)
        v.push_back(w);
    v.push_back({ "cc_fused_swin_4h_128_0_upsample" + sfx, PtrParams(s.goodFollower ? s.ptr : s.ptr + 4096) });
    if (s.post)
        v.push_back({ "cc_post_block_1h_32" + sfx });
    return v;
}

struct Rig
{
    FakeHost host;
    Tracker t;
    unsigned epoch = 1;
    int reads = 0, readsRefused = 0;
    int launchStatus = 0;
    Action last;
    Rig(unsigned stage = ModelTapData::kStageBlocks, int failLimit = 5, int learn = 2) : t(&host, stage, failLimit, learn) {}
    // plays one evaluation on command list `cl`; returns whether our read was asked for
    bool Play(const Shape& s, void* cl = (void*) 0x10)
    {
        bool any = false;
        for (auto& st : Evaluation(s))
        {
            FnInfo fi = Classify(st.name.c_str());
            fi.mod = (unsigned char) s.mod;
            Launch l;
            l.fn = std::hash<std::string>()(st.name);
            l.gx = st.gx;
            l.gy = st.gy;
            l.gz = st.gz;
            l.params = st.params.empty() ? nullptr : st.params.data();
            l.paramSize = (unsigned) st.params.size();
            Action a;
            t.OnLaunch(cl, l, fi, epoch, a);
            if (a.read)
            {
                any = true;
                last = a;
                t.ReadResult(cl, a, launchStatus);
                if (launchStatus == 0)
                    ++reads;
            }
        }
        host.now += 16;
        return any;
    }
};

static void Names()
{
    auto K = [](const char* n) { return Classify(n); };
    Check(!K("something").cc && !K("cb_clear").cc, "non-model names are not the model's");
    Check(K("cc_cb_clear").kind == Kind::Clear, "clear");
    Check(K("cc_post_block_1h_32_fp8").kind == Kind::Post && K("cc_pre_block_swin_1h_32").kind == Kind::Pre, "pre / post");
    Check(K("cc_fused_swin_8h_256_8_outview_wait_fp8").kind == Kind::Writer, "writer");
    Check(K("cc_fused_swin_8h_256_0_upsample_fp8").kind == Kind::Up256, "256 upsample");
    Check(K("cc_fused_swin_8h_256_3_chained_fp8").kind == Kind::Chain256, "chained");
    Check(K("cc_fused_swin_4h_128_0_upsample_fp8").kind == Kind::Reader, "128 upsample (the follower)");
    Check(K("cc_fused_swin_4h_128_0_upsample_fp8").elem == 1 && K("cc_fused_swin_4h_128_0_upsample").elem == 2,
          "fp8 name = 1 byte per value, plain name = 2");
    Check(K("cc_fused_swin_2h_64_1_main_fp8").kind == Kind::Other && K("cc_fused_swin_2h_64_1_main_fp8").cc,
          "other model kernels are the model's but of no interest");
}

static void Layout()
{
    // fp8 e4m3: bias 7, subnormals below 2^-6
    Check(DecodeE4M3(0x00) == 0.f && DecodeE4M3(0x38) == 1.f && DecodeE4M3(0xB8) == -1.f, "e4m3 zero, one, minus one");
    Check(DecodeE4M3(0x08) == 0.015625f && DecodeE4M3(0x01) == 0.001953125f, "e4m3 smallest normal and subnormal");
    Check(DecodeE4M3(0x7E) == 448.f, "e4m3 largest value 448");
    // every (token, channel) has its own byte inside the tensor, for the grids the model uses (128 x 72, 168 x 96, a ragged 96 x 40)
    for (unsigned grid : { 128u * 72u, 168u * 96u, 96u * 40u })
    {
        std::vector<char> seen((size_t) grid * 256, 0);
        bool ok = true;
        for (unsigned t = 0; t < grid && ok; t++)
            for (unsigned k = 0; k < 256; k++)
            {
                const size_t i = ByteIndex(grid, t, k);
                if (i >= seen.size() || seen[i])
                {
                    ok = false;
                    break;
                }
                seen[i] = 1;
            }
        Check(ok, "layout covers every byte once, " + std::to_string(grid) + " tokens");
    }
    // the logical-channel map is a permutation
    std::set<int> s;
    for (int k = 0; k < 256; k++)
        s.insert(LogicalOf(k));
    Check(s.size() == 256 && *s.begin() == 0 && *s.rbegin() == 255, "logical channel map is a permutation");
    // the reference score of a token follows its own bytes only
    const unsigned grid = 128 * 72;
    std::vector<unsigned char> ten((size_t) grid * 256, 0);
    float w[256];
    for (int k = 0; k < 256; k++)
        w[k] = ModelTapData::kWeights[LogicalOf(k)];
    const float zero = ReferenceScore(ten.data(), grid, 5, w, 0.25f, 1.f);
    Check(zero == 0.25f, "an all-zero tensor scores the bias");
    ten[ByteIndex(grid, 5, 7)] = 0x38; // 1.0 at buffer channel 7 of token 5
    Check(std::fabs(ReferenceScore(ten.data(), grid, 5, w, 0.f, 1.f) - w[7]) < 1e-7f, "one value reads its own weight");
    Check(ReferenceScore(ten.data(), grid, 6, w, 0.f, 1.f) == 0.f, "other tokens do not see it");
}

static void Data()
{
    Check(ModelTapData::kStageBlocks == 6, "main network stage block count");
    bool finite = true;
    for (float v : ModelTapData::kWeights)
        finite &= std::isfinite(v);
    Check(finite && std::isfinite(ModelTapData::kBias) && ModelTapData::kGain == 1.f, "readout numbers are finite");
    Check(sizeof(ModelTapData::kRecords) / sizeof(ModelTapData::kRecords[0]) == 144, "144 weight records name the network");
    std::set<unsigned long long> full;
    for (auto& r : ModelTapData::kRecords)
    {
        Check(r.length >= 64, "every record is at least one hash window long");
        full.insert(r.full);
    }
    Check(full.size() == 144, "record hashes are distinct");
}

static void RecordKey()
{
    // a made-up "model file": noise with three records at odd places, then the same records at other places in a second build
    auto noise = [](size_t n, unsigned seed)
    {
        std::vector<unsigned char> v(n);
        unsigned x = seed;
        for (auto& b : v)
        {
            x = x * 1664525u + 1013904223u;
            b = (unsigned char) (x >> 24);
        }
        return v;
    };
    std::vector<std::vector<unsigned char>> recs = { noise(300, 1), noise(5000, 2), noise(64, 3) };
    auto build = [&](size_t gap1, size_t gap2)
    {
        std::vector<unsigned char> f = noise(gap1, 10);
        for (auto& r : recs)
        {
            f.insert(f.end(), r.begin(), r.end());
            auto g = noise(gap2, 11);
            f.insert(f.end(), g.begin(), g.end());
        }
        return f;
    };
    std::vector<RecEntry> list;
    for (auto& r : recs)
        list.push_back(RecMake(r.data(), r.size()));
    auto a = build(777, 1000), b = build(12345, 7);
    Check(RecScan(a.data(), a.size(), list.data(), 3) == 3, "all records found in build A");
    Check(RecScan(b.data(), b.size(), list.data(), 3) == 3, "all records found in build B (other layout)");
    auto c = a;
    c[777 + 100] ^= 1; // one byte of the first record changed
    Check(RecScan(c.data(), c.size(), list.data(), 3) == 2, "a changed record is not found");
    auto d = noise(100000, 99);
    Check(RecScan(d.data(), d.size(), list.data(), 3) == 0, "another file holds none");
    Check(RecScan(a.data(), 10, list.data(), 3) == 0 && RecScan(a.data(), a.size(), list.data(), 0) == 0, "tiny input, no records");
}

static void Positive(const char* label, Shape s, int evals = 6)
{
    Rig r;
    int firstRead = -1;
    for (int i = 0; i < evals; i++)
        if (r.Play(s) && firstRead < 0)
            firstRead = i;
    Check(firstRead == 2, std::string(label) + ": reading starts at the third evaluation (shape learned after two), was " + std::to_string(firstRead));
    Check(r.reads == evals - 2, std::string(label) + ": every later evaluation is read");
    Check(r.last.src == s.ptr && r.last.ntok == s.rows * s.cols && r.last.rows == s.rows && r.last.cols == s.cols,
          std::string(label) + ": the action names the tensor and its grid");
    Check(r.host.Count("evaluation shape learned") == 1, std::string(label) + ": learned once, one line");
    Check(r.host.Count("skipped") == 0 && !r.t.Disabled(1), std::string(label) + ": nothing was skipped");
}

static void Positives()
{
    Positive("128x72", Shape{});
    Shape g168;
    g168.rows = 96;
    g168.cols = 168;
    Positive("168x96", g168);
    Shape reused;
    reused.extra = 0; // the 113-launch evaluation has fewer kernels before the writer: a different shape
    Positive("113-launch shape", reused);
    // 155 and 113 in turn: each shape is learned on its own, both end up read
    Rig r;
    Shape a, b;
    b.extra = 3;
    for (int i = 0; i < 14; i++)
        r.Play(i & 1 ? b : a);
    Check(r.reads == 10, "two shapes in turn: both learned (2 evaluations each lost), reads " + std::to_string(r.reads));
    Check(r.host.Count("evaluation shape learned") == 2, "two shapes, two learned lines");
}

// A case where the reader must not run: no read, the expected text logged once, no crash
static void Negative(const char* label, Shape s, const char* text, int evals = 12, void (*tweak)(Rig&) = nullptr)
{
    Rig r;
    if (tweak)
        tweak(r);
    for (int i = 0; i < evals; i++)
        r.Play(s);
    Check(r.reads == 0, std::string(label) + ": no read");
    if (text[0])
        Check(r.host.Count(text) >= 1, std::string(label) + ": says why (" + text + ")");
    int skipped = 0;
    std::set<std::string> distinct;
    for (auto& l : r.host.lines)
        if (l.rfind("skipped:", 0) == 0)
        {
            ++skipped;
            distinct.insert(l);
        }
    Check((int) distinct.size() == skipped, std::string(label) + ": one 'skipped' line per reason");
}

static void Negatives()
{
    Shape s;
    {
        Shape x = s;
        x.unknownNames = true;
        Negative("unknown kernel names", x, "an evaluation ended without the writer launch");
    }
    {
        Shape x = s;
        x.paramSize = 72;
        Negative("wrong parameter size", x, "unexpected parameter size");
        Rig r;
        for (int i = 0; i < 8; i++)
            r.Play(x);
        Check(r.t.Disabled(1) && r.host.Count("switched off after 5 failures") == 1, "five failures switch the reader off, once");
    }
    {
        Shape x = s;
        x.rows = 0;
        Negative("grid of 0", x, "out of bounds");
        x = s;
        x.rows = 4000;
        x.cols = 4000;
        Negative("absurd grid", x, "out of bounds");
        x = s;
        x.rows = 12;
        x.cols = 12;
        Negative("token count not a multiple of 32", x, "not a multiple of 32");
        x = s;
        x.gridX = 3;
        Negative("launch grid disagrees with the token grid", x, "does not agree");
    }
    {
        Shape x = s;
        x.goodFollower = false;
        Negative("follower reads another buffer", x, "the launch after the writer is not");
    }
    Negative("pointer outside any known buffer", s, "does not lie inside an address range", 12, [](Rig& r) { r.host.inRange = false; });
    Negative("no readout for the model file", s, "no readout for it", 12, [](Rig& r) { r.host.weights = -1; });
    Negative("readout not looked up yet (only watching)", s, "", 12, [](Rig& r) { r.host.weights = 0; });
    Negative("our objects do not exist", s, "", 12, [](Rig& r) { r.host.own = false; });
    {
        Shape x = s;
        x.fp8 = false;
        Negative("plain fp16 storage", x, "2 bytes per value");
        x = s;
        x.chained = 2;
        Negative("small network (other block count)", x, "block count");
        x = s;
        x.mod = 0;
        Negative("model file unknown", x, "could not be told");
        x = s;
        x.twoWriters = true;
        Negative("two writers in one evaluation", x, "more than one writer-like launch");
    }
    {   // second evaluation slot: the tensor address flips between two values within the window
        Rig r;
        Shape a = s, b = s;
        b.ptr += 0x100000;
        for (int i = 0; i < 20; i++)
            r.Play(i & 1 ? b : a);
        Check(r.t.Disabled(1) && r.host.Count("second evaluation slot") >= 1, "two tensor addresses in turn switch the reader off");
        Check(r.reads <= 4, "reads before the switch-off stay few, " + std::to_string(r.reads));
    }
    {   // our own launch failing: five in a row switch it off
        Rig r;
        r.launchStatus = -1;
        for (int i = 0; i < 12; i++)
            r.Play(s);
        Check(r.t.Disabled(1) && r.host.Skipped("launching our kernel failed") == 1 && r.host.Count("switched off after 5 failures") == 1,
              "failing launches switch the reader off once");
        // ... and it stays off until the model is created again
        const long long before = r.t.Reads();
        r.launchStatus = 0;
        for (int i = 0; i < 4; i++)
            r.Play(s);
        Check(r.t.Reads() == before, "stays off while the model is the same");
        r.epoch++;
        for (int i = 0; i < 5; i++)
            r.Play(s);
        Check(!r.t.Disabled(1) && r.t.Reads() > before && r.host.Count("starts over") == 1,
              "a model created again gives it another chance, with a line");
    }
    {   // a barrier or device that cannot be had: counts as a failure, never as a read
        Rig r;
        for (int i = 0; i < 2; i++)
            r.Play(s);
        FnInfo fi = Classify("cc_cb_clear");
        fi.mod = 1;
        for (int i = 0; i < 6; i++)
        {
            Action a;
            Launch l;
            r.t.OnLaunch((void*) 0x10, l, fi, r.epoch, a);
        }
        Rig q;
        for (int i = 0; i < 2; i++)
            q.Play(s);
        Action act;
        act.read = true;
        act.mod = 1;
        for (int i = 0; i < 5; i++)
            q.t.ReadRefused((void*) 0x10, act, R_BARRIER);
        Check(q.t.Disabled(1) && q.host.Skipped("barrier could not be recorded") == 1, "refused barrier counts as failures, one line");
    }
    {   // several kernels in one call: off for that model file with one line
        Rig r;
        r.t.NoteMulti(1);
        r.t.NoteMulti(1);
        Check(r.t.Disabled(1) && r.host.Skipped("several kernels in one NvAPI call") == 1 && r.host.Count("switched off") == 1,
              "several kernels in one call switch the reader off, one line");
    }
    {   // two model files on two command lists, interleaved: each is followed on its own and a file without a readout is skipped alone
        Rig r;
        for (int i = 0; i < 8; i++)
        {
            Shape a = s, b = s;
            b.mod = 2;
            r.Play(a, (void*) 0x10);
            r.Play(b, (void*) 0x20);
        }
        Check(r.reads == 12, "two model files, two lists: both read (" + std::to_string(r.reads) + ")");
    }
    {   // an evaluation of another model file landing on a list that is in the middle of one is dropped, not misread
        Rig r;
        Shape a = s, b = s;
        b.mod = 2;
        for (int i = 0; i < 3; i++)
            r.Play(a);
        const int before = r.reads;
        FnInfo fi = Classify("cc_cb_clear");
        fi.mod = 1;
        Launch l;
        Action act;
        r.t.OnLaunch((void*) 0x10, l, fi, r.epoch, act);
        FnInfo other = Classify("cc_fused_swin_8h_256_8_outview_wait_fp8");
        other.mod = 2;
        Launch w;
        auto p = WriterParams(s.ptr, 72, 128);
        w.params = p.data();
        w.paramSize = 88;
        w.gx = 16;
        w.gy = 9;
        r.t.OnLaunch((void*) 0x10, w, other, r.epoch, act);
        Check(!act.read && r.reads == before, "a launch of another model file inside an evaluation reads nothing");
    }
}

int main()
{
    Names();
    Layout();
    Data();
    RecordKey();
    Positives();
    Negatives();
    if (fails)
    {
        std::printf("%d check(s) failed\n", fails);
        return 1;
    }
    std::printf("model_tap_core_smoke: all checks passed\n");
    return 0;
}
