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
#include "../OptiScaler/dlssnr/ModelTapDataB.h"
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
    bool own = true, inRange = true, copyOk = true, hookUp = true;
    unsigned long long now = 1000;
    bool Copy(void* dst, const void* src, size_t n) override
    {
        if (!src || !copyOk)
            return false;
        std::memcpy(dst, src, n);
        return true;
    }
    unsigned long long rangeLimit = ~0ull; // the longest tensor that lies inside the known range
    bool lastNewestOnly = false;           // what the latest range question asked for
    int rangeAsks = 0;
    bool InKnownRange(unsigned long long, unsigned long long bytes, bool newestOnly) override
    {
        lastNewestOnly = newestOnly;
        ++rangeAsks;
        return inRange && bytes <= rangeLimit;
    }
    bool ViewHookUp() override { return hookUp; }
    int Weights(int) override { return weights; }
    bool OwnReady() override { return own; }
    unsigned long long NowMs() override { return now; }
    void Log(const char* line) override { lines.push_back(line); }
    // a long path, as a game folder can have: a line that carries it must not lose its tail (the hash)
    const char* ModId(int) override
    {
        return "C:/Games/A Game With A Rather Long Folder Name/Binaries/Win64/Some Deep Place/"
               "Another Deep Place/Optiscaler/nvngx_dlssnr.dll/the/path/goes/on/and/on/and/on/and/on/and/on/and/on/model.dll";
    }
    const char* ModName(int) override { return "model.dll#1"; }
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
    int extra = 4;            // kernels before the upsample: the full evaluation has more than the one with the bottleneck reused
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
    int pass = 0;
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
    Rig(bool allowAny = true, unsigned stage = ModelTapData::kStageBlocks, int failLimit = 5, int learn = 2, bool tryAny = false)
        : t(&host, stage, failLimit, learn, (int) ModelTapDataB::kStageBlocks)
    {
        t.AllowAnyKernelSet(allowAny);
        t.TryAnyModel(tryAny); // the old rules unless a test asks for the try-any-model behaviour
    }
    // plays one evaluation on command list `cl`; returns whether our read was asked for
    bool Play(const Shape& s, void* cl = (void*) 0x10) { return PlayWithFollowerSize(s, 16, cl); }
    bool PlayWithFollowerSize(const Shape& s, size_t followerSize, void* cl = (void*) 0x10)
    {
        bool any = false;
        auto steps = Evaluation(s);
        for (auto& st : steps)
        {
            if (st.name.find("4h_128_0_upsample") != std::string::npos)
                st.params.resize(followerSize);
            FnInfo fi = Classify(st.name.c_str());
            fi.mod = (unsigned char) s.mod;
            Launch l;
            l.fn = std::hash<std::string>()(st.name);
            l.gx = st.gx;
            l.gy = st.gy;
            l.gz = st.gz;
            l.params = st.params.empty() ? nullptr : st.params.data();
            l.paramSize = (unsigned) st.params.size();
            l.pass = s.pass;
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
    {   // it really is the shorter evaluation, with its own kernel set
        size_t full = Evaluation(Shape{}).size(), shorter = Evaluation(reused).size();
        Check(shorter + 4 == full, "the reused shape has fewer launches than the full one");
    }
    // 155 and 113 in turn: each shape is learned on its own, both end up read
    Rig r;
    Shape a, b;
    b.extra = 0;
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

// Trying any model: the structural checks decide, the kernel set table and the stock weight records only tag the read
static void AnyModel()
{
    Shape s;
    s.extra = 130; // the writer is launch 139 (1 pre + 130 + 1 upsample + 6 chained + the writer): where Model A has it
    {   // a kernel set that is not on the table: read, tagged "unverified model", one hash line
        Rig r(false, ModelTapData::kStageBlocks, 5, 2, true);
        for (int i = 0; i < 12; i++)
            r.Play(s);
        Check(r.reads == 10 && !r.last.verified, "unlisted kernel set: read, not verified (" + std::to_string(r.reads) + ")");
        Check(r.host.Count("hash line: net=A elem=1 launches=") == 1 && r.host.Count("kernel set not tested yet") == 0, "one hash line, no 'not tested yet' line");
        Check(r.host.Count("unverified model") == 1 && r.host.Count("reading starts") == 1, "the learned line says unverified model");
        const std::string st = Tracker::StatusLine(r.t.Snapshot(), true, true);
        Check(st == "reading Model A (unverified model)", "status: " + st);
        // the lines name the file without its folder, so a long path cannot cut the hash off the end of a line
        char hex[24];
        std::snprintf(hex, sizeof hex, "%016llx", r.t.LastKernelSet());
        Check(r.host.Count(hex) == 2 && r.host.Count("model.dll#1") == 2 && r.host.Count("Another Deep Place") == 0,
              "the hash line and the learned line carry the whole hash and the short file name");
        Check(r.host.lastNewestOnly, "an unverified read asks for the newest range only");
    }
    {   // a verified read may use any range (unchanged), and says so
        Rig r(true, ModelTapData::kStageBlocks, 5, 2, true);
        Shape v;
        for (int i = 0; i < 6; i++)
            r.Play(v);
        Check(r.reads == 4 && r.last.verified && !r.host.lastNewestOnly, "a verified read asks for any range");
        Check(r.last.set == r.t.LastKernelSet() && r.last.set != 0, "the action carries the kernel set");
    }
    {   // the same with the option off: the old rule (stays off, the old line)
        Rig r(false, ModelTapData::kStageBlocks, 5, 2, false);
        for (int i = 0; i < 12; i++)
            r.Play(s);
        Check(r.reads == 0 && r.host.Count("kernel set not tested yet") == 1, "option off: unlisted kernel set stays off, as before");
    }
    {   // a listed set but no stock weight records: read when trying any model, tagged unverified; not read with the option off
        Rig r(true, ModelTapData::kStageBlocks, 5, 2, true);
        r.host.weights = -1;
        for (int i = 0; i < 8; i++)
            r.Play(s);
        Check(r.reads == 6 && !r.last.verified, "no stock weight records: read, not verified");
        Check(r.host.Count("no readout for it") == 0, "no 'no readout' refusal while trying any model");
        Rig r2(true, ModelTapData::kStageBlocks, 5, 2, true);
        for (int i = 0; i < 8; i++)
            r2.Play(s);
        Check(r2.reads == 6 && r2.last.verified, "table set and stock records: verified");
        Check(Tracker::StatusLine(r2.t.Snapshot(), true, true) == "reading Model A (stock)", "status: stock");
        Rig r3(true, ModelTapData::kStageBlocks, 5, 2, true);
        r3.host.weights = 0;
        for (int i = 0; i < 8; i++)
            r3.Play(s);
        Check(r3.reads == 0, "the records not looked up yet: only watching");
    }
    {   // plain fp16 kernels of an unknown model: learned, hash line with elem=2, read
        Rig r(false, ModelTapData::kStageBlocks, 5, 2, true);
        Shape x = s;
        x.fp8 = false;
        for (int i = 0; i < 8; i++)
            r.Play(x);
        Check(r.reads == 6 && r.last.elem == 2, "fp16 unknown model: read as 2 bytes per value");
        Check(r.host.Count("hash line: net=A elem=2") == 1, "hash line says elem=2");
    }
    {   // a block count the reader has no readout for: learned and printed before it is skipped, never read
        Rig r(false, ModelTapData::kStageBlocks, 5, 2, true);
        Shape x = s;
        x.chained = 2;
        for (int i = 0; i < 12; i++)
            r.Play(x);
        Check(r.reads == 0, "unknown block count: no read");
        Check(r.host.Count("hash line: net=? elem=1") == 1, "unknown block count: the hash line is printed (learned before skipping)");
        Check(r.host.Count("block count") >= 1 && r.t.Snapshot().unknownLayout, "unknown block count: says why");
        Check(Tracker::StatusLine(r.t.Snapshot(), false, true).find("unknown layout") != std::string::npos, "status names the unknown layout");
        Check(!r.t.Disabled(1), "the file is not switched off");
    }
    {   // a hash line is printed once per kernel set and storage, not per evaluation
        Rig r(false, ModelTapData::kStageBlocks, 5, 2, true);
        for (int i = 0; i < 40; i++)
            r.Play(s);
        Check(r.host.Count("hash line:") == 1, "one hash line for 40 evaluations");
    }
    // A shape that is not on the table is a guess from the block count: its writer must be where that network has it.
    {   // no chained launches is taken for Model B, but a writer at launch 133 is nobody's: not read, hash line first
        Rig r(false, ModelTapData::kStageBlocks, 5, 2, true);
        Shape x = s;
        x.chained = 0; // 130 + 0 + 3 = launch 133
        for (int i = 0; i < 12; i++)
            r.Play(x);
        Check(r.reads == 0, "zero chained, writer at launch 133: not read");
        int hashAt = -1, whyAt = -1;
        for (size_t i = 0; i < r.host.lines.size(); i++)
        {
            if (r.host.lines[i].find("hash line: net=B elem=1") != std::string::npos && hashAt < 0)
                hashAt = (int) i;
            if (r.host.lines[i].find("not a network the reader knows") != std::string::npos && whyAt < 0)
                whyAt = (int) i;
        }
        Check(hashAt >= 0 && whyAt > hashAt, "the hash line is logged first, then why it is not read");
        Check(r.host.Count("not a network the reader knows") == 1 && r.t.Snapshot().unknownLayout && !r.t.Disabled(1),
              "one line, an unknown layout, the file stays on");
    }
    {   // zero chained and a writer at launch 71: Model B, read
        Rig r(false, ModelTapData::kStageBlocks, 5, 2, true);
        Shape x = s;
        x.chained = 0;
        x.extra = 68; // 1 + 68 + 1 + 0 + 1 = 71
        x.rows = 48;
        x.cols = 88;
        for (int i = 0; i < 8; i++)
            r.Play(x);
        Check(r.reads == 6 && r.last.net == 1 && !r.last.verified, "writer at launch 71, no chained launches: read as Model B");
    }
    {   // Model A: 97 (bottleneck reused) and 139 are right, anything else is not
        Shape a97 = s, a50 = s, a100 = s;
        a97.extra = 88;
        a50.extra = 41;
        a100.extra = 91;
        Rig r97(false, ModelTapData::kStageBlocks, 5, 2, true), r50(false, ModelTapData::kStageBlocks, 5, 2, true),
            r100(false, ModelTapData::kStageBlocks, 5, 2, true);
        for (int i = 0; i < 8; i++)
        {
            r97.Play(a97);
            r50.Play(a50);
            r100.Play(a100);
        }
        Check(r97.reads == 6, "Model A with the writer at launch 97: read");
        Check(r50.reads == 0 && r100.reads == 0 && r50.host.Count("not a network the reader knows") == 1,
              "Model A shape with the writer at launch 50 or 100: not read");
    }
    {   // a shape on the table is never asked about its launch number
        Rig r(true, ModelTapData::kStageBlocks, 5, 2, true);
        Shape x; // writer at launch 13
        for (int i = 0; i < 6; i++)
            r.Play(x);
        Check(r.reads == 4 && r.host.Count("not a network the reader knows") == 0, "a verified shape reads whatever its launch number");
    }
    {   // an evaluation of a network we do not read proves nothing: it must not clear the run of failures
        Rig r(true, ModelTapData::kStageBlocks, 5, 2, true);
        Shape bad, odd;
        bad.paramSize = 72;
        odd.chained = 2;
        for (int i = 0; i < 12; i++)
        {
            r.Play(bad);
            r.Play(odd);
        }
        Check(r.t.Disabled(1), "five failures in a row switch the reader off even with unread networks in between");
    }
}

// The plain fp16 form: read like the fp8 one, asked for with elem 2, range check covers twice the bytes
static void Fp16()
{
    {
        Rig r;
        Shape s;
        s.fp8 = false;
        for (int i = 0; i < 8; i++)
            r.Play(s);
        Check(r.reads == 6 && r.last.elem == 2, "fp16 kernel names: read from the third evaluation, asked for as 2 bytes per value");
        Check(r.host.Count("2 bytes per value") == 0, "no fp16 refusal text");
        Rig r8;
        Shape s8;
        for (int i = 0; i < 4; i++)
            r8.Play(s8);
        Check(r8.last.elem == 1, "fp8 kernel names: 1 byte per value");
    }
    {
        // the tensor must lie in the known range for twice the bytes
        Rig r;
        r.host.rangeLimit = 72ull * 128 * 256; // enough for fp8, too small for fp16
        Shape s;
        s.fp8 = false;
        for (int i = 0; i < 6; i++)
            r.Play(s);
        Check(r.reads == 0 && r.host.Count("does not lie inside an address range") >= 1, "fp16 tensor longer than the known range: no read, says why");
    }
    // layout and decode, against hand-made values
    Check(DecodeF16(0x3C00) == 1.f && DecodeF16(0xBC00) == -1.f && DecodeF16(0x0001) == std::ldexp(1.f, -24) && DecodeF16(0x0400) == std::ldexp(1.f, -14),
          "fp16 decode: one, minus one, smallest subnormal, smallest normal");
    Check(DecodeF16(0x7BFF) == 65504.f && DecodeF16(0x3555) > 0.333f && DecodeF16(0x3555) < 0.3334f, "fp16 decode: largest, one third");
    const unsigned grid = 128;
    std::vector<unsigned char> ten((size_t) grid * 256 * 2, 0);
    bool distinct = true;
    std::set<size_t> seen;
    for (unsigned t = 0; t < grid; t += 7)
        for (unsigned k = 0; k < 256; k++)
        {
            const size_t i = ByteIndex16(grid, t, k);
            distinct &= i + 2 <= ten.size() && (i & 1) == 0 && seen.insert(i).second;
        }
    Check(distinct, "fp16 layout: every (token, channel) has its own aligned 2-byte slot inside 2 * ntok * 256 bytes");
    float w[256] = {};
    for (int k = 0; k < 256; k++)
        w[k] = 0.001f * (float) (k + 1);
    const unsigned short one = 0x3C00;
    std::memcpy(&ten[ByteIndex16(grid, 5, 7)], &one, 2);
    Check(std::fabs(ReferenceScore16(ten.data(), grid, 5, w, 0.f, 1.f) - w[7]) < 1e-7f, "fp16: one value reads its own weight");
    Check(ReferenceScore16(ten.data(), grid, 6, w, 0.f, 1.f) == 0.f, "fp16: other tokens do not see it");
    Check(ByteIndex16(grid, 3, 8) == ByteIndex16(grid, 3, 0) + (size_t) (grid / 32) * 512, "fp16: 8 channels per tile, the next tile is one tile stride on");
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
        Check(!r.t.Disabled(1) && !r.t.Snapshot().off, "two tensor addresses in turn skip reads, they never switch the reader off");
        Check(r.host.Count("keeps changing") == 1, "said once");
        Check(r.reads <= 4 && r.t.Snapshot().slotSkipped >= 15, "reads while they flip stay few, " + std::to_string(r.reads));
        {   // never a read of a wrong buffer: every read names the address of the evaluation it came from
            Rig q;
            bool ok = true;
            for (int i = 0; i < 20; i++)
            {
                const Shape& w = i & 1 ? b : a;
                if (q.Play(w) && q.last.src != w.ptr)
                    ok = false;
            }
            Check(ok, "every read names the address of its own evaluation");
        }
        {   // the address holds still again: reads resume with no help, and the status never says off
            for (int i = 0; i < 6; i++)
                r.Play(a);
            const int before = r.reads;
            r.host.now += 3000; // the flip window has passed
            for (int i = 0; i < 6; i++)
                r.Play(a);
            Check(r.reads == before + 6, "a steady address is read again");
            const std::string st = Tracker::StatusLine(r.t.Snapshot(), true, true);
            Check(st.find("off") == std::string::npos && st.find("reads skipped while the address kept changing") != std::string::npos,
                  "status: skipped, not off: " + st);
        }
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
        Check(r.t.Learned(1), "shape learned after two evaluations");
        FnInfo fi = Classify("cc_cb_clear");
        fi.mod = 1;
        bool anyRead = false;
        for (int i = 0; i < 6; i++)
        { // clears on their own: evaluations that never get to a writer
            Action a;
            Launch l;
            r.t.OnLaunch((void*) 0x10, l, fi, r.epoch, a);
            anyRead |= a.read;
        }
        Check(!anyRead && r.host.Count("skipped") == 0 && !r.t.Disabled(1), "bare clears read nothing and complain about nothing");
        Check(r.Play(s), "an evaluation after them is read as before");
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

// A clear that finds the evaluation of its list still open (the post block never came) begins afresh: the earlier writer must
// not make the next one a "second writer"
static void ClearResets()
{
    Rig r;
    Shape s;
    s.post = false;
    int reads = 0;
    for (int i = 0; i < 8; i++)
        reads += r.Play(s) ? 1 : 0;
    Check(r.host.Count("more than one writer-like launch") == 0, "evaluations without a post block do not count as two writers");
    Check(reads == 6 && !r.t.Disabled(1), "evaluations without a post block are read all the same");
}

// The kernel set: a number over the distinct kernel names of the evaluation up to the follower plus the writer's and the follower's
// parameter sizes. Only listed sets are read.
static void KernelSets()
{
    // known answers: the number must not drift (the tested list is made of such numbers)
    const unsigned long long a[3] = { NameHash("cc_alpha"), NameHash("cc_beta"), NameHash("cc_gamma") };
    const unsigned long long b[3] = { a[2], a[0], a[1] };
    const unsigned long long ha = KernelSetHash(a, 3, false, 88, 16);
    Check(ha == KernelSetHash(b, 3, false, 88, 16), "the kernel set does not depend on launch order");
    Check(ha != KernelSetHash(a, 2, false, 88, 16), "a missing name changes it");
    Check(ha != KernelSetHash(a, 3, false, 96, 16) && ha != KernelSetHash(a, 3, false, 88, 24), "parameter sizes are part of it");
    Check(KernelSetHash(a, 3, true, 88, 16) == 0 && KernelSetHash(a, 0, false, 88, 16) == 0, "too many names / none: 0, never allowed");
    Check(ha == 0x94fe36718f9b850cull, "known answer for three made-up names (algorithm changed? then every tested hash is stale): " + std::to_string(ha));
    Check(ProfileForNet(0) != nullptr && ProfileForNet(0)->setCount == 2 && ProfileForNet(0)->sets[0] && ProfileForNet(0)->sets[1], "the stock Model A profile lists the two main-network sets");

    // an evaluation whose set is not listed is learned but never read; one line gives its hash
    Rig r(false);
    Shape s;
    for (int i = 0; i < 12; i++)
        r.Play(s);
    Check(r.reads == 0, "unlisted kernel set: no read");
    Check(r.host.Count("kernel set not tested yet") == 1, "unlisted kernel set: one log line");
    Check(r.host.Count("evaluation shape learned") == 0 && !r.t.Disabled(1), "unlisted kernel set: not 'learned', the file is not switched off");
    Check(r.t.LastKernelSet() != 0, "the set number is known");
    char want[32];
    std::snprintf(want, sizeof want, "%016llx", r.t.LastKernelSet());
    Check(r.host.Count(want) == 2 && r.host.Count("hash line: net=A elem=1") == 1, "the hash line and the log line name the set");
    // the same evaluations with that set added to the list are read
    Rig w(false);
    w.t.AllowKernelSet(r.t.LastKernelSet());
    for (int i = 0; i < 6; i++)
        w.Play(s);
    Check(w.reads == 4 && w.host.Count("kernel set not tested yet") == 0, "a listed set is read");
    // another shape with other kernels is another set: not read, one more line
    Shape other = s;
    other.extra = 0;
    for (int i = 0; i < 6; i++)
        w.Play(other);
    Check(w.reads == 4 && w.host.Count("kernel set not tested yet") == 1, "a different kernel set stays off, with its own line");
    // sizes: the same names but another follower parameter size is another set
    Rig u(false);
    u.t.AllowKernelSet(r.t.LastKernelSet());
    for (int i = 0; i < 6; i++)
        u.PlayWithFollowerSize(s, 24);
    Check(u.reads == 0 && u.host.Count("kernel set not tested yet") == 1, "another follower parameter size is another set");
}

static void Passes()
{
    // two passes in one frame, each with its own tensor address: A B A B on the same model file
    Rig r;
    Shape a, b;
    a.pass = 0;
    b.pass = 1;
    b.ptr += 0x1000000;
    int reads[2] = {}, lastPass = -1;
    for (int i = 0; i < 24; i++)
    {
        if (r.Play(i & 1 ? b : a))
        {
            ++reads[i & 1];
            lastPass = r.last.pass;
        }
    }
    Check(!r.t.Disabled(1), "alternating addresses across passes: the reader stays on");
    Check(reads[0] == 11 && reads[1] == 11, "alternating addresses across passes: both passes read (" + std::to_string(reads[0]) + "/" + std::to_string(reads[1]) + ")");
    Check(lastPass == 1, "the action names the pass");
    Check(r.host.Count("second evaluation slot") == 0, "no wrong 'second slot' reason");
    Check(r.host.Count("multipass") == 1, "multipass is said once, as multipass");
    // within one pass two addresses really are a second slot
    Rig z;
    Shape c = a, d = a;
    d.ptr += 0x1000000;
    for (int i = 0; i < 24; i++)
        z.Play(i & 1 ? d : c);
    Check(!z.t.Disabled(1) && z.host.Count("within one pass") >= 1, "two addresses in one pass: skipped, not off");
    // three passes
    Rig y;
    Shape p[3];
    for (int i = 0; i < 3; i++)
    {
        p[i].pass = i;
        p[i].ptr += (unsigned long long) i * 0x1000000;
    }
    int n = 0;
    for (int i = 0; i < 30; i++)
        n += y.Play(p[i % 3]) ? 1 : 0;
    Check(!y.t.Disabled(1) && n == 28, "three passes: all read (" + std::to_string(n) + ")");
    // a pass the glue could not number
    Rig x;
    Shape m = a;
    m.pass = -1;
    for (int i = 0; i < 8; i++)
        x.Play(m);
    Check(x.reads == 0 && x.host.Count("more passes than the tap serves") == 1, "an unnumbered pass is not read, one line");
}

static void Misc()
{
    {   // a misaligned address would fault our kernel: refused
        Shape s;
        s.ptr += 8;
        Negative("misaligned tensor address", s, "16-byte aligned");
    }
    {   // parameters that cannot be read
        Rig r;
        r.host.copyOk = false;
        Shape s;
        for (int i = 0; i < 8; i++)
            r.Play(s);
        Check(r.reads == 0 && r.host.Count("unexpected parameter size") >= 1, "unreadable writer parameters: no read, says why");
    }
}

static void Scanner()
{
    // the streaming scan finds a record whatever the pieces: one byte at a time, odd sizes, a record that straddles pieces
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
    auto r1 = noise(300, 21), r2 = noise(64, 22), r3 = noise(4000, 23);
    std::vector<unsigned char> f = noise(500, 1);
    f.insert(f.end(), r1.begin(), r1.end());
    auto g = noise(777, 2);
    f.insert(f.end(), g.begin(), g.end());
    f.insert(f.end(), r2.begin(), r2.end());
    f.insert(f.end(), r3.begin(), r3.end());
    auto tail = noise(50, 3);
    f.insert(f.end(), tail.begin(), tail.end());
    std::vector<RecEntry> list = { RecMake(r1.data(), r1.size()), RecMake(r2.data(), r2.size()), RecMake(r3.data(), r3.size()) };
    for (size_t piece : { (size_t) 1, (size_t) 7, (size_t) 63, (size_t) 64, (size_t) 100, (size_t) 4096, f.size() })
    {
        RecScanner sc(list.data(), 3);
        for (size_t o = 0; o < f.size(); o += piece)
            sc.Feed(f.data() + o, (std::min) (piece, f.size() - o));
        Check(sc.Found() == 3 && sc.Done(), "streaming scan finds all three records in pieces of " + std::to_string(piece));
    }
    auto cut = f;
    cut[500 + 299] ^= 1; // the last byte of the first record
    RecScanner sc(list.data(), 3);
    sc.Feed(cut.data(), cut.size());
    Check(sc.Found() == 2, "a record with its last byte changed is not found");
}

// An evaluation of a network we do not read (the small network, or another pass's other preset) is a plain skip: it never
// counts toward switching the reader off, and the reader that gave up starts again when a shape is learned
static void SkipsAndRearm()
{
    Shape big, small;
    small.chained = 2;
    {   // small-network evaluations only: said once, counted, the reader stays on
        Rig r;
        for (int i = 0; i < 40; i++)
            r.Play(small);
        const auto sum = r.t.Snapshot();
        Check(!r.t.Disabled(1) && !sum.off, "40 small-network evaluations never switch the reader off");
        Check(sum.networksSkipped == 40, "each small-network evaluation is counted, " + std::to_string(sum.networksSkipped));
        Check(r.host.Count("block count") == 1 && r.host.Count("switched off") == 0, "one line, no switch-off");
    }
    {   // the multipass order seen in a game: the small network comes before the main one's shape is learned, and in turn
        Rig r;
        for (int i = 0; i < 24; i++)
        {
            r.Play(small, (void*) 0x20);
            r.Play(big, (void*) 0x10);
        }
        Check(!r.t.Disabled(1) && r.reads == 22, "main and small in turn: the main one is learned and read (" + std::to_string(r.reads) + ")");
        Check(r.t.Snapshot().networksSkipped == 24, "and the small ones are counted");
    }
    {   // five small ones first (the case that switched the reader off in a game), then the main one
        Rig r;
        for (int i = 0; i < 7; i++)
            r.Play(small, (void*) 0x20);
        for (int i = 0; i < 6; i++)
            r.Play(big);
        Check(!r.t.Disabled(1) && r.reads == 4, "small ones first do not keep the main one from being read");
    }
    {   // a real failure still switches it off, and the summary says why
        Rig r;
        Shape bad = big;
        bad.paramSize = 72;
        for (int i = 0; i < 6; i++)
            r.Play(bad);
        const auto sum = r.t.Snapshot();
        Check(r.t.Disabled(1) && sum.off && sum.failures >= 5 && sum.lastFailure == R_PARAMSIZE,
              "real failures switch off and the summary names the last one");
        // small ones in between do not rescue it nor add to it
        const int before = sum.failures;
        for (int i = 0; i < 3; i++)
            r.Play(small);
        Check(r.t.Snapshot().failures == before && r.t.Disabled(1), "skips change no failure count");
    }
    {   // a good evaluation breaks a run: failures are only counted in a row
        Rig r;
        Shape bad = big;
        bad.paramSize = 72;
        for (int i = 0; i < 20; i++)
        {
            for (int k = 0; k < 4; k++)
                r.Play(bad);
            r.Play(big);
        }
        Check(!r.t.Disabled(1), "four failures, one good evaluation, again and again: never five in a row");
    }
    {   // a failure of a learned shape (misaligned address) is followed by a right follower every time: the right follower
        // must not erase the failure it follows, so five in a row switch the reader off
        Rig r;
        for (int i = 0; i < 3; i++)
            r.Play(big);
        Shape bad = big;
        bad.ptr += 8;
        for (int i = 0; i < 6; i++)
            r.Play(bad);
        Check(r.t.Disabled(1) && r.t.Snapshot().lastFailure == R_ALIGN, "misaligned addresses on a learned shape switch the reader off");
    }
    {   // the same for an address outside every known buffer
        Rig r;
        for (int i = 0; i < 3; i++)
            r.Play(big);
        r.host.inRange = false;
        for (int i = 0; i < 6; i++)
            r.Play(big);
        Check(r.t.Disabled(1) && r.t.Snapshot().lastFailure == R_RANGE, "addresses outside the known buffers switch the reader off");
    }
    {   // the view hook is not in place yet: the ranges are unknown, which is waiting (one note), never a failure; once the
        // hook is up the same unknown range counts as a failure again
        Rig r;
        for (int i = 0; i < 3; i++)
            r.Play(big);
        r.host.inRange = false;
        r.host.hookUp = false;
        for (int i = 0; i < 20; i++)
            r.Play(big);
        Check(!r.t.Disabled(1) && r.t.Snapshot().failures == 0 && r.host.Count("view-creation hook is not in place") == 1,
              "no view hook yet: waiting, one note, no failure counted");
        r.host.hookUp = true;
        for (int i = 0; i < 6; i++)
            r.Play(big);
        Check(r.t.Disabled(1) && r.t.Snapshot().lastFailure == R_RANGE, "the hook is up: an unknown range counts and switches off");
    }
    {   // the texts of the status line
        using S = Tracker::Summary;
        S none;
        Check(Tracker::StatusLine(none, false, false) == "waiting for the model", "text: waiting");
        Check(Tracker::StatusLine(none, false, true) == "ready, not reading yet (see log)", "text: ready, not reading");
        Check(Tracker::StatusLine(none, false, true, true).find("could not be made") != std::string::npos &&
                  Tracker::StatusLine(none, false, true, true).find("ready") == std::string::npos,
              "text: our kernel or buffers could not be made, not 'ready'");
        S direct;
        direct.off = true;
        direct.offCount = 1;
        direct.direct = true;
        direct.lastFailure = R_MULTI;
        const std::string d = Tracker::StatusLine(direct, false, true);
        Check(d.find("off: several kernels") == 0 && d.find("after 0 failures") == std::string::npos,
              "text: a direct switch-off gives its reason, never 'after 0 failures': " + d);
        S run = direct;
        run.direct = false;
        run.failures = 5;
        run.lastFailure = R_ALIGN;
        Check(Tracker::StatusLine(run, false, true).find("off after 5 failures in a row: ") == 0, "text: a run of failures");
        const std::string rd = Tracker::StatusLine(run, true, true);
        Check(rd.find("reading") == 0 && rd.find("1 model file off (off after 5 failures") != std::string::npos,
              "text: reading comes first, then the model files that are off: " + rd);
        Check(std::string(Tracker::TextOf(R_SLOT)).find("keeps changing") != std::string::npos, "text: address keeps changing");
    }
    {   // a direct switch-off (two kernels in one call) shows in the summary as direct, with its reason; a caller that is no
        // model file (module 0) is not reported as a model file that is off
        Rig r;
        r.t.NoteMulti(1);
        Check(r.t.Snapshot().off && r.t.Snapshot().direct && r.t.Snapshot().lastFailure == R_MULTI, "NoteMulti: direct, with its reason");
        Rig r0;
        r0.t.NoteMulti(0);
        Check(!r0.t.Snapshot().off, "module 0 switched off is not a model file that is off");
    }
    {   // two model files off: the line names the first one and counts the rest
        Rig r;
        Shape a2 = big, b2 = big;
        a2.mod = 1;
        b2.mod = 2;
        a2.paramSize = b2.paramSize = 72;
        for (int i = 0; i < 6; i++)
        {
            r.Play(a2);
            r.Play(b2);
        }
        const auto sum = r.t.Snapshot();
        const std::string line = Tracker::StatusLine(sum, false, true);
        Check(sum.offCount == 2 && line.find("(and 1 more model file off)") != std::string::npos,
              "the status line counts the other model file that is off: " + line);
        Check(Tracker::StatusLine(r.t.Snapshot(), false, true).find("off after ") == 0, "and still names the failures");
    }
    {   // the reader that gave up starts again on a newly learned shape of a tested kernel set
        Rig r;
        Shape bad = big;
        bad.paramSize = 72;
        for (int i = 0; i < 2; i++)
            r.Play(big);
        for (int i = 0; i < 6; i++)
            r.Play(bad);
        Check(r.t.Disabled(1), "switched off by failures");
        const int before = r.reads;
        Shape other = big;
        other.extra = 0; // the evaluation with the bottleneck reused: a shape of its own
        for (int i = 0; i < 6; i++)
            r.Play(other);
        Check(!r.t.Disabled(1) && r.reads > before && r.host.Count("reader starts again") == 1,
              "a shape learned afterwards starts it again, with one line");
    }
}

// The small network (Model B): no blocks between the 256-channel upsample and the writer, its own readout, and a kernel set that
// is not on the tested list (the NBA run's hash is, this test shape's is not)
static void ModelB()
{
    Shape big, small;
    small.chained = (int) ModelTapDataB::kStageBlocks;
    small.extra = 2;
    small.rows = 48;
    small.cols = 88; // another grid than the main network's, taken from the writer's parameters like Model A's
    small.ptr = 0x7400000000ull;

    Check(ModelTapDataB::kStageBlocks == 0 && ModelTapData::kStageBlocks == 6, "stage block counts: small 0, main 6");
    bool finite = true;
    for (float v : ModelTapDataB::kWeights)
        finite &= std::isfinite(v);
    Check(finite && std::isfinite(ModelTapDataB::kBias) && ModelTapDataB::kGain == 1.f &&
              sizeof(ModelTapDataB::kWeights) / sizeof(float) == 256,
          "Model B readout numbers: 256 finite weights, bias, gain 1");
    Check(ProfileForNet(1) != nullptr && ProfileForNet(1)->setCount == 1 && ProfileForNet(1)->sets[0] == 0x023e4904a1f30236ull,
          "Model B tested list holds the kernel set learned in the NBA run (023e4904a1f30236)");

    {   // read like Model A once its set is allowed: the action names the network and the grid of its own writer
        Rig r(true);
        int n = 0;
        for (int i = 0; i < 6; i++)
            n += r.Play(small) ? 1 : 0;
        Check(n == 4 && r.reads == 4, "Model B is learned and read (" + std::to_string(n) + ")");
        Check(r.last.net == 1 && r.last.rows == 48 && r.last.cols == 88 && r.last.ntok == 48u * 88u,
              "the action says Model B and its grid");
        Check(r.host.Count("Model B") >= 1 && r.host.Count("reading starts") == 1, "the learned line names Model B");
        Check(r.host.Count("profile stock Model B") == 1, "the learned line names the profile");
        const std::string st = Tracker::StatusLine(r.t.Snapshot(), true, true);
        Check(st == "reading Model B (stock)", "status names the model: " + st);
        Check(r.t.Snapshot().networksSkipped == 0, "Model B evaluations are not 'skipped networks'");
    }
    {   // a kernel set that is not listed: learned, never read, one log line with the hash and the launch counts, the file stays on
        Rig r(false);
        for (int i = 0; i < 12; i++)
            r.Play(small);
        Check(r.reads == 0, "Model B: no read while its kernel set is unlisted");
        Check(r.host.Count("kernel set not tested yet") == 1 && r.host.Count("Model B") == 1, "one line, naming Model B");
        char want[32];
        std::snprintf(want, sizeof want, "%016llx", r.t.LastKernelSet());
        Check(r.t.LastKernelSet() != 0 && r.host.Count(want) == 2 && r.host.Count("hash line: net=B elem=1") == 1, "the lines give the hash");
        Check(r.host.Count("launches") == 2 && r.host.Count("the writer is launch") == 1, "the lines give the launch counts");
        Check(!r.t.Disabled(1) && !r.t.Snapshot().off, "the file is not switched off by it");
        const std::string st = Tracker::StatusLine(r.t.Snapshot(), false, true);
        Check(st.find("Model B: kernel set not recognised yet") != std::string::npos, "status says it in words: " + st);
        // adding the hash (what listing a hash does) lets it read
        Rig w(false);
        w.t.AllowKernelSet(r.t.LastKernelSet());
        for (int i = 0; i < 6; i++)
            w.Play(small);
        Check(w.reads == 4 && w.last.net == 1, "with its hash on the list Model B is read");
    }
    {   // Model A and Model B in turn on two passes (Pass2Preset 2): each is read with its own readout, A needs only its own listing
        Rig a0(false);
        for (int i = 0; i < 6; i++)
            a0.Play(big);
        const unsigned long long setA = a0.t.LastKernelSet();
        Rig r(false);
        r.t.AllowKernelSet(setA);
        Shape p1 = small;
        p1.pass = 1;
        int nets[2] = {};
        for (int i = 0; i < 24; i++)
        {
            const bool isB = i & 1;
            if (r.Play(isB ? p1 : big, isB ? (void*) 0x20 : (void*) 0x10))
                ++nets[r.last.net];
        }
        Check(nets[0] == 10 && nets[1] == 0, "A is read, the unlisted B is not (" + std::to_string(nets[0]) + "/" + std::to_string(nets[1]) + ")");
        Check(!r.t.Disabled(1), "the unlisted B never switches the main network's reader off");
        const std::string st = Tracker::StatusLine(r.t.Snapshot(), true, true);
        Check(st.find("reading Model A") == 0 && st.find("Model B: kernel set not recognised yet") != std::string::npos,
              "status: reads A, says B is not recognised: " + st);
        // now B's hash too: both are read, the action names the pass and network of each
        Rig both(false);
        both.t.AllowKernelSet(setA);
        both.t.AllowKernelSet(r.t.LastKernelSet());
        int cnt[2] = {};
        int passOf[2] = { -1, -1 };
        Rig bset(false);
        for (int i = 0; i < 6; i++)
            bset.Play(small);
        both.t.AllowKernelSet(bset.t.LastKernelSet());
        for (int i = 0; i < 24; i++)
        {
            const bool isB = i & 1;
            if (both.Play(isB ? p1 : big, isB ? (void*) 0x20 : (void*) 0x10))
            {
                ++cnt[both.last.net];
                passOf[both.last.net] = both.last.pass;
            }
        }
        Check(cnt[0] == 10 && cnt[1] == 10 && passOf[0] == 0 && passOf[1] == 1, "both networks read on their own passes");
    }
    {   // a block count that is neither network's stays a plain skip
        Rig r(true);
        Shape odd = small;
        odd.chained = 1;
        for (int i = 0; i < 12; i++)
            r.Play(odd);
        Check(r.reads == 0 && !r.t.Disabled(1) && r.t.Snapshot().networksSkipped == 12, "another block count: skipped, counted");
    }
}

// The profile table (ModelTapProfiles.h): the one list of what the reader may run on
static void Profiles()
{
    Check(kProfileCount >= 2, "the table holds the stock Model A and Model B profiles");
    bool shapeOk = true, weightsOk = true, namesOk = true, setsOk = true;
    for (unsigned i = 0; i < kProfileCount; i++)
    {
        const Profile& p = kProfiles[i];
        shapeOk &= (p.net == 0 || p.net == 1) && (p.elem == 1 || p.elem == 2);
        namesOk &= p.name != nullptr && p.name[0] != 0;
        weightsOk &= p.weights != nullptr && std::isfinite(p.bias) && std::isfinite(p.gain) && p.weights16 != nullptr &&
                     std::isfinite(p.bias16) && std::isfinite(p.gain16);
        for (int k = 0; weightsOk && k < 256; k++)
            weightsOk &= std::isfinite(p.weights[k]) && std::isfinite(p.weights16[k]);
        for (unsigned s = 0; s < p.setCount; s++)
        {
            setsOk &= p.sets[s] != 0;
            for (unsigned j = 0; j < kProfileCount; j++)
                for (unsigned t = 0; t < kProfiles[j].setCount; t++)
                    if (!(i == j && s == t))
                        setsOk &= kProfiles[j].sets[t] != p.sets[s]; // a hash is listed once
        }
    }
    Check(shapeOk, "every profile: net 0 or 1, bytes per value 1 or 2");
    Check(namesOk, "every profile has a name");
    Check(weightsOk, "every profile has 256 finite weights, bias and gain");
    Check(setsOk, "kernel set hashes are non-zero and listed once across the table");
    Check(ProfileForNet(0) != nullptr && ProfileForNet(1) != nullptr && ProfileForNet(2) == nullptr, "a profile per network, none for others");
    Check(ProfileForNet(0)->stageBlocks == 6 && ProfileForNet(1)->stageBlocks == 0, "stage block counts: Model A 6, Model B 0");
    Check(ProfileForNet(0)->weights == ModelTapData::kWeights && ProfileForNet(1)->weights == ModelTapDataB::kWeightsStock,
          "the stock profiles carry the stock readouts");
    // Model A keeps one readout for both storages; Model B's stock fp8 tensors keep the earlier fit (ramp midpoint tuned in
    // play), only its plain fp16 tensors use the joint fit
    {
        const Readout a1 = ReadoutFor(0, 1), a2 = ReadoutFor(0, 2), b1 = ReadoutFor(1, 1), b2 = ReadoutFor(1, 2);
        Check(a1.weights == ModelTapData::kWeights && a2.weights == ModelTapData::kWeights && a1.bias == ModelTapData::kBias &&
                  a2.bias == ModelTapData::kBias,
              "Model A: one readout for fp8 and fp16");
        Check(b1.weights == ModelTapDataB::kWeightsStock && b1.bias == ModelTapDataB::kBiasStock && b1.gain == ModelTapDataB::kGainStock,
              "Model B, stock fp8 tensors: the earlier fit");
        Check(b2.weights == ModelTapDataB::kWeights && b2.bias == ModelTapDataB::kBias && b2.gain == ModelTapDataB::kGain,
              "Model B, plain fp16 tensors: the joint fit");
        Check(std::fabs(ModelTapDataB::kBiasStock - 0.160405776f) < 1e-9f, "the earlier fit's bias is the one that was in play");
        bool differ = false;
        for (int k = 0; k < 256; k++)
            differ |= ModelTapDataB::kWeights[k] != ModelTapDataB::kWeightsStock[k];
        Check(differ && ModelTapDataB::kBias != ModelTapDataB::kBiasStock, "the two Model B sets are different sets");
        Check(ReadoutFor(2, 1).weights == nullptr, "no readout for a network without a profile");
    }
    Check(WriterLaunchFits(0, 139) && WriterLaunchFits(0, 97) && WriterLaunchFits(1, 71) && !WriterLaunchFits(1, 139) &&
              !WriterLaunchFits(0, 71) && !WriterLaunchFits(0, 0) && !WriterLaunchFits(2, 71),
          "writer launch numbers: A 97 or 139, B 71");
    Check(ProfileForSet(0x73489de9ca4ba309ull, 0) == ProfileForNet(0) && ProfileForSet(0x4beb29b5778793cbull, 0) == ProfileForNet(0),
          "Model A's two kernel sets are listed");
    Check(ProfileForSet(0x023e4904a1f30236ull, 1) == ProfileForNet(1), "Model B's kernel set is listed");
    Check(ProfileForSet(0x023e4904a1f30236ull, 0) == nullptr && ProfileForSet(0x73489de9ca4ba309ull, 1) == nullptr,
          "a set listed for one network does not count for the other");
    Check(ProfileForSet(0x1234ull, 0) == nullptr && ProfileForSet(0, 0) == nullptr, "an unlisted hash or 0 has no profile");
    Check(std::string(ProfileName(0)) == "stock Model A" && std::string(ProfileName(1)) == "stock Model B", "profile names");
}

int main()
{
    ModelB();
    Profiles();
    ClearResets();
    KernelSets();
    Passes();
    Misc();
    Scanner();
    Names();
    Layout();
    Data();
    RecordKey();
    Positives();
    Fp16();
    AnyModel();
    Negatives();
    SkipsAndRearm();
    if (fails)
    {
        std::printf("%d check(s) failed\n", fails);
        return 1;
    }
    std::printf("model_tap_core_smoke: all checks passed\n");
    return 0;
}
