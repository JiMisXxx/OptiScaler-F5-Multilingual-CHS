// x64 MSVC: cl /std:c++20 /EHsc /W4 /WX /O2 tests/nr_safe_start_smoke.cpp
// The safe start marker (OptiScaler/dlssnr/DlssNr_SafeStart.h): written before a risky create, removed after 300
// frames, when Neural Rendering is turned off alive, on a clean exit or when another set is latched; a line left by a
// dead session holds that set with that recipe back until Try again or a changed recipe.
#include "../OptiScaler/dlssnr/DlssNr_SafeStart.h"

#include <cstdio>
#include <fstream>

using namespace DlssNr::SafeStart;

static int failures = 0;
#define CHECK(c)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            printf("FAIL line %d: %s\n", __LINE__, #c);                                                                \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

int main()
{
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "nr_safe_start_smoke";
    std::error_code ec;
    fs::remove_all(dir, ec);
    const fs::path file = dir / "trying.txt";

    // Armed, then the game dies: the next start holds that set with that recipe back
    {
        Marker m(file);
        m.Arm("My V8c", "aa", "My V8c");
        CHECK(m.Armed() && fs::exists(file));
        CHECK(!m.Held("My V8c", "aa")); // this session is trying it, it is not held back from itself
    }
    {
        // One dead session is not enough: the same set runs again (and counts as the second try)
        Marker m(file);
        CHECK(!m.Held("My V8c", "aa") && m.HasName("My V8c"));
        m.Arm("My V8c", "aa", "My V8c");
        CHECK(m.Lines().size() == 1 && m.Lines()[0].dead == 2);
    }
    {
        Marker m(file);
        CHECK(m.Held("My V8c", "aa")); // two dead sessions in a row
        CHECK(m.Held("my v8c", "aa")); // names are not case sensitive
        CHECK(!m.Held("My V8c", "bb")); // another recipe is another set
        CHECK(!m.Held("V8c", "aa"));
        CHECK(m.HasName("My V8c") && !m.HasName("V8c"));
        m.TryAgain("My V8c");
        CHECK(!m.Held("My V8c", "aa") && !fs::exists(file));
    }

    // A session that got through its frames clears the count: a dead one before it does not add up with a later one
    {
        { Marker m(file); m.Arm("My V8c", "aa", "My V8c"); } // dead
        {
            Marker m(file);
            m.Arm("My V8c", "aa", "My V8c"); // second try, goes through
            for (unsigned long long f = 1; f <= kSafeFrames; f++)
                m.NoteFrame("My V8c", true, f);
            CHECK(!fs::exists(file));
        }
        { Marker m(file); m.Arm("My V8c", "aa", "My V8c"); } // dead again
        Marker m(file);
        CHECK(!m.Held("My V8c", "aa")); // one dead session since the last good one
        m.TryAgain("My V8c");
    }

    // A device removed while the set is on trial holds it back at the next start at once, and the frames that follow do
    // not take the line away
    {
        {
            Marker m(file);
            m.Arm("My V8c", "aa", "My V8c");
            m.NoteFrame("My V8c", true, 1);
            m.DeviceLost();
            for (unsigned long long f = 2; f <= kSafeFrames + 10; f++)
                m.NoteFrame("My V8c", true, f);
            m.NoteFrame("My V8c", false, 999); // Neural Rendering turned off afterwards: still no
        }
        Marker m(file);
        CHECK(m.Held("My V8c", "aa"));
        m.TryAgain("My V8c");
    }

    // A marker file of the older format (name, hash) counts as one dead session
    {
        { std::ofstream out(file, std::ios::binary); out << "My V8c\taa\n"; }
        Marker m(file);
        CHECK(!m.Held("My V8c", "aa") && m.Lines().size() == 1 && m.Lines()[0].dead == 1);
        m.TryAgain("My V8c");
    }

    // 300 distinct frames take the line away; calls inside one frame count once
    {
        Marker m(file);
        m.Arm("My V8c", "aa", "My V8c");
        for (int i = 0; i < 1000; i++)
            m.NoteFrame("My V8c", true, 5); // one frame, many calls
        CHECK(m.Armed() && fs::exists(file));
        // the frame above counted once: 298 more is 299, the next one is the 300th
        for (unsigned long long f = 100; f < 100 + kSafeFrames - 2; f++)
            m.NoteFrame("My V8c", true, f);
        CHECK(m.Armed());
        m.NoteFrame("My V8c", true, 1000);
        CHECK(!m.Armed() && !fs::exists(file));
        m.Arm("My V8c", "aa", "My V8c"); // through its frames this time: not armed again until Neural Rendering is cycled
        CHECK(!m.Armed());
        m.NoteFrame("My V8c", false, 1001);
        m.Arm("My V8c", "aa", "My V8c");
        CHECK(m.Armed());
        m.CleanExit();
        CHECK(!m.Armed() && !fs::exists(file));
    }

    // A set that is not the latched one is not armed; turning Neural Rendering off alive and a latched change disarm
    {
        Marker m(file);
        m.Arm("My V8c", "aa", "V8");
        CHECK(!m.Armed() && !fs::exists(file));
        m.Arm("My V8c", "aa", "My V8c");
        m.NoteFrame("My V8c", false, 1);
        CHECK(!m.Armed() && !fs::exists(file));
        m.Arm("My V8c", "aa", "My V8c");
        m.NoteFrame("V8", true, 2);
        CHECK(!m.Armed() && !fs::exists(file));
        m.Arm("", "", "");
        CHECK(!m.Armed());
    }

    // Kernels applied in two steps (some compiled kernels first, the rest later): a run that got through its frames
    // with fewer of them is on trial again when more are applied, and one that died then is counted
    {
        fs::remove_all(dir, ec);
        Marker m(file);
        m.Arm("My C", "cc", "My C", 1);
        for (unsigned long long f = 1; f <= kSafeFrames + 1; ++f)
            m.NoteFrame("My C", true, f);
        CHECK(!m.Armed() && !fs::exists(file));
        m.Arm("My C", "cc", "My C", 1); // the same applied kernels: nothing to try again
        CHECK(!m.Armed());
        m.Arm("My C", "cc", "My C", 2); // more of them are applied now
        CHECK(m.Armed() && fs::exists(file));
    }
    { // that second step dies: the line is there for the next start
        Marker m(file);
        CHECK(m.HasName("My C") && m.Lines()[0].dead == 1);
        fs::remove_all(dir, ec);
    }

    // Two sets that each died are both remembered; a recipe change arms the new identity and drops the old line
    {
        for (int i = 0; i < kHoldAfter; i++)
        {
            { Marker m(file); m.Arm("My A", "1", "My A"); }
            { Marker m(file); m.Arm("My B", "2", "My B"); }
        }
        Marker m(file);
        CHECK(m.Held("My A", "1") && m.Lines().size() == 2);
        m.TryAgain("My A");
        CHECK(!m.Held("My A", "1") && m.Held("My B", "2"));
        m.Arm("My A", "3", "My A");
        m.Arm("My A", "4", "My A");
        int a = 0;
        for (const auto& l : m.Lines())
            a += l.name == "My A";
        CHECK(a == 1);
    }

    // Two engine sets in turn (names with parentheses and a plus): the one that died is held back, the other still runs,
    // and switching between them in a good session takes only the line of the one that was on trial away
    {
        fs::remove_all(dir, ec);
        const std::string nvfp4 = "NVFP4 (RTX 50)", int8 = "INT8 (RTX 30+)", fp8 = "FP8 (RTX 30+)";
        for (int i = 0; i < kHoldAfter; i++)
            { Marker m(file); m.Arm(nvfp4, "e=1", nvfp4); }
        {
            Marker m(file);
            CHECK(m.Held(nvfp4, "e=1") && !m.Held(int8, "e=1") && !m.Held(fp8, "e=1"));
            m.Arm(int8, "e=1", int8); // the player tries INT8 instead
            CHECK(m.Armed() && m.HasName(nvfp4) && m.HasName(int8));
            m.NoteFrame(int8, false, 10); // Neural Rendering off while alive: INT8's line goes, NVFP4's stays
            CHECK(!m.Armed() && m.HasName(nvfp4) && !m.HasName(int8) && m.Held(nvfp4, "e=1"));
            m.Arm(fp8, "e=1", fp8);
            m.NoteFrame(fp8, true, 1);
            CHECK(m.Armed() && m.HasName(fp8));
            m.NoteFrame(int8, true, 2); // the latched set moved to INT8: FP8 is not on trial any more
            CHECK(!m.Armed() && !m.HasName(fp8) && m.Held(nvfp4, "e=1"));
        }
        fs::remove_all(dir, ec);
    }

    fs::remove_all(dir, ec);
    if (failures)
        printf("%d FAILED\n", failures);
    else
        printf("nr_safe_start_smoke: all passed\n");
    return failures ? 1 : 0;
}
