// x64 MSVC: cl /std:c++20 /EHsc /W4 /WX /O2 tests/nr_view_swap_smoke.cpp
// The per-view state swap of OptiScaler/shaders/dlssnr/DlssNr_Dx12.cpp (SwapView): what a view's features were built
// with (the rebuild key, the compile epoch and whether the create ran a custom set's parent, the engine's motion copy)
// belongs to the view. A member that stays shared lets the other views keep old kernels or an engine feature that
// already failed. The test reads the source: the swap list must name these members, and the engine's motion copy must be
// parked with the view's other surfaces.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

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
    std::ifstream in("OptiScaler/shaders/dlssnr/DlssNr_Dx12.cpp", std::ios::binary);
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    const size_t from = text.find("void SwapView(ViewState& v)");
    const size_t to = text.find("#undef NR_VIEW_SWAP", from);
    CHECK(from != std::string::npos && to != std::string::npos);
    const std::string swap = text.substr(from, to - from);
    for (const char* member : { "builtWeightsSet", "regsEpochAtCreate", "regsWaitingAtCreate", "engineMotion",
                                "engineMotionW", "engineMotionH", "engineMotionFormat", "builtPreset", "feature" })
        CHECK(swap.find(std::string("NR_VIEW_SWAP(") + member + ")") != std::string::npos);

    // The motion copy is parked with the view's other resources (ParkLoadedView)
    const size_t park = text.find("void ParkLoadedView()");
    const size_t parkEnd = text.find("void ParkSlot(int slot)", park);
    CHECK(park != std::string::npos && parkEnd != std::string::npos);
    CHECK(text.substr(park, parkEnd - park).find("&g_nr.engineMotion") != std::string::npos);

    // The compile epoch is read in the create of the view's main feature only
    const size_t select = text.find("void SelectWeights(const Config& cfg, bool primary");
    CHECK(select != std::string::npos);
    const std::string body = text.substr(select, 2200);
    CHECK(body.find("if (primary)") != std::string::npos);
    CHECK(text.find("SelectWeights(cfg, true);") != std::string::npos);

    if (failures)
        printf("%d FAILED\n", failures);
    else
        printf("nr_view_swap_smoke: all passed\n");
    return failures ? 1 : 0;
}
