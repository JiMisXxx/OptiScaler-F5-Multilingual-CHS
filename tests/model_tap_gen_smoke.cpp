// Host test: the generated readout kernel header (dlssnr/ModelTapKernel.h) is what tools/model_tap/gen_kernel.py writes. It runs the
// generator into a temporary file and compares the bytes, so the header cannot be edited by hand or the generator changed without the
// other. (ModelTapData.h is not regenerated here: its input, the fitted readout file, is not in the repository; the header records the
// file's SHA-256.) Needs Python on the PATH ("python", or the "py -3" launcher).
//
// Build: cl /nologo /std:c++20 /EHsc /W4 tests/model_tap_gen_smoke.cpp
// Run:   model_tap_gen_smoke.exe        (from the repository root)
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static std::vector<char> ReadAll(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main()
{
    const std::string out = (std::filesystem::temp_directory_path() / "model_tap_kernel_regen.h").generic_string();
    std::remove(out.c_str());
    int rc = std::system(("python tools/model_tap/gen_kernel.py \"" + out + "\" > nul 2>&1").c_str());
    if (rc != 0)
        rc = std::system(("py -3 tools/model_tap/gen_kernel.py \"" + out + "\" > nul 2>&1").c_str());
    if (rc != 0)
    {
        std::printf("FAIL: could not run tools/model_tap/gen_kernel.py (Python on the PATH is needed, exit %d)\n", rc);
        return 1;
    }
    const auto made = ReadAll(out), kept = ReadAll("OptiScaler/dlssnr/ModelTapKernel.h");
    std::remove(out.c_str());
    if (made.empty() || kept.empty())
    {
        std::printf("FAIL: generator output or OptiScaler/dlssnr/ModelTapKernel.h could not be read (run from the repository root)\n");
        return 1;
    }
    if (made != kept)
    {
        std::printf("FAIL: ModelTapKernel.h differs from what tools/model_tap/gen_kernel.py writes (%zu vs %zu bytes): regenerate it\n",
                    kept.size(), made.size());
        return 1;
    }
    std::printf("model_tap_gen_smoke: ModelTapKernel.h equals the generator's output (%zu bytes)\n", kept.size());
    return 0;
}
