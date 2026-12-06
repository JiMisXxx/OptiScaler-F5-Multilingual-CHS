#pragma once
// Stand-in for OptiScaler's precompiled header, only for tests/model_tap_glue_gpu.cpp (which compiles dlssnr/ModelTap.cpp itself):
// logging goes to a list the test reads, and the option is a switch the test sets.
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <format>
#include <mutex>
#include <string>
#include <vector>

namespace TapTestStub
{
inline std::mutex g_logMutex;
inline std::vector<std::string> g_log;
inline bool g_verbose = false;
inline bool g_skinMask = true; // [DlssNr] ModelSkinMask
inline bool g_anyModel = true; // [DlssNr] ModelSkinMaskAnyModel
inline void Add(const char* level, std::string s)
{
    std::lock_guard<std::mutex> g(g_logMutex);
    if (g_verbose)
        std::printf("    [%s] %s\n", level, s.c_str());
    g_log.push_back(std::move(s));
}
} // namespace TapTestStub

#define LOG_INFO(...) TapTestStub::Add("info", std::format(__VA_ARGS__))
#define LOG_WARN(...) TapTestStub::Add("warn", std::format(__VA_ARGS__))
#define LOG_ERROR(...) TapTestStub::Add("error", std::format(__VA_ARGS__))

struct TapTestOption
{
    bool value_or_default() const { return TapTestStub::g_skinMask; }
};
struct TapTestOptionAny
{
    bool value_or_default() const { return TapTestStub::g_anyModel; }
};
struct Config
{
    TapTestOption DlssNrModelSkinMask;
    TapTestOptionAny DlssNrModelSkinMaskAnyModel;
    static Config* Instance()
    {
        static Config c;
        return &c;
    }
};
