#pragma once

// 显示层翻译钩子：规则头文件保持纯英文，由宿主在启动时挂上 OptiI18n::Text。
// 不挂钩子（英文模式、单元测试）时输出与上游逐字一致。

#include <cstdarg>
#include <cstdio>
#include <string>

namespace DlssNr::Tr
{
using Fn = const char* (*)(const char*);

inline Fn fn = nullptr;

inline void Set(Fn f) { fn = f; }

inline const char* Text(const char* text) { return fn != nullptr && text != nullptr ? fn(text) : text; }

inline std::string Fmt(const char* tmpl, ...)
{
    char buffer[2048];
    va_list args;
    va_start(args, tmpl);
    vsnprintf(buffer, sizeof(buffer), Text(tmpl), args);
    va_end(args);
    return std::string(buffer);
}
} // namespace DlssNr::Tr
