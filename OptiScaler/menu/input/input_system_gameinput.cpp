#include "pch.h"
#include "input_system_internal.h"

#include <hooks/Kernel_Hooks.h>

namespace OptiInput
{
namespace
{
constexpr wchar_t GameInputModuleName[] = L"GameInput.dll";
constexpr wchar_t WindowsGamingInputModuleName[] = L"Windows.Gaming.Input.dll";
constexpr char GameInputCreateExportName[] = "GameInputCreate";

HMODULE GetAlreadyLoadedModule(const wchar_t* moduleName) { return GetModuleHandleW(moduleName); }
} // namespace

void UpdateGameInputIntegration()
{
    // A module may be mapped before its DllMain has completed
    HMODULE gameInputModule = GetAlreadyLoadedModule(GameInputModuleName);
    HMODULE windowsGamingInputModule = GetAlreadyLoadedModule(WindowsGamingInputModuleName);
    FARPROC gameInputCreate = nullptr;

    if (gameInputModule != nullptr)
        gameInputCreate = KernelBaseProxy::GetProcAddress_()(gameInputModule, GameInputCreateExportName);

    {
        std::unique_lock lock(_state.Mutex);

        _state.GameInputModule = gameInputModule;
        _state.WindowsGamingInputModule = windowsGamingInputModule;
        _state.GameInputModuleLoaded = gameInputModule != nullptr;
        _state.WindowsGamingInputModuleLoaded = windowsGamingInputModule != nullptr;
        _state.GameInputCreateExportFound = gameInputCreate != nullptr;
    }

    // GameInputCreate is deliberately not patched. This runs every frame on the present thread
    // (on XeFG's presenter thread with frame generation), and GetModuleHandle sees GameInput.dll
    // while the game is still loading it on another thread. Most likely the patch then hit a
    // code page whose protection the loader or another hook was changing: access violation writing
    // GameInput.dll+0x3880 (Kingdom Come: Deliverance II, #403). The hook only fed diagnostic
    // counters and did not block anything.
}

bool RemoveGameInputHooksLocked() { return true; }

} // namespace OptiInput
