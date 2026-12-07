#pragma once
// Unpacks a Model weights difference file's payload with the Windows Compression API (LZMS). cabinet.dll is loaded on
// first use, so nothing links against it and a system without it reports "cannot unpack" instead of failing to start.
// Shared by the forwarder and tests/nr_weights_diff_smoke.cpp.

#include "DlssNr_WeightsDiff.h"

#include <windows.h>

namespace DlssNr::WeightsDiff
{
inline Unpacked UnpackLzms(const unsigned char* packed, size_t size, unsigned char* out, size_t outSize)
{
    using PFN_Create = BOOL(WINAPI*)(DWORD, void*, void**);
    using PFN_Decompress = BOOL(WINAPI*)(void*, const void*, SIZE_T, void*, SIZE_T, SIZE_T*);
    using PFN_Close = BOOL(WINAPI*)(void*);
    const auto memoryError = [](DWORD e)
    { return e == ERROR_NOT_ENOUGH_MEMORY || e == ERROR_OUTOFMEMORY || e == ERROR_COMMITMENT_LIMIT; };

    // Loaded once; the first failure is kept, so every later call reports why it could not, not an unrelated error
    struct Api
    {
        PFN_Create create = nullptr;
        PFN_Decompress decompress = nullptr;
        PFN_Close close = nullptr;
        DWORD error = 0;
    };
    static const Api api = []
    {
        Api a;
        HMODULE cabinet = LoadLibraryExW(L"cabinet.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (cabinet == nullptr)
        {
            a.error = GetLastError();
            return a;
        }
        a.create = (PFN_Create) GetProcAddress(cabinet, "CreateDecompressor");
        a.decompress = (PFN_Decompress) GetProcAddress(cabinet, "Decompress");
        a.close = (PFN_Close) GetProcAddress(cabinet, "CloseDecompressor");
        if (!a.create || !a.decompress || !a.close)
            a.error = GetLastError();
        return a;
    }();
    if (!api.create || !api.decompress || !api.close)
        return { UnpackResult::System, api.error != 0 ? api.error : ERROR_PROC_NOT_FOUND };
    const auto create = api.create;
    const auto decompress = api.decompress;
    const auto close = api.close;
    void* handle = nullptr;
    if (!create(5 /*COMPRESS_ALGORITHM_LZMS*/, nullptr, &handle))
    {
        const DWORD e = GetLastError();
        return { memoryError(e) ? UnpackResult::OutOfMemory : UnpackResult::System, e };
    }
    SIZE_T got = 0;
    const BOOL ok = decompress(handle, packed, size, out, outSize, &got);
    const DWORD e = ok ? 0 : GetLastError();
    close(handle);
    if (!ok)
        return { memoryError(e) ? UnpackResult::OutOfMemory : UnpackResult::Damaged, e };
    // Success with fewer bytes than asked for: the file does not hold the weights it says
    return { got == outSize ? UnpackResult::Ok : UnpackResult::Damaged, 0 };
}
} // namespace DlssNr::WeightsDiff
