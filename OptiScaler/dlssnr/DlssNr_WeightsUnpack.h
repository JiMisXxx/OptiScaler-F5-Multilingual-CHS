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

    static HMODULE cabinet = LoadLibraryExW(L"cabinet.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (cabinet == nullptr)
        return { UnpackResult::System, GetLastError() };
    const auto create = (PFN_Create) GetProcAddress(cabinet, "CreateDecompressor");
    const auto decompress = (PFN_Decompress) GetProcAddress(cabinet, "Decompress");
    const auto close = (PFN_Close) GetProcAddress(cabinet, "CloseDecompressor");
    if (!create || !decompress || !close)
        return { UnpackResult::System, GetLastError() };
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
    // Success with another size than asked for: not what a damaged file does, so not blamed on the file
    return { got == outSize ? UnpackResult::Ok : UnpackResult::System, 0 };
}
} // namespace DlssNr::WeightsDiff
