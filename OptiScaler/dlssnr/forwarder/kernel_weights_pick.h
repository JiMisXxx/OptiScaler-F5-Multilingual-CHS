#pragma once
// Which weights file a chosen Model weights set gives while a kernel set is applied (the forwarder includes this, and
// tests/nr_kernel_weights_pick_smoke.cpp runs it). A set's files are <resource>.<CRC32>.bin, one per layout. Under a
// kernel set the CRC is that of the kernel set's own weights resource and the size is that resource's size; the
// base DLL's CRC does not come into it.

#include <cstdio>
#include <string>

namespace ksetpick
{
inline std::string FileName(const char* resource, unsigned crc)
{
    char name[96];
    snprintf(name, sizeof(name), "%s.%08X.bin", resource, crc);
    return name;
}

enum class Outcome
{
    Chosen, // the set's file is there and has the right size: it is served
    NoFile, // the set has no file for this kernel set: its own weights run
    WrongSize,
    Unreadable
};

// exists: the file is there; readFailed: it is there but could not be read; onDisk: its size (the expected size when it
// was read before)
inline Outcome Decide(bool exists, bool readFailed, long long onDisk, unsigned long long expected)
{
    if (!exists)
        return Outcome::NoFile;
    if (readFailed)
        return Outcome::Unreadable;
    return onDisk == (long long) expected ? Outcome::Chosen : Outcome::WrongSize;
}

// May a copy of weights that was served to the model be freed? `testedDll`: the one model DLL that was seen never to
// read its weights again once the create returned (D3D12); `otherApi`: a D3D11 or Vulkan model was built in this
// process, which was not tested; `current`: the last one served for its model, the next build wants it again;
// `secondsSinceRead`: since the model last asked for it. A game may be building its own model from the same DLL on
// another thread right now, so a copy stays a good while longer than any build takes.
inline bool MayFree(bool testedDll, bool otherApi, bool current, double secondsSinceRead)
{
    return testedDll && !otherApi && !current && secondsSinceRead > 10.0;
}
} // namespace ksetpick
