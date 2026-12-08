#pragma once
// What the last read of a Model weights set got, per model: the forwarder keeps it (dlssnr_weights_outcome), the menu
// and the Status page say it in plain words. Plain rules, no Windows calls, so tests/nr_weights_diff_smoke.cpp runs
// them.

#include "DlssNr_Tr.h"

namespace DlssNr::WeightsOutcome
{
enum class Kind : int
{
    None = 0, // nothing read yet with this set (the model has not been created since it was chosen)
    Served,   // the set's weights run
    NoFile,   // the set has no file for this model DLL
    OtherDll, // a file for other weights than this DLL's
    Damaged,
    NewerFormat,  // a difference file from a newer OptiScaler
    CannotUnpack, // this system cannot unpack the file
    OutOfMemory,
    Unreadable,
    NoModel // the DLL has no Preset B model at all (an older version): it never reads that set
};

inline bool NotInUse(Kind k) { return k >= Kind::NoFile; }

// The amber line under the weights list; empty while the set is in use or not read yet
inline const char* MenuLine(Kind k)
{
    switch (k)
    {
    case Kind::NoFile:
        return Tr::Text(
            "Not in use: the set has no file made for this nvngx_dlssnr.dll. The DLL's own weights run.");
    case Kind::OtherDll:
        return Tr::Text("Not in use: this nvngx_dlssnr.dll has other weights than the set was made for. The DLL's own "
                        "weights run.");
    case Kind::Damaged:
        return Tr::Text("Not in use: the file is damaged. The DLL's own weights run.");
    case Kind::NewerFormat:
        return Tr::Text("Not in use: the file was made for a newer OptiScaler. The DLL's own weights run.");
    case Kind::CannotUnpack:
        return Tr::Text("Not in use: this system cannot unpack the file (Windows 8 or newer is needed). The DLL's own "
                        "weights run.");
    case Kind::OutOfMemory:
        return Tr::Text("Not in use: not enough memory to load the set. The DLL's own weights run.");
    case Kind::Unreadable:
        return Tr::Text("Not in use: the file could not be read. The DLL's own weights run.");
    case Kind::NoModel:
        return Tr::Text("Not in use: this nvngx_dlssnr.dll has no Preset B model (version 310.9.16 is needed). The "
                        "DLL's own weights run.");
    default:
        return "";
    }
}

// The same in a few words, for the Status page
inline const char* ShortText(Kind k)
{
    switch (k)
    {
    case Kind::NoFile:
        return Tr::Text("no file for this DLL");
    case Kind::OtherDll:
        return Tr::Text("made for another DLL");
    case Kind::Damaged:
        return Tr::Text("file damaged");
    case Kind::NewerFormat:
        return Tr::Text("file from a newer OptiScaler");
    case Kind::CannotUnpack:
        return Tr::Text("cannot unpack");
    case Kind::OutOfMemory:
        return Tr::Text("not enough memory");
    case Kind::Unreadable:
        return Tr::Text("file unreadable");
    case Kind::NoModel:
        return Tr::Text("this DLL has no Preset B model");
    default:
        return "";
    }
}
} // namespace DlssNr::WeightsOutcome
