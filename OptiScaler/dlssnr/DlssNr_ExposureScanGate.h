#pragma once

// When the D3D12 exposure scan runs (DlssNr_ExposureScan.cpp), kept apart so a host test can check it.
//
// Not while NR runs on a finished picture: that pass keeps its own display white point and never reads what the scan
// finds, and copying the game's buffers for nothing hung FF7 Rebirth on an 8 GB card (DRED stopped inside the scan's
// copies, first on frame generation's queue, then on the game's own list). Only the frame's own answer counts: with
// [DlssNr] FinishedPicture set, NR still runs at the upscaler under the virtual upscaler's backend, where Automatic
// exposure uses the scan. Before NR's first frame there is no answer yet, and the setting stands in.

namespace DlssNrExposureScanGate
{
// The frame's answer as stored: -1 until NR's first frame, then 0 or 1
inline constexpr int kNoFrameYet = -1;

inline constexpr bool FinishedPictureNow(int noted, bool setting) { return noted < 0 ? setting : noted != 0; }

// `asked`: ScanExposure, RecordExposureScan or white point source Scan. `autoOn`: white point source Auto.
inline constexpr bool Wanted(bool asked, bool autoOn, bool finishedPicture)
{
    return (asked || autoOn) && !finishedPicture;
}

// Would run, but stands aside for a finished picture (Auto's status line and the log say so instead of going quiet)
inline constexpr bool Paused(bool asked, bool autoOn, bool finishedPicture)
{
    return (asked || autoOn) && finishedPicture;
}
} // namespace DlssNrExposureScanGate
