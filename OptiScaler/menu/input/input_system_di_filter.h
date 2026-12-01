#pragma once

#include <bitset>
#include <cstdint>
#include <cstring>
#include <optional>

namespace OptiInput
{

// The first fields of DIDEVICEOBJECTDATA, which every object size the game can ask for starts with.
struct DirectInputEventHead
{
    uint32_t Offset;
    uint32_t Data;
    uint32_t TimeStamp;
};

// One pass of the DirectInput buffer filter for a read the game made while the menu had input (or just after
// it). Events from menu time are dropped, except the release of a key or button the game saw pressed: that one
// is kept so nothing stays held after the menu closes. Packs the kept events to the front and returns how many
// there are. downSeenByGame follows what the game is told, unless the read is a PEEK.
// blockedUntil is the tick the menu closed at: events stamped up to and including it are menu time.
template <class IsButton>
uint32_t FilterDirectInputEvents(uint8_t* data, uint32_t objectDataSize, uint32_t count, bool blockAll,
                                 std::optional<uint32_t> blockedUntil, bool peek, std::bitset<256>& downSeenByGame,
                                 IsButton isButton)
{
    uint32_t kept = 0;

    for (uint32_t i = 0; i < count; ++i)
    {
        auto* event = reinterpret_cast<DirectInputEventHead*>(data + static_cast<size_t>(i) * objectDataSize);
        const bool button = isButton(event->Offset);
        const bool isDown = (event->Data & 0x80) != 0;

        // The menu's own tick counts as menu time, it has the key that closed it
        const bool blocked =
            blockAll || (blockedUntil.has_value() && static_cast<int32_t>(event->TimeStamp - *blockedUntil) <= 0);

        if (blocked && !(button && !isDown && downSeenByGame[event->Offset]))
            continue;

        if (button && !peek)
            downSeenByGame[event->Offset] = isDown;

        if (kept != i)
            std::memmove(data + static_cast<size_t>(kept) * objectDataSize, event, objectDataSize);

        kept++;
    }

    return kept;
}

} // namespace OptiInput
