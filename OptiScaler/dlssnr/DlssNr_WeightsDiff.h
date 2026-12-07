#pragma once
// Model weights as a difference file: <RESOURCE>.<CRC32 of the DLL's own resource>.diff holds only what a weight set
// changed compared with the weights inside the player's own model DLL. The forwarder adds the two in memory, so the
// download does not carry the DLL's weights. Plain rules, no Windows calls, so tests/nr_weights_diff_smoke.cpp runs
// them; the unpacker (the Windows Compression API in the forwarder) is passed in.
//
// File layout, little endian:
//   0   u32  magic 'NRWD'
//   4   u32  version (1)
//   8   u64  full size: the size of the weights the file rebuilds (must equal the DLL's resource)
//   16  u32  CRC32 of the DLL's own resource the difference was made against
//   20  u32  CRC32 of the rebuilt weights
//   24  u64  size of the packed payload (must be exactly the rest of the file)
//   32       payload: (set byte - DLL byte) mod 256 for every byte, packed with LZMS (Windows Compression API)
// The file is untrusted: every size is checked against the real resource before anything is allocated.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <new>
#include <vector>

#include "DlssNr_WeightsOutcome.h"

namespace DlssNr::WeightsDiff
{
inline constexpr uint32_t kMagic = 0x4457524Eu; // 'N' 'R' 'W' 'D'
inline constexpr uint32_t kVersion = 1;
inline constexpr size_t kHeaderSize = 32;
inline constexpr uint64_t kMaxFullSize = 1ull << 30; // no weights resource is near this

enum class Status
{
    Ok,
    TooSmall,
    BadMagic,
    BadVersion,
    WrongFullSize,  // not the size of the DLL's own resource
    WrongStockCrc,  // made against another DLL
    BadPayloadSize, // not the rest of the file
    UnpackFailed,   // the packed data is damaged
    CannotUnpack,   // this system cannot unpack (no decompressor, or it refused): not the file's fault
    WrongResultCrc, // the rebuilt weights are not what the file was made for
    OutOfMemory
};

inline const char* Reason(Status s)
{
    switch (s)
    {
    case Status::Ok:
        return "ok";
    case Status::TooSmall:
        return "the file is too small to be a difference file";
    case Status::BadMagic:
        return "not a difference file";
    case Status::BadVersion:
        return "a difference file version this forwarder does not know";
    case Status::WrongFullSize:
        return "made for weights of another size than the model's";
    case Status::WrongStockCrc:
        return "made against another model DLL";
    case Status::BadPayloadSize:
        return "the file is cut short or has extra data";
    case Status::UnpackFailed:
        return "the packed data is damaged";
    case Status::CannotUnpack:
        return "this system cannot unpack the file";
    case Status::WrongResultCrc:
        return "the rebuilt weights do not match the file's check value";
    case Status::OutOfMemory:
        return "not enough memory to rebuild the weights";
    }
    return "unknown";
}

// Slicing-by-8: the weights are over 100 MB and the check runs on the model's own resource and on the rebuilt result
inline uint32_t Crc32(const unsigned char* data, size_t size)
{
    struct Tables
    {
        uint32_t v[8][256];
    };
    static const Tables t = []
    {
        Tables x {};
        for (uint32_t i = 0; i < 256; i++)
        {
            uint32_t c = i;
            for (int k = 0; k < 8; k++)
                c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            x.v[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; i++)
            for (int s = 1; s < 8; s++)
                x.v[s][i] = (x.v[s - 1][i] >> 8) ^ x.v[0][x.v[s - 1][i] & 0xFF];
        return x;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (; size >= 8; size -= 8, data += 8)
    {
        const uint32_t lo =
            c ^ ((uint32_t) data[0] | (uint32_t) data[1] << 8 | (uint32_t) data[2] << 16 | (uint32_t) data[3] << 24);
        c = t.v[7][lo & 0xFF] ^ t.v[6][(lo >> 8) & 0xFF] ^ t.v[5][(lo >> 16) & 0xFF] ^ t.v[4][lo >> 24] ^
            t.v[3][data[4]] ^ t.v[2][data[5]] ^ t.v[1][data[6]] ^ t.v[0][data[7]];
    }
    for (; size > 0; size--, data++)
        c = t.v[0][(c ^ *data) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

namespace detail
{
inline uint32_t Rd32(const unsigned char* p)
{
    return (uint32_t) p[0] | (uint32_t) p[1] << 8 | (uint32_t) p[2] << 16 | (uint32_t) p[3] << 24;
}
inline uint64_t Rd64(const unsigned char* p) { return (uint64_t) Rd32(p) | (uint64_t) Rd32(p + 4) << 32; }
inline void Wr32(std::vector<unsigned char>& v, uint32_t x)
{
    for (int i = 0; i < 4; i++)
        v.push_back((unsigned char) (x >> (8 * i)));
}
inline void Wr64(std::vector<unsigned char>& v, uint64_t x)
{
    Wr32(v, (uint32_t) x);
    Wr32(v, (uint32_t) (x >> 32));
}
} // namespace detail

// What an unpacker says: Damaged is the file's fault (including a short result without an error), System is not (no
// decompressor, or it refused), OutOfMemory is neither. osError = the Windows error, 0 when there is none.
enum class UnpackResult
{
    Ok,
    Damaged,
    System,
    OutOfMemory
};
struct Unpacked
{
    UnpackResult result = UnpackResult::Damaged;
    unsigned long osError = 0;
};

// Unpacks `size` packed bytes into exactly `outSize` bytes at `out`.
using Unpack = std::function<Unpacked(const unsigned char* packed, size_t size, unsigned char* out, size_t outSize)>;

// The menu's word for a failed rebuild (the forwarder keeps it for the menu and the Status page)
inline WeightsOutcome::Kind OutcomeOf(Status s)
{
    using K = WeightsOutcome::Kind;
    switch (s)
    {
    case Status::Ok:
        return K::Served;
    case Status::BadVersion:
        return K::NewerFormat;
    case Status::WrongFullSize:
    case Status::WrongStockCrc:
        return K::OtherDll;
    case Status::CannotUnpack:
        return K::CannotUnpack;
    case Status::OutOfMemory:
        return K::OutOfMemory;
    default:
        return K::Damaged;
    }
}

// The header checks alone (also what the forwarder can run before reading the payload). `fileSize` is the size on disk.
inline Status CheckHeader(const unsigned char* file, uint64_t fileSize, uint64_t stockSize, uint32_t stockCrc)
{
    if (file == nullptr || fileSize < kHeaderSize)
        return Status::TooSmall;
    if (detail::Rd32(file) != kMagic)
        return Status::BadMagic;
    if (detail::Rd32(file + 4) != kVersion)
        return Status::BadVersion;
    if (detail::Rd64(file + 8) != stockSize || stockSize == 0 || stockSize > kMaxFullSize)
        return Status::WrongFullSize;
    if (detail::Rd32(file + 16) != stockCrc)
        return Status::WrongStockCrc;
    if (detail::Rd64(file + 24) != fileSize - kHeaderSize)
        return Status::BadPayloadSize;
    return Status::Ok;
}

// The most a difference file for weights of this size can take on disk (packing may grow incompressible data a little)
inline uint64_t MaxFileSize(uint64_t stockSize) { return kHeaderSize + stockSize + stockSize / 8 + 4096; }

// Rebuilds the full weights into `out`. `stock` is the model DLL's own resource. Never throws; on failure `out` is
// empty. osError gets the unpacker's Windows error, when it gave one.
inline Status Rebuild(const unsigned char* file, uint64_t fileSize, const unsigned char* stock, uint64_t stockSize,
                      uint32_t stockCrc, const Unpack& unpack, std::vector<unsigned char>& out,
                      unsigned long* osError = nullptr)
{
    out.clear();
    Status s = CheckHeader(file, fileSize, stockSize, stockCrc);
    if (s != Status::Ok)
        return s;
    if (stock == nullptr || fileSize > MaxFileSize(stockSize))
        return Status::BadPayloadSize;
    try
    {
        out.resize((size_t) stockSize);
    }
    catch (...)
    {
        out = {};
        return Status::OutOfMemory;
    }
    Unpacked done;
    try
    {
        if (unpack)
            done = unpack(file + kHeaderSize, (size_t) (fileSize - kHeaderSize), out.data(), out.size());
        else
            done.result = UnpackResult::System;
    }
    catch (const std::bad_alloc&)
    {
        done.result = UnpackResult::OutOfMemory;
    }
    catch (...)
    {
        done.result = UnpackResult::Damaged;
    }
    if (osError != nullptr)
        *osError = done.osError;
    if (done.result != UnpackResult::Ok)
    {
        out = {};
        return done.result == UnpackResult::System        ? Status::CannotUnpack
               : done.result == UnpackResult::OutOfMemory ? Status::OutOfMemory
                                                          : Status::UnpackFailed;
    }
    for (size_t i = 0; i < out.size(); i++)
        out[i] = (unsigned char) (out[i] + stock[i]);
    if (Crc32(out.data(), out.size()) != detail::Rd32(file + 20))
    {
        out = {};
        return Status::WrongResultCrc;
    }
    return Status::Ok;
}

// Header for a payload of `packedSize` bytes (used by the tests; a packer writes the same layout)
inline std::vector<unsigned char> MakeHeader(uint64_t fullSize, uint32_t stockCrc, uint32_t resultCrc,
                                             uint64_t packedSize)
{
    std::vector<unsigned char> h;
    detail::Wr32(h, kMagic);
    detail::Wr32(h, kVersion);
    detail::Wr64(h, fullSize);
    detail::Wr32(h, stockCrc);
    detail::Wr32(h, resultCrc);
    detail::Wr64(h, packedSize);
    return h;
}
} // namespace DlssNr::WeightsDiff
