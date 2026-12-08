#pragma once
// The copy that hands the engine (NVFP4, INT8 or FP8) a motion texture of the motion's own size when the game's motion
// is a rectangle of a bigger texture (DlssNr_Dx12.cpp CropEngineMotion). Kept apart so the engine's GPU test can run
// the very same commands: both textures are at rest in NON_PIXEL_SHADER_RESOURCE before and after.

#include <d3d12.h>

namespace DlssNr
{
inline void CopyMotionRegion(ID3D12GraphicsCommandList* cmd, ID3D12Resource* motion, ID3D12Resource* cropped,
                             unsigned baseX, unsigned baseY, unsigned width, unsigned height)
{
    auto barrier = [&](ID3D12Resource* res, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
    {
        D3D12_RESOURCE_BARRIER b {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = res;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = from;
        b.Transition.StateAfter = to;
        cmd->ResourceBarrier(1, &b);
    };
    D3D12_TEXTURE_COPY_LOCATION dst {};
    dst.pResource = cropped;
    dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_TEXTURE_COPY_LOCATION src {};
    src.pResource = motion;
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    const D3D12_BOX box { baseX, baseY, 0, baseX + width, baseY + height, 1 };
    barrier(motion, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
    barrier(cropped, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
    barrier(cropped, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier(motion, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
}
} // namespace DlssNr
