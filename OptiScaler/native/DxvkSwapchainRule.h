#pragma once

// Which swap chains the dxvk branch of a wrapped swap chain's Present is for (wrapped/wrapped_swapchain.cpp): a game's
// D3D11 swap chain that dxvk turns into Vulkan, and the D3D12 chain of the D3D11-on-D3D12 frame generation bridge. That
// branch presents and returns before the native path (Optical F5Low's motion, Finished Picture), because those frames
// belong to the D3D11 drivers.
// IdentifyGpu's usesDxvk only says that the DXGI the process runs on is dxvk's. Under Proton that is every game, a
// D3D12 game (VKD3D-Proton, which sits on dxvk's DXGI) as well: its swap chain is a plain D3D12 one, made by the game
// and not by the bridge, and takes the native path. Header-only and free of D3D: a host test includes it.

namespace native
{
// `usesDxvk`: the GPU's DXGI is dxvk's. `d3d12Queue`: this swap chain's device is a D3D12 command queue.
// `plainInterop`: no interop swap chain is up (State::swapchainInteropApi is None): the D3D11 bridge's own D3D12 chain
// has it set.
inline constexpr bool DxvkSwapchainStandsAside(bool usesDxvk, bool d3d12Queue, bool plainInterop)
{
    return usesDxvk && !(d3d12Queue && plainInterop);
}
} // namespace native
