---
name: optiscaler-api-parity
description: >-
  Checklist that every change in this fork is decided for each graphics path a game can reach it on: D3D12, D3D11 (plain
  and through the D3D11-on-D3D12 frame generation bridge), Vulkan native, the Vulkan bridge and dxvk; what each path does
  differently and the build/test wiring a new file needs. Use when a change touches one API's code, adds an option that
  works only on some APIs, or when a bug report comes from a path the change was never run on.
---

# API parity

The fork grew D3D12-first, and features that shipped D3D12-only without saying so were found by Vulkan or D3D11
players first. The rule is not "everything on every API", it is **every change is decided per path, in writing**: done,
unchanged, not applicable, or a follow-up.

Paths:
- **D3D12**: the main path.
- **D3D11 plain**. Frame generation on D3D11 runs through the **D3D11-on-D3D12 bridge** (`Dx11wDx12SC`): the game's real
  D3D11 swap chain stays windowed on a hidden window and frames are presented on a D3D12 chain.
- **Vulkan native**: Neural Rendering, Finished Picture and F5Low on the driver's swap chain.
- **Vulkan bridge**: a Vulkan game presenting through a D3D12 chain for frame generation.
- **dxvk**: a D3D11 game whose D3D11 is dxvk on Vulkan (64-bit only).

## Rules

1. **Decide every path in the PR** ("APIs this touches" in the template): done / unchanged / not applicable /
   follow-up. Say which paths were run and which were only built.
2. **The menu says when an option does not apply** ("D3D12 only", "no Vulkan yet"); never a silent no-op.
3. **Vulkan:** the present queue can be compute (no graphics-only commands); swap-chain image usage is fixed at
   `vkCreateSwapchainKHR`; games create the swap chain on a new window after start and chain device-group submit
   structures; to start the bridge mid-game return `VK_ERROR_OUT_OF_DATE_KHR` once; fence-only submits are legal; a
   Vulkan game waits on its Reflex sleep semaphore.
4. **D3D11:** nothing can be read from a depth buffer still bound for depth writes; Detours on context functions catch
   every context of that kind; never restyle or resize the game's window inside its own DXGI call (SetFullscreenState,
   ResizeBuffers); the bridge's frame generation chain is flip-model, so resize it as it was created.
5. **dxvk:** OptiScaler must not be `dxgi.dll` beside dxvk; calling CreateDXGIFactory inside dxvk's own self-deadlocks;
   dxvk's DXGI cannot make a swap chain for a D3D12 queue; it lists outputs in monitor order, not primary first; the
   D3D11 frame generation bridge cannot work on it.
6. **Build wiring:** a new source file goes into BOTH `OptiScaler/OptiScaler.vcxproj` and `.vcxproj.filters`; a new file
   under `Licenses/` goes into the Release copy list in `OptiScaler.vcxproj`; a new host test goes into
   `tests/host_tests.txt`.
7. **Say what was not run.** "Built, host tests pass, not run on Vulkan" is a good PR line; claiming parity without a run
   on that path is not.

## Checking a change

1. List the paths the diff touches, and the ones it can affect through shared headers, config keys or the menu.
2. Per path: done / unchanged / not applicable / follow-up, with the file, test or run as evidence.
3. Check rules 3-6 for the touched paths.
4. Write the "APIs this touches" line for the PR.
