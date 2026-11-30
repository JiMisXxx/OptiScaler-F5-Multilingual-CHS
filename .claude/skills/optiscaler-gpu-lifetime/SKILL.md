---
name: optiscaler-gpu-lifetime
description: >-
  Rules for GPU object lifetime, queues, fences and locks in this fork, which runs inside someone else's game: park
  instead of free, no cross-queue GPU waits that can deadlock, no graphics-only work on the game's present queue, no
  swap-chain calls under our mutexes, bounded waits, typeless depth views, once per game frame. Use when a change
  creates, frees, resizes or parks GPU resources, submits on a queue it did not create, adds a fence wait or takes a lock
  on a present/submit path, and to triage a GPU hang (DEVICE_HUNG, TDR, device removed).
---

# GPU lifetime, queues and locks

OptiScaler does not own the device, the queues or the frame loop: the game does. The fork's worst bugs were GPU hangs
and device losses, and nearly all came from four mistakes: freeing too early, waiting across queues, doing work on a
queue that cannot take it, or calling the swap chain under a lock. A hang leaves almost nothing in the log, so prevent
them in review.

## Rules

1. **Free only what the GPU is done with.** A resource, shader, feature or descriptor a list in flight may still use is
   parked and freed after its fence passes. In the tree: `OptiScaler/inputs/RetiredFeatures.h` (a released upscaler
   feature is kept for at least 3 presents and 500 ms, #361), `ParkNrShader` (resize shaders, #361), parked Neural
   Rendering items waiting on GPU lifetime (#277: a freed DLSS-NR resource under the motion list hung RE4), the menu
   overlay's own fence. Wait on **your own** fence value: frame generation presents on the same queue and can hold GPU
   waits that a whole-queue wait would deadlock on.
2. **Decide cross-queue order on the CPU.** A GPU wait on another queue's fence deadlocks when that queue waits on you
   (#317: Finished Picture on the frame generation library's present queue during its activate pause, 6 of 7 launches
   hung). Submit in order on the CPU where possible (#315). An unavoidable GPU wait is watched before it is queued and
   bounded (`OptiScaler/shaders/dlssnr/DlssNr_CrossQueueGate.h`, #362/#365).
3. **The present queue can be compute.** DOOM Eternal (Vulkan) presents from an async-compute queue: one graphics-only
   command there (`vkCmdBlitImage`) is an Xid 13 and a lost device. Only copy/compute work on a queue you did not create.
4. **No swap-chain calls under our mutexes.** `GetBuffer`, `QueryInterface` or `Present` while holding a Neural
   Rendering or frame generation mutex deadlocks against a present thread that holds the swap-chain lock and wants ours.
   Check "feature enabled" first, take the lock last, call the swap chain outside it.
5. **Every wait is bounded and has a defined result.** No INFINITE waits on game, present or generation threads. On
   timeout drop the frame or stop the feature and log once.
6. **Views need the right format.** D32, D32S8, D24S8 and D16 cannot be shader resource views: copy into a typeless
   resource and view the plane format (R32_FLOAT, R32_FLOAT_X8X24_TYPELESS, R24_UNORM_X8_TYPELESS, R16_UNORM). A wrong
   view is an invalid SRV and a removed device (#383). Transition only the depth plane (subresource 0) of a game's depth.
7. **Restore states you change.** A game resource found in another state (COPY_DEST, read-only depth) gets its barrier to
   your state and back in the same list.
8. **Once per game frame.** Generated frames are presents too. Close/present work meant once per game frame must not run
   once per present; ages counted in presents scale by presents per game frame (`DlssNr_FinishedReady.h`).

## Reviewing a change

1. List every Create/Release/Reset/Resize of a GPU object, every queue it is submitted on, every fence wait, and every
   lock taken on a present, submit or ExecuteCommandLists path.
2. Check each against the rules. A free on a path a list may still use, an unwatched cross-queue GPU wait, or a lock held
   over a swap-chain call is a blocker.
3. Ask for proof that fits: a WARP or real-GPU test with the D3D12 debug layer on and zero errors, or a game run with
   `[Log] D3D12Dred=true`.

## Triage of a GPU hang

1. Get a run with `[Log] D3D12Dred=true` and `LogToFile = true`; without DRED a hang leaves nothing useful.
2. DRED page fault on a named resource: freed too early (rule 1). Unfinished lists stuck at 0 operations on two queues and
   no page fault: cross-queue fence deadlock (rule 2). Xid 13: an illegal command for that queue (rule 3).
3. A frozen game with an FG present that starts and never finishes in the log: a deadlock; read the thread stacks.
4. One GPU timeout on an overclocked GPU can be the overclock. Reproduce before blaming code.
