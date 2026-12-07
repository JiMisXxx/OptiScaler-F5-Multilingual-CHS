---
name: optiscaler-native-path
description: >-
  This fork's native path and Optical F5Low: motion estimated from the picture (and the game's depth when there is one),
  the depth finder, the producer that feeds Neural Rendering and frame generation, the motion sources, and the frame
  generation hand-offs around it (FG input/output routes, the f5low.dll plugin, XeFG frame ids, Streamline proxies).
  Use for changes under OptiScaler/native, OptiScaler/motion, the F5Low output or plugin loading, and for edge, ghosting
  or motion reports on Optical F5Low.
---

# Native path and Optical F5Low

"Optical F5Low" is the public name of the fork's motion estimation (code names stay `native`, `F5Low`, `OpticalFlow`).
It lets Neural Rendering and frame generation run where the game gives no motion vectors: no upscaler, the game's
upscaler off, or beside the game's upscaler when the player picks Optical F5Low as the motion source.

- `OptiScaler/native/`: `NativeDriver` (per frame: inputs, depth, hand-over), `NativeProducer` (flow, trust mask and
  guides on its own command list), `FrameContract.h` (what a frame carries).
- `OptiScaler/motion/`: `OpticalFlow_Dx12` (half resolution), `TrustMask_Dx12`, `SceneCut_Dx12`.
- Depth: the depth finder (watches the game's binds on D3D12, D3D11 and Vulkan), or the game's own depth from its
  upscaler call (#383).
- Frame generation output **F5Low** = `OptiScaler\plugins\f5low.dll` (repo janblade/f5low-fg) with its own pacer and
  present sink; other outputs are XeFG, DLSS-G and FSR frame generation (`OptiScaler/framegen`).

Docs: `docs/F5LOW-FRAME-GENERATION.md`, `docs/NATIVE-INPUT-ADAPTERS.md`, `docs/NR-MOTION-METADATA.md`.

## Rules

1. **Picture-only flow has a floor.** At a character's outline the flow cannot know which side moves, and uncovered
   background is inherent. A game's own motion vectors, where good, beat it. Do not promise the flow matches them; the
   advice for games with good vectors stays "Motion for frame generation = Game".
2. **Feed depth, aligned.** The flow with the game's depth (render subrect placed on the picture by
   `OpticalMotion::DepthTransformForRect`) roughly halved character-edge error offline. A depth from another queue,
   another size or too old is refused with a reason in the log (every N misses), never used.
3. **Under frame generation the Finished Picture pass takes the capture first**: a lookup for the producer must not
   require the capture to be still pending, and its age window scales with presents per game frame.
4. **One frame id for everything a frame carries.** XeFG present ids equal the game's Reflex marker frame id, are
   unique, and survive out-of-order frames and a game restarting its Reflex ids. Do not tag markers with a private
   counter.
5. **One owner of the frame cap and of the low latency mode** (the game's Reflex, XeLL, or OptiScaler's limiter). A
   second component setting sleep mode on the same device is a second owner.
6. **Library swap chains are wrapped and may be Streamline's proxy.** OptiScaler wraps the frame generation library's
   own chain (`FGHooks::NoteLibraryChain`); its QueryInterface answers only the DXGI swap-chain interfaces. In a game that
   ships Streamline that chain is Streamline's proxy and is not thread-safe: presenting on it from another thread while
   the game presents double-frees.
7. **Skip what is not used.** Motion is not computed when nothing consumes it (`IFrameSource::Skip`, #294); a new
   consumer says so.
8. **A hand-over between native and game paths resets history once**, not per frame, and settings profiles never change
   the player's Optical F5Low mode (#291).

## Measured and dropped

Knob sweeps of the motion profile for low-fps edges; point-sampled un-jitter of the game's depth (it re-centres but
cannot remove the per-frame wobble; that needs temporal accumulation); a lock-free per-context D3D11 depth finder core.

## Checking a change

1. Which consumer changes (Neural Rendering, frame generation, both), which motion source, which API.
2. Walk rules 1-8.
3. Offline evidence first: `tests/nr_flow_genres_gpu.cpp` (options speed=, split=, depthscale=, jitter=) and
   `tests/nr_native_producer_gpu.cpp debug` (D3D12 debug layer, zero errors); then a game run.
4. In a game log: `F5Low::ApplyGenerator` (which generator really ran), the native driver's depth line ("now uses the
   game's depth" / "runs without depth" and why), the producer's GPU ms, base and shown fps.
