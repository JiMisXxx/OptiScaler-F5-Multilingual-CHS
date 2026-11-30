---
name: optiscaler-nr-pipeline
description: >-
  How this fork's Neural Rendering (DLSS-NR) path is put together and the rules a change to it keeps: the call points
  (game upscaler call, Finished Picture at present, native path), captures and their ages under frame generation, one
  state per game DLSS feature, colour and white point idioms, clamps at every reader, NR profile lists, shader tests
  against a named commit, and how to judge a look change. Use for changes under OptiScaler/dlssnr or
  OptiScaler/shaders/dlssnr, a new Neural Rendering option, a Finished Picture bug, or a look/colour report.
---

# Neural Rendering pipeline

"NR" in this repo means **Neural Rendering** (NVIDIA's DLSS-NR model driven by OptiScaler), never noise reduction.
OptiScaler builds a proxy of the frame for the model, runs one or more passes, and resolves the model's answer back onto
the game's picture. Where it runs decides what it sees:
- on the game's **upscaler call** (render-size inputs, before the game's post-processing);
- on the **Finished Picture** at present (after the game's post and UI work; captures from the upscaler call are matched
  to the picture by size, queue and age);
- on the **native path** for games without an upscaler (motion from Optical F5Low, see `optiscaler-native-path`).

Docs: `docs/DLSSNR-SIGNAL-PATH.html`, `docs/NR-COMPATIBILITY.md`, `docs/NR-MENU-DETAILS.md`, `docs/Finished-picture-native-FG.md`.

## Rules

1. **Ages scale with presents per game frame.** Generated frames are presents. A staleness test in presents uses
   `FinishedPresentWindow` / `FinishedHistoryGap` (`DlssNr_FinishedReady.h`); otherwise NR drops its history every few
   shown frames under frame generation (seen as blinking).
2. **Captures are matched, never guessed.** A capture is used only when size, queue and age match; when none does, the
   menu status line and one log line (not one per frame) say why. A game that upscales to another size than it presents
   never matches: report it, do not stretch.
3. **One NR state per game DLSS feature.** Games evaluate several DLSS features per frame (a character preview next to
   the world, one per screen on triple screens). `DlssNr_Contexts.h` picks the state; features on the same allocation
   are views of the main one.
4. **Clamp a config value at every reader**, not only in the menu slider. When a range changes, grep every reader.
5. **Keep the colour idioms.** Ratio edits floor numerator and denominator with `kRatioFloor` (1/512). A curve on linear
   HDR is encoded against the frame's white point. A display-referred look on Linear HDR does not go back to light
   through the proxy curve's inverse near white. Per-channel vs luminance operations are a deliberate choice; say which.
6. **New NR settings** get a default that changes nothing for existing players, an ini comment, and a place in the NR
   profile lists (`tests/nr_profiles_smoke.cpp`).
7. **Shader tests pin a reference commit.** Byte-identical output for every mode the change should not touch, plus a
   check that the edit arrives at its full size (`tests/nr_proxy_curves_shader_smoke.cpp` is the pattern). Committed
   shader binaries are rebuilt byte for byte in CI.
8. **Closeness is not preference.** Replay dB against NVIDIA's output says how close, not which looks better. A look
   change is judged in a game, in the domain the pass hands it (check the game's NR colour encoding first).
9. **Measure the frames the model runs on**, and smooth jumps on the display only: a blend fed back into the model's
   history drifts.

## Checking a change

1. Which call point does it touch (upscaler call, Finished Picture, native, Vulkan), and do the others need the same?
2. Walk rules 1-9 against the diff.
3. A new option: default, clamp at each reader, profile lists, plain menu text, ini comment, and an "APIs" note.
4. Tests: which host or WARP test covers it; for a shader, which reference commit.
5. Say what needs a game run, and on which API.
