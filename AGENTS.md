# Working on OptiScaler-F5 (for contributors and their AI agents)

This file is for anyone changing this repository, and for the coding agent working with them (Claude Code, Codex,
Copilot, Cursor and others read `AGENTS.md`). It says how the fork is built, tested and merged, and the rules that came
out of the bugs this fork has already shipped and fixed. Read it before your first change; it is short on purpose.
Deeper rules per area are in `.claude/skills/` (plain Markdown, readable without Claude).

## What this fork is

A fork of [OptiScaler](https://github.com/optiscaler/OptiScaler) that adds:
- **Neural Rendering**: NVIDIA's DLSS-NR model driven by OptiScaler (`OptiScaler/dlssnr`, `OptiScaler/shaders/dlssnr`),
  on the game's upscaler call, on the finished picture at present ("Finished Picture"), or on the native path.
- **Optical F5Low**: motion estimated from the picture for games that give none (`OptiScaler/native`,
  `OptiScaler/motion`).
- **F5Low frame generation output**: the `f5low.dll` plugin (separate repo, janblade/f5low-fg) plus XeFG, DLSS-G and
  FSR frame generation routes (`OptiScaler/framegen`).
- Its own menu pages, low latency routing, HDR output and more (`OptiScaler/menu`, `low_latency`, `output`).

It runs **inside someone else's game**, on D3D12, D3D11 and Vulkan. The game owns the device, the queues and the frame
loop. Most serious bugs here were GPU hangs or deadlocks, not wrong pictures.

## Branches and pull requests

- **Target the current `release/X.Y.Z` branch**, not `main` (check `git branch -r` for the highest one). `main` gets a
  release after it is published. Exception: CI and repository-setup files go to `main` and are synced into the release
  branch.
- One feature or fix per PR. A PR of thousands of lines across unrelated features cannot be reviewed; split it.
- Fill in the PR template honestly: what was tested, on which API and GPU, and **say "not game-run"** when it was not.
  An unticked box is fine, a wrong tick is not.
- Every PR runs: the format check, a full Release x64 build (the DLLs are kept as an artifact for 14 days, so a tester
  can try your PR), and the host tests. Keep them green.
- Credit: work ported from upstream OptiScaler or another fork names its authors in the PR and in `docs/CREDITS.md`.

## Build

- Windows, Visual Studio 2022 with the C++ x64 tools.
- `git submodule update --init --recursive` once (the `external/` folders).
- `msbuild OptiScaler.sln /p:Configuration=Release /p:Platform=x64 /m` (from Git Bash set `MSYS_NO_PATHCONV=1` first).
- Output: `x64/Release/OptiScaler.dll`, the DLSS-NR forwarder in `x64/Release/a/`.
- A new source file must be listed in BOTH `OptiScaler/OptiScaler.vcxproj` and `OptiScaler.vcxproj.filters`. Every
  `.cpp` includes `"pch.h"` first; never include `pch.h` from a header (see `CONTRIBUTING.md`).

## Tests

- Host tests are one self-contained `tests/<name>.cpp` each. `tools/run_host_tests.ps1` builds and runs every test in
  `tests/host_tests.txt` (what CI runs); `-Only name1,name2` runs a few; `-All` shows which other tests pass and could be
  added. A new host test goes into `tests/host_tests.txt`.
- GPU tests that need no real GPU use WARP (`D3D_DRIVER_TYPE_WARP`, `EnumWarpAdapter`). A lifetime or barrier fix gets a
  test with the D3D12 debug layer on and zero errors (example: `tests/nr_native_producer_gpu.cpp debug`).
- Shader tests compare with the shader from a **named commit**: byte-identical output for every mode the change should
  not touch, and the intended change arriving at full size.
- Nothing here proves a change works in a game. Say which game, API and GPU you ran, or that you did not.

## Formatting

`python tools/format_check.py --base origin/<target branch>` (and `--fix`). Only changed lines are checked, with
clang-format 20.1.8, not Visual Studio's bundled one. Details in `CONTRIBUTING.md`.

## Rules that came from real bugs

Each of these cost a GPU hang, a crash or a wrong release. The skills in `.claude/skills/` have the detail and the PRs.

**GPU lifetime, queues and locks** (`.claude/skills/optiscaler-gpu-lifetime`)
1. Never free a GPU object a command list in flight may still use: park it and free it after its fence passes
   (`inputs/RetiredFeatures.h`, `ParkNrShader`). Wait on your own fence value, not the whole queue.
2. Do not make one queue wait on another's fence on the GPU when the order can be decided on the CPU; an unavoidable GPU
   wait is watched and bounded (`DlssNr_CrossQueueGate.h`). No unbounded waits on game, present or generation threads.
3. The game's present queue can be a compute queue (DOOM Eternal on Vulkan): only copy/compute work on a queue you did
   not create.
4. No swap-chain calls (`GetBuffer`, `QueryInterface`, `Present`) while holding one of our mutexes.
5. A depth-stencil format cannot be a shader resource view: copy into a typeless resource and view the plane format.
6. Generated frames are presents too: work meant "once per game frame" must not run once per present.

**Config and menu**
7. A config value with a range is clamped at every place it is read, not only by the menu slider (old or hand-edited
   ini values ignore the slider).
8. A new ini key gets a default that changes nothing for existing players, an ini comment, and (for Neural Rendering
   settings) a place in the NR profile lists (`tests/nr_profiles_smoke.cpp` checks this).
9. If an option does not work on an API, the menu says so ("D3D12 only") instead of doing nothing.

**APIs** (`.claude/skills/optiscaler-api-parity`)
10. Decide every change for D3D12, D3D11 (plain and through the D3D11-on-D3D12 frame generation bridge), Vulkan native,
    the Vulkan bridge, and dxvk. Write the answer in the PR ("APIs this touches").

**Neural Rendering and Optical F5Low** (`.claude/skills/optiscaler-nr-pipeline`, `optiscaler-native-path`)
11. Capture ages under frame generation scale with presents per game frame; a capture is used only when its size, queue
    and age match, and the menu says why when none does.
12. One frame id per frame for everything it carries (Reflex markers, XeFG present ids); one owner of the frame cap and
    of the low latency mode.
13. Closeness to a reference (dB) is not image preference; a look change is judged in a game.

**Public text**
14. Never commit NVIDIA, Intel or AMD binaries, or anything derived from their non-public files. Do not reverse-engineer
    vendor binaries for code that goes in here.
15. Comments, commit messages, menu text and release notes are plain English, for players where players read them.

## Using an agent here

- Claude Code users get this file through `CLAUDE.md`, the skills in `.claude/skills/` and a reviewer agent in
  `.claude/agents/optiscaler-reviewer.md`. Before opening a PR, ask it to review your branch against its target, e.g.
  "use the optiscaler-reviewer agent on my branch against origin/release/0.1.41".
- Other agents: point them at this file and the skill folders.
- An agent must not push, force-push or open PRs without you, and must never touch an installed game folder.
