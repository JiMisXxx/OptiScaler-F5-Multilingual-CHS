# nvngx.dll_dlssnr.dll

Neural Rendering's snippet resolves the module that owns its caller's return address and refuses
anything whose path does not contain `nvngx.dll` -- the driver core being `_nvngx.dll`. It returns
`FAIL_PlatformError` before it inspects a single argument. OptiScaler installs as `dxgi.dll` or
`winmm.dll`, so it fails that test like anything else would.

This library exists to be named correctly. It does nothing else: it forwards create, evaluate and
release, so the calls into the snippet originate from a module the snippet accepts.

The prebuilt DLL is committed because it is 12 KB, changes almost never, and has to be in the package
for a drop-in build to work at all. To rebuild it:

    cmake -S . -B build -A x64
    cmake --build build --config Release

One detail is load-bearing and not obvious. The forwarder must not `return snippetFn(...)` -- that is a
tail call, the compiler emits a `jmp`, this module's frame disappears, and the snippet then resolves its
caller to whoever called the forwarder. The result goes into a `volatile` local first.

## Model weights

It also serves the Neural Rendering "Model weights" sets. The model DLL reads its weights as resources
(`WEIGHTS_*`) when a feature is created; the forwarder patches only that DLL's import table and answers
from `<folder>\<RESOURCE>.<CRC32 of the stock resource>.bin`. A file is used only when its CRC and size match
the DLL it is read by, otherwise the DLL's own weights are used and a line is logged.

A set may hold `<RESOURCE>.<CRC32>.diff` instead of the full `.bin`: a file with only what the set changed compared with
the weights in the player's own model DLL (layout in `OptiScaler/dlssnr/DlssNr_WeightsDiff.h`: header with sizes and two
CRCs, then the byte-wise difference packed with the Windows Compression API, LZMS). The forwarder adds it to the DLL's
resource in memory and serves the result like a full file. A usable `.bin` wins; one that is missing, of another size or unreadable falls through to the `.diff`. The file is checked
against the real resource (sizes, the DLL's CRC, the CRC of the rebuilt weights); on any failure, including running out
of memory, the DLL's own weights are used and a line says why. Older forwarders ignore `.diff` files and run stock.

Exports:

- `dlssnr_weights_select2(dirA, dirB)`: `WEIGHTS_HT` or `WEIGHTS_PL` (some modified DLSS-NR DLLs) = Model A, Preset A, is served from `dirA`,
  `WEIGHTS_CC_SMALL_FP8*` (Model B, Preset B / Default) from `dirB`. Null or empty = the DLL's own.
  The resource name is matched exactly. Any other `WEIGHTS_*` resource now always runs the DLL's own weights,
  even with a set chosen (one log line); before, one folder was served for every `WEIGHTS_*` resource.
- `dlssnr_weights_select(dir)`: the first version, one folder for both models (kept for older OptiScaler builds).
- `dlssnr_weights_outcome(modelB)`: what the last read of that model's set got (0 = Model A, 1 = Model B), as a number
  (`DlssNr::WeightsOutcome::Kind` in `DlssNr_WeightsOutcome.h`): nothing read yet, in use, or why not (no file for this
  DLL, other weights, damaged, newer file format, cannot unpack, not enough memory, unreadable, no Preset B model in
  this DLL). The menu and the Status page say it in words. It takes no lock, so it never waits on a read.
- `dlssnr_weights_take_log(buffer, size)`: the log lines since the last call.
