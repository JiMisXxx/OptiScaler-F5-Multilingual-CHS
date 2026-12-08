nr_engine: the NVFP4, INT8 and FP8 Neural Rendering engines as one plugin DLL
==========================================================================

What it is
  A third party's host (wilsjo/, GPL-3.0, copied unmodified, see SOURCE.txt) plus our shim (shim.cpp, vit_reuse.h). The host
  records one whole Model A pass on the caller's command list from kernels and weights the player supplies. One build,
  nr_engine.vcxproj, for all three kinds; every set folder carries its own copy of the DLL (the 4-bit layers cannot be
  switched off again in a loaded copy, so a copy keeps one kind).
    NVFP4  "nvfp4" folder (host4, swin4, split4, vit4, prepost4, modelA, ffn_v2.cubin, net4_set10/11.txt). RTX 50 only.
           Has the ViT bottleneck reuse (nr_engine_set_reuse); it works through the host's 4-bit pass hook.
    INT8   "nvfp4\int8" folder (modelA_i8.plan, int8_set<N>.bin/.txt). RTX 30 and newer. No reuse: every frame runs whole.
    FP8    "nvfp4\fp8" folder (modelA_fp8.plan, fp8_set<N>.bin/.txt). RTX 30 and newer (RTX 40 runs the sm89 code, with the
           host's per-file fallback to sm86). No reuse.
  The folder is wilsjo2's OptiScaler NR v0.10.3.2 "nvfp4" folder as he ships it, put in the OptiScaler folder. Our release
  carries only the set folders (set.txt + this DLL); set.txt says files_from=nvfp4 and lists every file with size and CRC32.
  Nothing of NVIDIA's runtime is loaded. INT8 and FP8 never turn the 4-bit layers on.

Exports (C, __cdecl)
  dlssnr_call_create / dlssnr_call_evaluate_v2 / dlssnr_call_release / dlssnr_call_error
      the forwarder's own shapes (OptiScaler/dlssnr/forwarder/dlssnr_forwarder.cpp), so the pipeline calls them the same way
  nr_engine_set_kind(kind)                  0 NVFP4, 1 INT8, 2 FP8: the kind of this copy, told before the first create. Returns 0
                                            for an unknown kind, or a different kind once a feature exists or the 4-bit
                                            layers ran. Not called = NVFP4 (the first packs).
  nr_engine_host_version()                  the host release this DLL was built from ("v0.10.3.2"); a set.txt with
                                            host_version=... only loads a DLL that answers the same
  nr_engine_configure(packDir, weightSet)   pack folder and weight set for the next create (NVFP4 0/10/11, INT8 1-4,
                                            FP8 5, 6)
  nr_engine_owns(feature)                   1 when this DLL made the feature (route evaluate / release by it)
  nr_engine_set_driver_query(query)         the driver's own nvapi_QueryInterface where the process hooks it (before the first create)
  nr_engine_release_device(device)          after the last feature of a device is released and the GPU is done with it
  nr_engine_set_reuse(mode)                 NVFP4 only; the next evaluation on this thread: 0 compute, keep nothing; 1 reuse the ViT
                                            bottleneck; 2 compute and keep it for a later 1. Consumed by that evaluation.
  nr_engine_status()                        one line of text for the menu
  nr_engine_set_log(fn), nr_engine_reuse_counters(feature, ...)   logging and test counters
  No exception leaves an export; a failure returns 0 / null and dlssnr_call_error() says why.

Build (part of OptiScaler.sln, Release x64; on its own:)
  MSBuild OptiScaler\dlssnr\engine_nvfp4\nr_engine.vcxproj /p:Configuration=Release /p:Platform=x64 /p:SolutionDir=<repo root>  -> x64\Release\nr_engine\nr_engine.dll

GPU test (needs a GPU the kind supports and the pack folder; checks D3D12 debug layer errors and video memory)
  --kind nvfp4|int8|fp8 picks the engine; --mode run times GPU evaluations and prints the output CRC32 (--in a DX10 RGBA8
  .dds, --out, --csv); --mode multi keeps several plugin DLLs alive (--plugins "dll|pack|kind|set;...")
  cl /O2 /MD /EHsc /std:c++20 tests\life.cpp d3d12.lib dxgi.lib dxguid.lib
  life.exe --engine <dll> --pack <nvfp4 pack folder> --mode life
  life.exe --engine <dll> --pack <nvfp4 pack folder> --mode formats --size 1280x720
