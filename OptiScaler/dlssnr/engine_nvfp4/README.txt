nr_engine_nvfp4 / nr_engine_fp8: the NVFP4, INT8 and FP8 Neural Rendering engines as plugin DLLs
==========================================================================================================

What it is
  A third party's host (wilsjo/ and wilsjo_0103/, GPL-3.0, copied unmodified, see their SOURCE.txt) plus our shim (shim.cpp,
  vit_reuse.h). The host records one whole Model A pass on the caller's command list from kernels and weights the player
  supplies. Two builds of the same shim:
    nr_engine_nvfp4.vcxproj  host v0.10.1 (wilsjo/): NVFP4 and INT8. Every NVFP4 / INT8 set has its own copy of this DLL.
    nr_engine_fp8.vcxproj    host v0.10.3.1 (wilsjo_0103/ in front of the unchanged files of wilsjo/): FP8.
  A plugin refuses a kind it is not built for (nr_engine_set_kind returns 0 and dlssnr_call_error says why).
    NVFP4  "nvfp4" pack folder (host4, swin4, split4, vit4, prepost4, modelA, ffn_v2.cubin, net4_set10/11.txt). RTX 50 only.
           Has the ViT bottleneck reuse (nr_engine_set_reuse); it works through that host's 4-bit pass hook.
    INT8   "int8" pack folder (modelA_i8.plan, int8_set<N>.bin/.txt). RTX 30 and newer. No reuse: every frame runs whole.
    FP8    "fp8" pack folder (modelA_fp8.plan, fp8_set<N>.bin/.txt). RTX 30 and newer (RTX 40 runs the sm89 code, with the
           host's per-file fallback to sm86). No reuse.
  Nothing of NVIDIA's runtime is loaded. INT8 and FP8 never turn the 4-bit layers on.

Exports (C, __cdecl)
  dlssnr_call_create / dlssnr_call_evaluate_v2 / dlssnr_call_release / dlssnr_call_error
      the forwarder's own shapes (OptiScaler/dlssnr/forwarder/dlssnr_forwarder.cpp), so the pipeline calls them the same way
  nr_engine_set_kind(kind)                  0 NVFP4, 1 INT8, 2 FP8: the kind of this DLL, told before the first create. Returns 0
                                            for a kind the build does not run, or a different kind once a feature exists.
                                            Not called = NVFP4 (the first packs).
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

Build (not part of OptiScaler.sln yet)
  MSBuild OptiScaler\dlssnr\engine_nvfp4\nr_engine_nvfp4.vcxproj /p:Configuration=Release /p:Platform=x64 /p:SolutionDir=<repo root>\
  -> x64\Release\nr_engine_nvfp4\nr_engine_nvfp4.dll   (NVFP4 and INT8)
  MSBuild OptiScaler\dlssnr\engine_nvfp4\nr_engine_fp8.vcxproj, same switches
  -> x64\Release\nr_engine_fp8\nr_engine_fp8.dll   (FP8)

GPU test (needs a GPU the kind supports and the pack folder; checks D3D12 debug layer errors and video memory)
  --kind nvfp4|int8|fp8 picks the engine; --mode run times GPU evaluations and prints the output CRC32 (--in a DX10 RGBA8
  .dds, --out, --csv); --mode multi keeps several plugin DLLs alive (--plugins "dll|pack|kind|set;...")
  cl /O2 /MD /EHsc /std:c++20 tests\life.cpp d3d12.lib dxgi.lib dxguid.lib
  life.exe --engine <dll> --pack <nvfp4 pack folder> --mode life
  life.exe --engine <dll> --pack <nvfp4 pack folder> --mode formats --size 1280x720
