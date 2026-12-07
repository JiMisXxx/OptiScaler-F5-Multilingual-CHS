nr_engine_nvfp4: the NVFP4 Neural Rendering engine as a plugin DLL
==========================================================================================================

What it is
  A third party's host (wilsjo/, GPL-3.0, copied unmodified, see wilsjo/SOURCE.txt) plus our shim (shim.cpp, vit_reuse.h).
  The host records one whole Model A pass on the caller's command list from 4-bit kernels and weights the player supplies
  (an "nvfp4" pack folder: host4, swin4, split4, vit4, prepost4, modelA, ffn_v2.cubin, net4_set10.txt, net4_set11.txt).
  RTX 50 only. Nothing of NVIDIA's runtime is loaded.

Exports (C, __cdecl)
  dlssnr_call_create / dlssnr_call_evaluate_v2 / dlssnr_call_release / dlssnr_call_error
      the forwarder's own shapes (OptiScaler/dlssnr/forwarder/dlssnr_forwarder.cpp), so the pipeline calls them the same way
  nr_engine_configure(packDir, weightSet)   pack folder and weight set (0 Original, 10 2xPass, 11 3xPass) for the next create
  nr_engine_owns(feature)                   1 when this DLL made the feature (route evaluate / release by it)
  nr_engine_set_driver_query(query)         the driver's own nvapi_QueryInterface where the process hooks it (before the first create)
  nr_engine_release_device(device)          after the last feature of a device is released and the GPU is done with it
  nr_engine_set_reuse(mode)                 the next evaluation on this thread: 0 compute, keep nothing; 1 reuse the ViT
                                            bottleneck; 2 compute and keep it for a later 1. Consumed by that evaluation.
  nr_engine_status()                        one line of text for the menu
  nr_engine_set_log(fn), nr_engine_reuse_counters(feature, ...)   logging and test counters
  No exception leaves an export; a failure returns 0 / null and dlssnr_call_error() says why.

Build (not part of OptiScaler.sln yet)
  MSBuild OptiScaler\dlssnr\engine_nvfp4\nr_engine_nvfp4.vcxproj /p:Configuration=Release /p:Platform=x64 /p:SolutionDir=<repo root>\
  -> x64\Release\nr_engine_nvfp4\nr_engine_nvfp4.dll

GPU test (needs an RTX 50 and the pack folder; checks D3D12 debug layer errors and video memory)
  cl /O2 /MD /EHsc /std:c++20 tests\life.cpp d3d12.lib dxgi.lib dxguid.lib
  life.exe --engine <dll> --pack <nvfp4 pack folder> --mode life
  life.exe --engine <dll> --pack <nvfp4 pack folder> --mode formats --size 1280x720
