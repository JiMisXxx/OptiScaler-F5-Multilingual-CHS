@echo off
setlocal
rem Rebuild the two skin mask kernels (dxc cs_6_0 DXIL; header made from the .cso with create_header.py).
set "DXC=%~dp0..\..\shader_tools\dxc.exe"
set "HEADER=%~dp0..\..\shader_tools\create_header.py"
set "SOURCE=%~dp0dlssnr_skinmask.hlsl"

"%DXC%" -T cs_6_0 -E TokenMain -O3 -Qstrip_debug -Qstrip_reflect "%SOURCE%" -Fo "%~dp0dlssnr_skinmask_tokens_Shader.cso"
if errorlevel 1 exit /b 1
python "%HEADER%" "%~dp0dlssnr_skinmask_tokens_Shader.cso" "%~dp0dlssnr_skinmask_tokens_Shader.h" dlssnr_skinmask_tokens_cso
if errorlevel 1 exit /b 1

"%DXC%" -T cs_6_0 -E UpMain -O3 -Qstrip_debug -Qstrip_reflect "%SOURCE%" -Fo "%~dp0dlssnr_skinmask_up_Shader.cso"
if errorlevel 1 exit /b 1
python "%HEADER%" "%~dp0dlssnr_skinmask_up_Shader.cso" "%~dp0dlssnr_skinmask_up_Shader.h" dlssnr_skinmask_up_cso
