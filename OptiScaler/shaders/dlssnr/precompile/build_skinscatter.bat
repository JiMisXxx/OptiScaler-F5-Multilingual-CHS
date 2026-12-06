@echo off
setlocal
rem Rebuild the skin softening kernel (dxc cs_6_0 DXIL; header made from the .cso with create_header.py).
set "DXC=%~dp0..\..\shader_tools\dxc.exe"
set "HEADER=%~dp0..\..\shader_tools\create_header.py"
set "SOURCE=%~dp0dlssnr_skinscatter.hlsl"

"%DXC%" -T cs_6_0 -E ScatterMain -O3 -Qstrip_debug -Qstrip_reflect "%SOURCE%" -Fo "%~dp0dlssnr_skinscatter_Shader.cso"
if errorlevel 1 exit /b 1
python "%HEADER%" "%~dp0dlssnr_skinscatter_Shader.cso" "%~dp0dlssnr_skinscatter_Shader.h" dlssnr_skinscatter_cso
