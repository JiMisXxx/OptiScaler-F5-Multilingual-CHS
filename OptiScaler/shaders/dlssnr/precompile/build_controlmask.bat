@echo off
setlocal
rem Rebuild the control texture kernel (dxc cs_6_0 DXIL; header made from the .cso with create_header.py).
set "DXC=%~dp0..\..\shader_tools\dxc.exe"
set "HEADER=%~dp0..\..\shader_tools\create_header.py"
set "SOURCE=%~dp0dlssnr_controlmask.hlsl"

"%DXC%" -T cs_6_0 -E ControlMain -O3 -Qstrip_debug -Qstrip_reflect "%SOURCE%" -Fo "%~dp0dlssnr_controlmask_Shader.cso"
if errorlevel 1 exit /b 1
python "%HEADER%" "%~dp0dlssnr_controlmask_Shader.cso" "%~dp0dlssnr_controlmask_Shader.h" dlssnr_controlmask_cso
