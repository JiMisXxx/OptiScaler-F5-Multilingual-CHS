param(
    [string]$Fxc = "$PSScriptRoot/../OptiScaler/shaders/shader_tools/fxc.exe",
    [string]$Dxc = "$PSScriptRoot/../OptiScaler/shaders/shader_tools/dxc.exe",
    [string]$OutputDirectory
)

$ErrorActionPreference = "Stop"
$PreDir = Join-Path $PSScriptRoot "..\OptiScaler\shaders\rcas\precompile"

if (!$OutputDirectory) { $OutputDirectory = $PreDir }
$OutputDirectory = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName

function Write-CHeader([string]$BinPath, [string]$HeaderPath, [string]$VarName) {
    $bytes = [System.IO.File]::ReadAllBytes($BinPath)
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine("#pragma once")
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("inline static const unsigned char $VarName[] = {")
    for ($i = 0; $i -lt $bytes.Length; $i += 16) {
        $end = [Math]::Min($i + 16, $bytes.Length) - 1
        $hex = ($bytes[$i..$end] | ForEach-Object { "0x{0:x2}" -f $_ }) -join ", "
        $comma = if ($i + 16 -lt $bytes.Length) { "," } else { "" }
        [void]$sb.AppendLine("    $hex$comma")
    }
    [void]$sb.AppendLine("};")
    [System.IO.File]::WriteAllText($HeaderPath, $sb.ToString(), [System.Text.UTF8Encoding]::new($false))
    Write-Host "Generated $HeaderPath ($($bytes.Length) bytes)"
}

$StandardShaders = @(
    @{ Hlsl = "rcas.hlsl";                Prefix = "RCAS_Shader";                Var = "rcas" },
    @{ Hlsl = "da_rcas_sharpen.hlsl";     Prefix = "da_rcas_sharpen_Shader";     Var = "da_rcas_sharpen" },
    @{ Hlsl = "da_das_sharpen.hlsl";      Prefix = "da_das_sharpen_Shader";      Var = "da_das_sharpen" },
    @{ Hlsl = "baba_neural_sharpen.hlsl"; Prefix = "baba_neural_sharpen_Shader"; Var = "baba_neural_sharpen" }
)

foreach ($s in $StandardShaders) {
    $src = Join-Path $PreDir $s.Hlsl
    $cso = Join-Path $OutputDirectory "$($s.Prefix).cso"
    $cso11 = Join-Path $OutputDirectory "$($s.Prefix)_Dx11.cso"
    $spv = Join-Path $OutputDirectory "$($s.Prefix)_Vk.spv"

    & $Fxc /nologo /T cs_5_0 /E CSMain /O3 /Fo $cso11 $src
    if ($LASTEXITCODE -ne 0) { throw "Shader compilation failed for $src" }
    # Existing D3D12 sharpeners also support devices limited to Shader Model 5.
    Copy-Item $cso11 $cso -Force
    Write-CHeader $cso (Join-Path $OutputDirectory "$($s.Prefix).h") "$($s.Var)_cso"
    Write-CHeader $cso11 (Join-Path $OutputDirectory "$($s.Prefix)_Dx11.h") "$($s.Var)_cso"

    & $Dxc -nologo -T cs_6_0 -E CSMain -D VK_MODE -spirv -fspv-use-unknown-image-format '-fspv-target-env=vulkan1.1' -O3 -Fo $spv $src
    if ($LASTEXITCODE -ne 0) { throw "Shader compilation failed for $src" }
    Write-CHeader $spv (Join-Path $OutputDirectory "$($s.Prefix)_Vk.h") "$($s.Var)_spv"
}

# OptiSharpen 6 variants (Natural D10 / Crisp D10 p50 / Natural V4s3 x fp32/fp16 packed)
$OptiVariants = @(
    @{ Hlsl = "optisharpen.hlsl";           Model = 0; Stem = "optisharpen_natural";      Dx11 = $true  },
    @{ Hlsl = "optisharpen.hlsl";           Model = 1; Stem = "optisharpen_crisp";        Dx11 = $true  },
    @{ Hlsl = "optisharpen_fp16.hlsl";      Model = 0; Stem = "optisharpen_natural_fp16"; Dx11 = $false },
    @{ Hlsl = "optisharpen_fp16.hlsl";      Model = 1; Stem = "optisharpen_crisp_fp16";   Dx11 = $false },
    @{ Hlsl = "optisharpen_v4s3.hlsl";      Model = 0; Stem = "optisharpen_v4s3";         Dx11 = $true  },
    @{ Hlsl = "optisharpen_v4s3_fp16.hlsl"; Model = 0; Stem = "optisharpen_v4s3_fp16";    Dx11 = $false }
)

foreach ($v in $OptiVariants) {
    $src = Join-Path $PreDir $v.Hlsl
    $cso = Join-Path $OutputDirectory "$($v.Stem)_Shader.cso"
    $spv = Join-Path $OutputDirectory "$($v.Stem)_Shader_Vk.spv"

    & $Dxc -nologo -T cs_6_0 -E CSMain -D "OPTI_MODEL=$($v.Model)" -O3 -Fo $cso $src
    if ($LASTEXITCODE -ne 0) { throw "Shader compilation failed for $src" }
    Write-CHeader $cso (Join-Path $OutputDirectory "$($v.Stem)_Shader.h") "$($v.Stem)_cso"

    & $Dxc -nologo -T cs_6_0 -E CSMain -D VK_MODE -D "OPTI_MODEL=$($v.Model)" -spirv -fspv-use-unknown-image-format '-fspv-target-env=vulkan1.1' -O3 -Fo $spv $src
    if ($LASTEXITCODE -ne 0) { throw "Shader compilation failed for $src" }
    Write-CHeader $spv (Join-Path $OutputDirectory "$($v.Stem)_Shader_Vk.h") "$($v.Stem)_spv"

    if ($v.Dx11) {
        $cso11 = Join-Path $OutputDirectory "$($v.Stem)_Shader_Dx11.cso"
        & $Fxc /nologo /T cs_5_0 /E CSMain /D "OPTI_MODEL=$($v.Model)" /O3 /Fo $cso11 $src
        if ($LASTEXITCODE -ne 0) { throw "Shader compilation failed for $src" }
        Write-CHeader $cso11 (Join-Path $OutputDirectory "$($v.Stem)_Shader_Dx11.h") "$($v.Stem)_dx11_cso"
    }
}

Write-Host "All sharpen shaders compiled successfully."
