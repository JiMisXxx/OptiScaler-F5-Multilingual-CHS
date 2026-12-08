# Runs the engine package checks (tools\engine_package_checks.ps1) on dummy folders: a clean one must pass, and every way
# a kernel, weights file or second plugin could get into a package must be refused. Needs no build.
#   powershell -File tools\test_engine_package_checks.ps1 [-Work <empty temp folder>]
param([string]$Work = (Join-Path ([IO.Path]::GetTempPath()) 'engine_package_checks_test'))
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\engine_package_checks.ps1"
$sets = @('NVFP4 (RTX 50)', 'INT8 (RTX 30+)', 'FP8 (RTX 30+)')
$failures = 0

function New-DummyStage([string]$name) {
    $stage = Join-Path $Work $name
    New-Item -ItemType Directory -Force -Path "$stage\OptiScaler\plugins" | Out-Null
    foreach ($s in $sets) {
        New-Item -ItemType Directory -Force -Path "$stage\OptiScaler\nr_kernels\$s" | Out-Null
        Set-Content -LiteralPath "$stage\OptiScaler\nr_kernels\$s\set.txt" -Value 'format=2'
        Set-Content -LiteralPath "$stage\OptiScaler\nr_kernels\$s\nr_engine.dll" -Value 'x'
    }
    Set-Content -LiteralPath "$stage\OptiScaler\plugins\f5low.dll" -Value 'x'
    return $stage
}
function Expect([string]$what, [bool]$ok, [scriptblock]$run) {
    $threw = $false
    $why = ''
    try { & $run } catch { $threw = $true; $why = $_.Exception.Message }
    if ($threw -eq $ok) { Write-Host "FAIL: $what $why"; $script:failures++ } else { Write-Host "ok:   $what" }
}

if (Test-Path -LiteralPath $Work) { Remove-Item -LiteralPath $Work -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Work | Out-Null

$clean = New-DummyStage 'clean'
Expect 'clean stage passes' $true { Assert-EngineStage -Stage $clean -SetNames $sets }

# A file added to the stage, in a set folder or elsewhere; each must be refused
$cases = @(
    @{ n = 'a .cubin in a set folder'; p = 'OptiScaler\nr_kernels\NVFP4 (RTX 50)\k.sm120.cubin' },
    @{ n = 'a .fatbin in a set folder'; p = 'OptiScaler\nr_kernels\INT8 (RTX 30+)\k.fatbin' },
    @{ n = 'a .dat in a set folder'; p = 'OptiScaler\nr_kernels\FP8 (RTX 30+)\w.dat' },
    @{ n = 'a .zip in a set folder'; p = 'OptiScaler\nr_kernels\FP8 (RTX 30+)\kernels.zip' },
    @{ n = 'a .cubin.bak in a set folder'; p = 'OptiScaler\nr_kernels\NVFP4 (RTX 50)\k.cubin.bak' },
    @{ n = 'an old plugin DLL in a set folder'; p = 'OptiScaler\nr_kernels\NVFP4 (RTX 50)\nr_engine_nvfp4.dll' },
    @{ n = 'a README in a set folder (only set.txt and the plugin)'; p = 'OptiScaler\nr_kernels\NVFP4 (RTX 50)\README.txt' },
    @{ n = 'a fourth set folder'; p = 'OptiScaler\nr_kernels\V7\set.txt' },
    @{ n = 'a stray file in nr_kernels'; p = 'OptiScaler\nr_kernels\notes.txt' },
    @{ n = 'nr_weights'; p = 'OptiScaler\nr_weights\Set\w.txt' },
    @{ n = 'nvfp4_old with a file'; p = 'OptiScaler\nvfp4_old\a.txt' },
    @{ n = 'an nvfp4 folder'; p = 'OptiScaler\nvfp4\a.txt' },
    @{ n = 'a .bin outside nr_kernels'; p = 'OptiScaler\plugins\model.bin' },
    @{ n = 'a .ptx anywhere'; p = 'docs\k.ptx' },
    @{ n = 'a .plan anywhere'; p = 'docs\modelA_i8.plan' },
    @{ n = 'a .fatbin.old anywhere'; p = 'OptiScaler\k.fatbin.old' },
    @{ n = 'ptxas'; p = 'OptiScaler\ptxas.exe' },
    @{ n = 'a plugin DLL outside a set folder'; p = 'OptiScaler\plugins\nr_engine.dll' },
    @{ n = 'a plugin DLL with a suffix outside'; p = 'nr_engine_fp8.dll' }
)
$i = 0
foreach ($c in $cases) {
    $stage = New-DummyStage ('case' + $i++)
    $target = Join-Path $stage $c.p
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    Set-Content -LiteralPath $target -Value 'x'
    Expect "refuses $($c.n)" $false { Assert-EngineStage -Stage $stage -SetNames $sets }
}
# A missing set, a set that is a file, an extra folder inside a set folder
$stage = New-DummyStage 'missing'
Remove-Item -LiteralPath "$stage\OptiScaler\nr_kernels\FP8 (RTX 30+)" -Recurse -Force
Expect 'refuses a missing set folder' $false { Assert-EngineStage -Stage $stage -SetNames $sets }
$stage = New-DummyStage 'nested'
New-Item -ItemType Directory -Force -Path "$stage\OptiScaler\nr_kernels\INT8 (RTX 30+)\int8" | Out-Null
Expect 'refuses a folder inside a set folder' $false { Assert-EngineStage -Stage $stage -SetNames $sets }
$stage = New-DummyStage 'nokernels'
Remove-Item -LiteralPath "$stage\OptiScaler\nr_kernels" -Recurse -Force
Expect 'refuses a package without nr_kernels' $false { Assert-EngineStage -Stage $stage -SetNames $sets }

# The build output's OptiScaler folder
foreach ($name in @('nr_kernels', 'nr_weights', 'nvfp4', 'nvfp4_old', 'nvfp4.bak', 'nr_kernels_old')) {
    $out = Join-Path $Work "out_$name"
    New-Item -ItemType Directory -Force -Path "$out\$name" | Out-Null
    Expect "build output with $name is refused" $false { Assert-NoKernelsInBuildOutput -OptiScalerFolder $out }
}
$out = Join-Path $Work 'out_clean'
New-Item -ItemType Directory -Force -Path "$out\plugins", "$out\LUTs" | Out-Null
Expect 'a clean build output passes' $true { Assert-NoKernelsInBuildOutput -OptiScalerFolder $out }

Remove-Item -LiteralPath $Work -Recurse -Force
if ($failures -gt 0) { Write-Host "$failures FAILED"; exit 1 }
Write-Host 'engine package checks: all passed'
