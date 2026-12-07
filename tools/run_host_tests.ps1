<#
.SYNOPSIS
  Builds and runs the host tests in tests\ that need no GPU and no game.

.DESCRIPTION
  Each test is one self-contained .cpp, compiled with one shared command line and run.
  tests\host_tests.txt lists the tests that CI runs: one test per line, its name, then any extra
  sources or flags it needs (e.g. OptiScaler\motion\OpticalFlow_Dx12.cpp), then after -- the
  arguments the test runs with; # starts a comment.
  -All tries every tests\*.cpp instead and prints which pass, which do not build and
  which fail, so the list can be grown.

  Exit code 0 = every listed test built and passed.

.EXAMPLE
  ./tools/run_host_tests.ps1
  ./tools/run_host_tests.ps1 -All
  ./tools/run_host_tests.ps1 -Only nr_guides_smoke,f5low_output_smoke
#>
param(
    [switch]$All,
    [string[]]$Only,
    [int]$TimeoutSeconds = 120,
    [string]$OutDir = (Join-Path ([System.IO.Path]::GetTempPath()) 'optiscaler_host_tests')
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio with the C++ x64 tools was not found.' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'

$extra = @{}; $runArgs = @{}
$list = if (Test-Path tests\host_tests.txt) { Get-Content tests\host_tests.txt } else { @() }
foreach ($line in $list) {
    $line = ($line -replace '#.*$', '').Trim()
    if (-not $line) { continue }
    $parts = $line -split '\s+', 2
    $rest = if ($parts.Count -gt 1) { $parts[1] } else { '' }
    $build, $run = $rest -split '(?:^|\s)--(?:\s|$)', 2
    $extra[$parts[0]] = "$build".Trim()
    $runArgs[$parts[0]] = "$run".Trim()
}
if ($Only) {
    $names = $Only
} elseif ($All) {
    $names = Get-ChildItem tests -Filter '*.cpp' | ForEach-Object { $_.BaseName }
} else {
    $names = @($extra.Keys | Sort-Object)
}

New-Item -ItemType Directory -Force $OutDir | Out-Null
$flags = '/nologo /std:c++20 /EHsc /W4 /O2 /utf-8 /I. /IOptiScaler /Iexternal\vulkan\include'
$libs = 'd3d12.lib d3d11.lib dxgi.lib dxguid.lib d3dcompiler.lib user32.lib ole32.lib advapi32.lib'

$passed = @(); $noBuild = @(); $failed = @()
foreach ($name in $names) {
    $src = "tests\$name.cpp"
    if (-not (Test-Path $src)) { $noBuild += "$name (no such file)"; continue }
    $obj = Join-Path $OutDir $name
    New-Item -ItemType Directory -Force $obj | Out-Null
    $exe = Join-Path $obj "$name.exe"
    $log = Join-Path $obj 'build.log'
    cmd /c "call `"$vcvars`" >nul 2>&1 && cl $flags $src $($extra[$name]) /Fe:`"$exe`" /Fo:`"$obj\\`" /link $libs > `"$log`" 2>&1"
    if ($LASTEXITCODE -ne 0) {
        $noBuild += $name
        if (-not $All) { Get-Content $log | Select-Object -Last 15 | Write-Host }
        continue
    }
    $start = @{ FilePath = $exe; WorkingDirectory = $repo; NoNewWindow = $true; PassThru = $true }
    if ($runArgs[$name]) { $start.ArgumentList = $runArgs[$name] }
    $p = Start-Process @start `
        -RedirectStandardOutput (Join-Path $obj 'out.log') -RedirectStandardError (Join-Path $obj 'err.log')
    $null = $p.Handle  # Windows PowerShell 5.1 leaves ExitCode empty unless the handle is read before the wait
    if (-not $p.WaitForExit($TimeoutSeconds * 1000)) {
        $p.Kill(); $failed += "$name (timeout)"; continue
    }
    if ($p.ExitCode -ne 0) {
        $failed += "$name (exit $($p.ExitCode))"
        if (-not $All) { Get-Content (Join-Path $obj 'out.log'), (Join-Path $obj 'err.log') | Select-Object -Last 15 | Write-Host }
        continue
    }
    $passed += $name
}

Write-Host "Passed: $($passed.Count)"
if ($All) { $passed | ForEach-Object { Write-Host "  PASS $_" } }
if ($noBuild.Count) { Write-Host "Did not build: $($noBuild.Count)"; $noBuild | ForEach-Object { Write-Host "  BUILD $_" } }
if ($failed.Count) { Write-Host "Failed: $($failed.Count)"; $failed | ForEach-Object { Write-Host "  FAIL $_" } }

if ($All) { exit 0 }
if ($noBuild.Count -or $failed.Count) { exit 1 }
exit 0
