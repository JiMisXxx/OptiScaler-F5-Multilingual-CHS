# Checks package_release.ps1 runs on the engine sets (dot-sourced there; tools\test_engine_package_checks.ps1 runs them on
# dummy folders). Kernels, weights and execution plans are wilsjo2's or NVIDIA's and never ship: these refuse, they do not
# clean up.

# Before anything is staged: the build output's OptiScaler folder holds no kernel sets, weights or nvfp4 folder of any
# name that starts so (nvfp4_old, nvfp4.bak).
function Assert-NoKernelsInBuildOutput {
    param([Parameter(Mandatory)][string]$OptiScalerFolder)
    foreach ($pattern in @('nr_kernels*', 'nr_weights*', 'nvfp4*')) {
        $left = @(Get-ChildItem -LiteralPath $OptiScalerFolder -Force -Filter $pattern -ErrorAction SilentlyContinue)
        if ($left.Count -gt 0) {
            throw "REFUSING: the build output holds $($left.Name -join ', ') in $OptiScalerFolder. Kernels and weights never ship: move it out of the build output."
        }
    }
}

# On the finished stage: nr_kernels holds exactly the named set folders, each with exactly set.txt and nr_engine.dll; no
# kernels, PTX, plans, weights, compiled code or archives anywhere (also with another suffix after the extension, such as
# .cubin.bak), no weights or nvfp4 folder, no plugin DLL outside the set folders.
function Assert-EngineStage {
    param([Parameter(Mandatory)][string]$Stage, [Parameter(Mandatory)][string[]]$SetNames)
    $stage = (Get-Item -LiteralPath $Stage -Force).FullName.TrimEnd('\', '/')  # one spelling of the path, so the -like tests below match
    $kernels = "$stage\OptiScaler\nr_kernels"
    if (-not (Test-Path -LiteralPath $kernels -PathType Container)) { throw 'REFUSING: the package has no nr_kernels folder' }
    $want = @($SetNames | Sort-Object) -join '|'
    $have = @(Get-ChildItem -LiteralPath $kernels -Force | ForEach-Object { $_.Name } | Sort-Object) -join '|'
    if ($want -ne $have) { throw "REFUSING: nr_kernels holds $($have -replace '\|', ', '), expected exactly $($want -replace '\|', ', ')" }
    foreach ($name in $SetNames) {
        $set = Get-Item -LiteralPath "$kernels\$name" -Force
        if (-not $set.PSIsContainer) { throw "REFUSING: nr_kernels\$name is a file, not a folder" }
        $inSet = @(Get-ChildItem -LiteralPath $set.FullName -Recurse -Force | ForEach-Object { $_.Name } | Sort-Object)
        if (($inSet -join '|') -ne 'nr_engine.dll|set.txt') {
            throw "REFUSING: nr_kernels\$name holds $($inSet -join ', '), expected exactly set.txt and nr_engine.dll"
        }
    }
    $bannedParts = @('cubin', 'ptx', 'plan', 'bin', 'fatbin', 'dat', 'zip', 'nvvm', 'ltoir', 'fatbinary', 'cubin2')
    $bannedFiles = @(Get-ChildItem -LiteralPath $stage -Recurse -Force -File | Where-Object {
            $parts = @($_.Name.ToLowerInvariant().Split('.') | Select-Object -Skip 1)
            $inSetFolder = $_.FullName -like "$kernels\*\nr_engine.dll"
            ($parts | Where-Object { $bannedParts -contains $_ }).Count -gt 0 -or $_.Name -like 'ptxas*' -or $_.Name -like 'nvcc*' -or
            ($_.Name -like 'nr_engine*.dll' -and -not $inSetFolder)
        })
    if ($bannedFiles.Count -gt 0) {
        throw "REFUSING: kernels, weights, plans, archives or a second plugin in the package: $(($bannedFiles | Select-Object -First 8 | ForEach-Object { $_.FullName.Substring($stage.Length) }) -join ', ')"
    }
    $bannedFolders = @(Get-ChildItem -LiteralPath $stage -Recurse -Force -Directory | Where-Object { ($_.Name -like 'nvfp4*' -or $_.Name -like 'nr_weights*') -and $_.Parent.FullName -ne $kernels })  # the set folders themselves are named NVFP4 ... and were checked above
    if ($bannedFolders.Count -gt 0) {
        throw "REFUSING: weights or an nvfp4 folder in the package: $(($bannedFolders | ForEach-Object { $_.FullName.Substring($stage.Length) }) -join ', ')"
    }
}
