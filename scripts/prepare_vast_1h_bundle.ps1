param(
    [string]$Output = "cirfeat_vast_1h_bundle.tar.gz"
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$outputPath = Join-Path $projectRoot $Output
$required = @(
    "pyproject.toml",
    "README.md",
    "configs",
    "src",
    "tests",
    "scripts",
    "vendor",
    "outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed0.pt",
    "outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed1.pt",
    "outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed2.pt"
)

foreach ($relativePath in $required) {
    $absolutePath = Join-Path $projectRoot $relativePath
    if (-not (Test-Path -LiteralPath $absolutePath)) {
        throw "Missing bundle input: $absolutePath"
    }
}

Push-Location $projectRoot
try {
    & tar -czf $outputPath @required
    if ($LASTEXITCODE -ne 0) {
        throw "tar failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $outputPath).Hash.ToLowerInvariant()
$size = (Get-Item -LiteralPath $outputPath).Length
Write-Output "Bundle: $outputPath"
Write-Output "Bytes: $size"
Write-Output "SHA256: $hash"
