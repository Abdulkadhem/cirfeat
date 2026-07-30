param(
    [Parameter(Mandatory = $true)]
    [string]$HostName,
    [Parameter(Mandatory = $true)]
    [int]$Port,
    [string]$User = "root",
    [string]$RemoteRoot = "/workspace/cirfeat"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Archive = Join-Path $ProjectRoot "cirfeat_vast_bundle.tar.gz"
if (-not (Test-Path -LiteralPath $Archive)) {
    throw "Missing deployment archive: $Archive"
}

$Remote = "${User}@${HostName}"
$RemoteArchive = "/workspace/cirfeat_vast_bundle.tar.gz"

scp -P $Port $Archive "${Remote}:${RemoteArchive}"
if ($LASTEXITCODE -ne 0) {
    throw "Archive upload failed."
}

ssh -p $Port $Remote "mkdir -p '$RemoteRoot' && tar -xzf '$RemoteArchive' -C '$RemoteRoot'"
if ($LASTEXITCODE -ne 0) {
    throw "Remote extraction failed."
}

ssh -p $Port $Remote "bash '$RemoteRoot/scripts/vast_bootstrap.sh' '$RemoteRoot'"
if ($LASTEXITCODE -ne 0) {
    throw "Remote bootstrap failed."
}

Write-Host "Vast.ai node is ready at $RemoteRoot"
