param(
    [Parameter(Mandatory = $true)]
    [string]$HostName,
    [Parameter(Mandatory = $true)]
    [int]$Port,
    [string]$User = "root",
    [string]$RemoteArchive = "/workspace/cirfeat/outputs/vast_seed0.tar.gz"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Destination = Join-Path $ProjectRoot "outputs"
New-Item -ItemType Directory -Force -Path $Destination | Out-Null

$Remote = "${User}@${HostName}"
scp -P $Port "${Remote}:${RemoteArchive}" $Destination
if ($LASTEXITCODE -ne 0) {
    throw "Result download failed."
}

Write-Host "Downloaded results to $Destination"
