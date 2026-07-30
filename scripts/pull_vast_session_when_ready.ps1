param(
    [Parameter(Mandatory = $true)]
    [string]$HostName,
    [Parameter(Mandatory = $true)]
    [int]$Port,
    [string]$RemoteArchive = "/workspace/cirfeat_vast_session.tar.gz",
    [string]$LocalRoot = (
        Join-Path (Split-Path -Parent $PSScriptRoot) "outputs\vast_session"
    ),
    [datetime]$DeadlineUtc = [datetime]::UtcNow.AddHours(4)
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $LocalRoot | Out-Null
$logPath = Join-Path $LocalRoot "armed_pull.log"

function Write-ArmedLog([string]$Message) {
    $line = "{0:o} {1}" -f [datetime]::UtcNow, $Message
    Add-Content -LiteralPath $logPath -Value $line
}

Write-ArmedLog "Started armed result puller for ${HostName}:${Port}"
$ready = $false
while ([datetime]::UtcNow -lt $DeadlineUtc) {
    & ssh -o ConnectTimeout=10 -p $Port "root@$HostName" `
        "test -f /workspace/CIRFEAT_RESULTS_READY"
    if ($LASTEXITCODE -eq 0) {
        $ready = $true
        break
    }
    Start-Sleep -Seconds 30
}

if (-not $ready) {
    Write-ArmedLog "ERROR: result-ready marker was not observed before deadline"
    exit 2
}

Write-ArmedLog "Result-ready marker observed; starting SCP"
$archiveName = Split-Path -Leaf $RemoteArchive
$shaName = "${archiveName}.sha256"
$localArchive = Join-Path $LocalRoot $archiveName
$localSha = Join-Path $LocalRoot $shaName

& scp -P $Port "root@${HostName}:${RemoteArchive}" $localArchive
if ($LASTEXITCODE -ne 0) {
    Write-ArmedLog "ERROR: archive SCP failed"
    exit 3
}
& scp -P $Port "root@${HostName}:${RemoteArchive}.sha256" $localSha
if ($LASTEXITCODE -ne 0) {
    Write-ArmedLog "ERROR: SHA file SCP failed"
    exit 4
}

$expected = ((Get-Content -LiteralPath $localSha -Raw).Trim() -split "\s+")[0].ToLowerInvariant()
$actual = (Get-FileHash -LiteralPath $localArchive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $expected) {
    Write-ArmedLog "ERROR: SHA mismatch expected=$expected actual=$actual"
    exit 5
}
Write-ArmedLog "SHA256 PASS $actual"

$listing = Join-Path $LocalRoot "archive_listing.txt"
& tar -tzf $localArchive | Set-Content -LiteralPath $listing
if ($LASTEXITCODE -ne 0) {
    Write-ArmedLog "ERROR: tar listing failed"
    exit 6
}

$extractRoot = Join-Path $LocalRoot "extracted"
New-Item -ItemType Directory -Force -Path $extractRoot | Out-Null
& tar -xzf $localArchive -C $extractRoot
if ($LASTEXITCODE -ne 0) {
    Write-ArmedLog "ERROR: tar extraction failed"
    exit 7
}

New-Item -ItemType File -Force -Path (Join-Path $LocalRoot "LOCAL_PULL_VERIFIED") | Out-Null
Write-ArmedLog "PASS: archive downloaded, verified, listed, and extracted"
