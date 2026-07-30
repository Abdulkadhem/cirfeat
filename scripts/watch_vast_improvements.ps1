param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot),
    [Parameter(Mandatory = $true)]
    [string]$RemoteHost,
    [Parameter(Mandatory = $true)]
    [int]$RemotePort,
    [int]$PollSeconds = 45
)

$ErrorActionPreference = "Continue"
$resultDir = Join-Path $ProjectRoot "outputs\vast_improvements_watch"
$telemetryPath = Join-Path $resultDir "telemetry.log"
$watcherLog = Join-Path $resultDir "watcher.log"
$localArchive = Join-Path $ProjectRoot "outputs\vast_improvements.tar.gz"
$partialArchive = "$localArchive.partial"
$remoteArchive = "/workspace/cirfeat/outputs/vast_improvements.tar.gz"

New-Item -ItemType Directory -Force -Path $resultDir | Out-Null

function Write-WatcherLog {
    param([string]$Message)
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss zzz"
    Add-Content -LiteralPath $watcherLog -Value "[$timestamp] $Message"
}

Write-WatcherLog "Improvement watcher started for $RemoteHost`:$RemotePort."

while ($true) {
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss zzz"
    $remoteProbe = "supervisorctl status cirfeat 2>&1; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>&1; if test -s $remoteArchive; then echo ARCHIVE_READY; else echo ARCHIVE_MISSING; fi"
    $probeOutput = & ssh -o BatchMode=yes -o ConnectTimeout=15 -p $RemotePort $RemoteHost $remoteProbe 2>&1
    $probeExit = $LASTEXITCODE
    Add-Content -LiteralPath $telemetryPath -Value "[$timestamp] exit=$probeExit"
    Add-Content -LiteralPath $telemetryPath -Value ($probeOutput -join [Environment]::NewLine)

    if ($probeExit -ne 0) {
        Write-WatcherLog "Probe failed (exit $probeExit); retrying."
        Start-Sleep -Seconds $PollSeconds
        continue
    }

    $probeText = $probeOutput -join "`n"
    if ($probeText -match "ARCHIVE_READY") {
        Write-WatcherLog "Remote improvement archive is ready; downloading."
        if (Test-Path -LiteralPath $partialArchive) {
            Remove-Item -LiteralPath $partialArchive -Force
        }
        & scp -o BatchMode=yes -o ConnectTimeout=20 -P $RemotePort "${RemoteHost}:$remoteArchive" $partialArchive 2>> $watcherLog
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $partialArchive)) {
            Move-Item -LiteralPath $partialArchive -Destination $localArchive -Force
            $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $localArchive).Hash
            Write-WatcherLog "Download complete: $localArchive SHA256=$hash"
            Set-Content -LiteralPath (Join-Path $resultDir "COMPLETE") -Value "$timestamp SHA256=$hash"
            exit 0
        }
        Write-WatcherLog "Archive download failed; retrying."
    }

    if ($probeText -match "cirfeat\s+(EXITED|FATAL|STOPPED|BACKOFF)" -and $probeText -notmatch "ARCHIVE_READY") {
        Write-WatcherLog "Improvement run stopped without a completed archive."
        Set-Content -LiteralPath (Join-Path $resultDir "FAILED") -Value $probeText
        exit 2
    }

    Start-Sleep -Seconds $PollSeconds
}
