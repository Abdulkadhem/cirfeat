param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot),
    [Parameter(Mandatory = $true)]
    [string]$RemoteHost,
    [Parameter(Mandatory = $true)]
    [int]$RemotePort,
    [int]$PollSeconds = 45
)

$ErrorActionPreference = "Continue"
$resultDir = Join-Path $ProjectRoot "outputs\vast_full_champion_watch"
$watcherLog = Join-Path $resultDir "watcher.log"
$localArchive = Join-Path $ProjectRoot "outputs\vast_full_champion.tar.gz"
$partialArchive = "$localArchive.partial"
$remoteArchive = "/workspace/cirfeat/outputs/vast_full_champion.tar.gz"

New-Item -ItemType Directory -Force -Path $resultDir | Out-Null
Add-Content -LiteralPath $watcherLog -Value "[$(Get-Date -Format o)] Watcher started."

while ($true) {
    $probe = "supervisorctl status cirfeat 2>&1; if test -s $remoteArchive; then echo ARCHIVE_READY; else echo ARCHIVE_MISSING; fi"
    $output = & ssh -o BatchMode=yes -o ConnectTimeout=15 -p $RemotePort $RemoteHost $probe 2>&1
    $text = $output -join "`n"
    if ($LASTEXITCODE -ne 0) {
        Start-Sleep -Seconds $PollSeconds
        continue
    }
    if ($text -match "ARCHIVE_READY") {
        if (Test-Path -LiteralPath $partialArchive) {
            Remove-Item -LiteralPath $partialArchive -Force
        }
        & scp -o BatchMode=yes -o ConnectTimeout=20 -P $RemotePort "${RemoteHost}:$remoteArchive" $partialArchive 2>> $watcherLog
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $partialArchive)) {
            Move-Item -LiteralPath $partialArchive -Destination $localArchive -Force
            $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $localArchive).Hash
            Add-Content -LiteralPath $watcherLog -Value "[$(Get-Date -Format o)] Complete SHA256=$hash"
            Set-Content -LiteralPath (Join-Path $resultDir "COMPLETE") -Value $hash
            exit 0
        }
    }
    if ($text -match "cirfeat\s+(EXITED|FATAL|STOPPED|BACKOFF)" -and $text -notmatch "ARCHIVE_READY") {
        Set-Content -LiteralPath (Join-Path $resultDir "FAILED") -Value $text
        exit 2
    }
    Start-Sleep -Seconds $PollSeconds
}
