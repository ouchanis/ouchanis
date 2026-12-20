<#
.SYNOPSIS
  Start or continue a campaign on Windows. By default the runner keeps
  running in the background after this window (or the RDP session) closes.

.PARAMETER SaveDir
  auto (default): C:\Users\1933358\OneDrive - Cesi\Bureau\Malware-Detection-FL-DRL-IoT-DT-results,
  one subfolder per campaign. Any other folder path, or none.

.PARAMETER SaveEveryMinutes
  Minutes between periodic saves (default 10). A save also follows every
  finished job.

.PARAMETER Schedule
  revision (paper: 5 seeds, 30 rounds), pilot (1 seed, a tenth of the
  budget) or smoke (every job in minutes). Omit it to continue a campaign.

.EXAMPLE
  # Check the whole pipeline in a few minutes, in this window:
  powershell -ExecutionPolicy Bypass -File vm\run.ps1 -Campaign smoke -Schedule smoke -Foreground
.EXAMPLE
  # The paper schedule, in the background:
  powershell -ExecutionPolicy Bypass -File vm\run.ps1 -Campaign revision -Schedule revision
.EXAMPLE
  # Continue the same campaign after a stop or a reboot:
  powershell -ExecutionPolicy Bypass -File vm\run.ps1 -Campaign revision
#>
[CmdletBinding()]
param(
    [string]$Campaign = "revision",
    [ValidateSet("revision", "pilot", "smoke")]
    [string]$Schedule,
    [string]$Workers = "auto",
    [string]$SaveDir = "auto",
    [int]$SaveEveryMinutes = 10,
    [switch]$Git,
    [switch]$Pdf,
    [switch]$Foreground,
    [string[]]$Extra = @()
)
$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvPy = Join-Path $Repo ".venv\Scripts\python.exe"
$VenvPyw = Join-Path $Repo ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $VenvPy)) { Write-Error "No .venv: run vm\setup.ps1 first."; exit 1 }

$argList = @(
    "-m", "vm.runner", "run",
    "--campaign", $Campaign,
    "--workers", $Workers,
    "--save-dir", $SaveDir,
    "--save-every", "$SaveEveryMinutes"
)
if ($Schedule) { $argList += @("--profile", $Schedule) }
if ($Git) { $argList += "--git" }
if ($Pdf) { $argList += "--pdf" }
$argList += $Extra

Set-Location $Repo
if ($Foreground) {
    & $VenvPy @argList
    exit $LASTEXITCODE
}

# Background: pythonw has no console window that could be closed by mistake.
# Start-Process joins arguments with spaces, so quote those that contain one
# (OneDrive folders usually do: "OneDrive - Company").
$quoted = $argList | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
$exe = if (Test-Path $VenvPyw) { $VenvPyw } else { $VenvPy }
$campaignDir = Join-Path $Repo "vm_runs\$Campaign"
New-Item -ItemType Directory -Force -Path $campaignDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$out = Join-Path $campaignDir "console-$stamp.out.txt"
$err = Join-Path $campaignDir "console-$stamp.err.txt"
try {
    $proc = Start-Process -FilePath $exe -ArgumentList ($quoted -join " ") -WorkingDirectory $Repo `
        -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -ErrorAction Stop
} catch {
    Write-Error "Could not start the runner: $_"
    exit 1
}
Start-Sleep -Seconds 8
if ($proc.HasExited) {
    Write-Warning "The runner stopped right away (exit code $($proc.ExitCode)). Last lines:"
    if (Test-Path $err) { Get-Content $err -Tail 20 }
    if (Test-Path $out) { Get-Content $out -Tail 20 }
    exit 1
}
Write-Host "Runner started in the background (pid $($proc.Id))."
Write-Host "Progress: $campaignDir\STATUS.md (also copied to OneDrive)"
Write-Host "Status:   powershell -ExecutionPolicy Bypass -File vm\status.ps1 -Campaign $Campaign"
Write-Host "Stop:     powershell -ExecutionPolicy Bypass -File vm\stop.ps1 -Campaign $Campaign"
