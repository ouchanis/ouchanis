<#
.SYNOPSIS
  Stop a campaign. Without -Now the runner starts no new job and exits when
  the running jobs finish. With -Now the running jobs are stopped too and are
  rerun from their start next time (run.ps1 with the same -Campaign).
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File vm\stop.ps1 -Campaign revision -Now
#>
[CmdletBinding()]
param([string]$Campaign = "revision", [switch]$Now)
$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Repo
$argList = @("-m", "vm.runner", "stop", "--campaign", $Campaign)
if ($Now) { $argList += "--now" }
& (Join-Path $Repo ".venv\Scripts\python.exe") @argList
