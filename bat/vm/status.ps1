<#
.SYNOPSIS
  Show the progress of a campaign (jobs done, running, failed, time left).
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File vm\status.ps1 -Campaign revision
#>
[CmdletBinding()]
param([string]$Campaign = "revision")
$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Repo
& (Join-Path $Repo ".venv\Scripts\python.exe") -m vm.runner status --campaign $Campaign
