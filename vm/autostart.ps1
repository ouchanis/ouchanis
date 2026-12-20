<#
.SYNOPSIS
  Resume a campaign automatically when you log on (for example after a
  Windows Update reboot). Registers a Task Scheduler task for the current
  user; -Remove deletes it. The runner refuses to start twice, so the task
  is harmless when the campaign is already running or finished.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File vm\autostart.ps1 -Campaign revision
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File vm\autostart.ps1 -Campaign revision -Remove
#>
[CmdletBinding()]
param([string]$Campaign = "revision", [switch]$Remove)
$ErrorActionPreference = "Stop"
$TaskName = "MalwareFL-VMRunner-$Campaign"
if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed task ${TaskName}."
    return
}
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$script = Join-Path $Repo "vm\run.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`" -Campaign $Campaign" `
    -WorkingDirectory $Repo
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
# Give OneDrive a minute to start before the runner copies to it.
$trigger.Delay = "PT1M"
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "Continue the VM runner campaign '$Campaign' after logon" -Force | Out-Null
Write-Host "Registered task ${TaskName}: campaign '$Campaign' resumes at each logon."
