param(
    [string]$TaskName = "ColabGpuGuardian",
    [string]$Preset = "",
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$VbsPath = Join-Path $PSScriptRoot "start-guardian.vbs"

if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "[OK] Unregistered scheduled task '$TaskName'." -ForegroundColor Yellow
    exit 0
}

$argStr = "`"$VbsPath`""
if ($Preset) {
    $ScriptPath = Join-Path $RepoRoot "scripts\colab_guardian.ps1"
    $psArgs = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$ScriptPath`" -Preset $Preset"
    $action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $psArgs -WorkingDirectory $RepoRoot
} else {
    $action = New-ScheduledTaskAction -Execute "wscript.exe" -Argument $argStr -WorkingDirectory $RepoRoot
}

$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Days 365) `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
Write-Host "[OK] Registered scheduled task '$TaskName' (AtLogOn). Start via: Start-ScheduledTask -TaskName '$TaskName'" -ForegroundColor Green
