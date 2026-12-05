@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process -Filter \"Name='powershell.exe'\" | Where-Object { $_.CommandLine -like '*colab_guardian.ps1*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host ('[STOP] PID=' + $_.ProcessId) }"
if /I "%~1"=="--release" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\colab_guardian.ps1" -ReleaseNow
) else (
    echo [INFO] Guardian stopped. Pass --release to also stop any active Colab GPU session.
)
