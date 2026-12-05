@echo off
chcp 65001 >nul
python "%~dp0..\watch_metrics.py" %*
if errorlevel 1 (
    echo.
    echo [ERROR] watch_metrics.py exited with code %errorlevel%.
    pause
)
