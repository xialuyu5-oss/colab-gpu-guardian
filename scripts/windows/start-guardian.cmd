@echo off
chcp 65001 >nul
wscript.exe "%~dp0start-guardian.vbs" %*
echo [OK] Colab GPU Guardian started in background.
