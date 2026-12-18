@echo off
cd /d "%~dp0"
echo Arret de RVC Studio...
taskkill /IM rvc-studio.exe /F >nul 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'backend\.main' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
echo RVC Studio est arrete.
ping -n 3 127.0.0.1 >nul
