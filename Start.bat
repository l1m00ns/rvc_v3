@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title RVC Studio

echo ============================================================
echo   RVC Studio - demarrage
echo ============================================================

if not exist ".venv\Scripts\python.exe" (
  echo [1/4] Creation de l'environnement Python .venv...
  where python >nul 2>&1
  if errorlevel 1 (
    echo [ERREUR] Python est introuvable. Installez Python 3.10+ depuis https://www.python.org/downloads/
    pause
    exit /b 1
  )
  python -m venv .venv
  if errorlevel 1 (
    echo [ERREUR] Creation du venv impossible.
    pause
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERREUR] Installation des dependances impossible.
    pause
    exit /b 1
  )
)

rem Verification des dependances a chaque lancement
".venv\Scripts\python.exe" -c "import fastapi, uvicorn, torch, numpy, soundfile, librosa" >nul 2>&1
if errorlevel 1 (
  echo [2/4] Installation des dependances manquantes...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERREUR] pip install a echoue.
    pause
    exit /b 1
  )
)

rem Interface web compilee si absente
if not exist "dist\index.html" (
  where npm >nul 2>&1
  if not errorlevel 1 (
    echo [3/4] Compilation de l'interface...
    call npm install --no-audit --no-fund
    call npm run build
  ) else (
    echo [3/4] npm introuvable : impossible de compiler l'interface web.
  )
)

rem Application de bureau Tauri si deja compilee
if exist "src-tauri\target\release\rvc-studio.exe" (
  echo [4/4] Lancement de l'application de bureau RVC Studio...
  start "" "src-tauri\target\release\rvc-studio.exe"
  exit /b 0
)

rem Un backend tourne-t-il deja ?
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:7865/api/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1"
if not errorlevel 1 (
  echo [4/4] Backend deja actif - ouverture de l'interface...
  start "" "http://127.0.0.1:7865/"
  exit /b 0
)

echo [4/4] Lancement du moteur Python et de l'interface web...
start "RVC Studio - Backend" /min ".venv\Scripts\python.exe" -m backend.main
echo Attente du moteur sur http://127.0.0.1:7865 ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ok=$false; for($i=0;$i -lt 120;$i++){ try { $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:7865/api/health' -TimeoutSec 2; if($r.StatusCode -eq 200){ $ok=$true; break } } catch {}; Start-Sleep -Milliseconds 700 }; if($ok){ exit 0 } else { exit 1 }"
if errorlevel 1 (
  echo [ERREUR] Le backend n'a pas demarre. Verifiez la fenetre "RVC Studio - Backend".
  pause
  exit /b 1
)
start "" "http://127.0.0.1:7865/"
echo RVC Studio est pret : http://127.0.0.1:7865/
ping -n 4 127.0.0.1 >nul
exit /b 0
