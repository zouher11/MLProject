@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Environnement Python absent. Suivre les instructions du README.md.
  pause
  exit /b 1
)
if not exist "frontend\dist\index.html" (
  echo Interface non compilee. Executer npm install puis npm run build dans frontend.
  pause
  exit /b 1
)
echo Ouvrir http://127.0.0.1:8000 dans votre navigateur.
echo Pour arreter le serveur : Ctrl+C.
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
