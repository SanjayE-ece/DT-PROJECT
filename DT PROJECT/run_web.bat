@echo off
title ANTIGRAVITY // CYBER-TRAFFIC HUD WEB PROTOTYPE
echo ======================================================================
echo   STARTING CYBERPUNK AI TRAFFIC HUD WEB SERVER (LOCALHOST:8080)
echo ======================================================================
echo Open your web browser and navigate to:
echo   http://localhost:8080
echo ======================================================================

set "PY_EXE=C:\Users\HP\AppData\Roaming\uv\python\cpython-3.11.18-windows-x86_64-none\python.exe"
if exist "%PY_EXE%" (
    "%PY_EXE%" web_app.py --port 8080 %*
) else (
    python web_app.py --port 8080 %*
)

pause
