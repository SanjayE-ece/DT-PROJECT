@echo off
title ANTIGRAVITY // CYBER-TRAFFIC HUD
echo ======================================================================
echo   STARTING REAL-TIME AI TRAFFIC SIGN ^& SIGNAL HUD APPLICATION
echo ======================================================================
echo Controls:
echo   [Q] : Quit and release camera
echo   [S] : Save high-res screenshot
echo   [H] : Toggle HUD overlays
echo   [C] : Switch camera feed / synthetic simulator
echo   [M] : Toggle structural edge / mask view
echo ======================================================================

set "PY_EXE=C:\Users\HP\AppData\Roaming\uv\python\cpython-3.11.18-windows-x86_64-none\python.exe"
if exist "%PY_EXE%" (
    "%PY_EXE%" main.py %*
) else (
    python main.py %*
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Application exited with code %ERRORLEVEL%.
    pause
)
