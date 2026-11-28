@echo off
title AI TRAFFIC HUD TEST SUITE
set "PY_EXE=C:\Users\HP\AppData\Roaming\uv\python\cpython-3.11.18-windows-x86_64-none\python.exe"
if exist "%PY_EXE%" (
    "%PY_EXE%" test_hud.py
) else (
    python test_hud.py
)
pause
