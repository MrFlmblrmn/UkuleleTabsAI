@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: .venv not found. Run install.bat first.
    exit /b 1
)

".venv\Scripts\python.exe" cli.py %*
if errorlevel 1 pause
