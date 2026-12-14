@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "MODE=cuda"
set "DEV=0"

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--cpu" (
    set "MODE=cpu"
) else if /I "%~1"=="--dev" (
    set "DEV=1"
) else (
    echo Unknown argument: %~1
    echo Usage: install.bat [--cpu] [--dev]
    exit /b 2
)
shift
goto parse_args
:args_done

set "PYCMD="
py -3.10 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PYCMD=py -3.10"
if not defined PYCMD (
    python -c "import sys; assert sys.version_info[:2]==(3,10)" >nul 2>&1
    if not errorlevel 1 set "PYCMD=python"
)
if not defined PYCMD (
    echo ERROR: Python 3.10 was not found.
    echo Install Python 3.10 from https://www.python.org/downloads/
    echo and enable "Add Python to PATH", then run install.bat again.
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment with %PYCMD% ...
    %PYCMD% -m venv .venv
    if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" -c "import sys; assert sys.version_info[:2]==(3,10)" >nul 2>&1
if errorlevel 1 (
    echo ERROR: .venv exists but is not Python 3.10. Delete .venv and retry.
    exit /b 1
)

echo Upgrading pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip wheel
if errorlevel 1 exit /b 1

if /I "%MODE%"=="cpu" (
    set "REQ=requirements-cpu.txt"
) else (
    set "REQ=requirements.txt"
)

echo Installing %REQ% ...
".venv\Scripts\python.exe" -m pip install -r "%REQ%"
if errorlevel 1 exit /b 1

if "%DEV%"=="1" (
    echo Installing test dependencies ...
    ".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt
    if errorlevel 1 exit /b 1
)

echo Generating demo audio ...
".venv\Scripts\python.exe" scripts\make_demo.py

echo.
".venv\Scripts\python.exe" -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
echo.
echo Installation complete.
echo Start the web app:  run.bat
echo CLI example:        cli.bat song.mp3 --demucs --device auto --out-dir out
