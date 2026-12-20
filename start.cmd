@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto ready
for %%V in (3.12 3.13 3.11 3.10) do (
    py -%%V -c "import sys" >nul 2>&1 && (
        py -%%V -m venv .venv || goto fail
        goto ready
    )
)
python -c "import sys; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,13)))" >nul 2>&1 || goto missing
python -m venv .venv || goto fail
:ready
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import numpy, matplotlib, pyqtgraph; from PySide6 import QtWidgets" >nul 2>&1
if errorlevel 1 (
    "%PY%" -m pip install -r requirements.txt || goto fail
)
"%PY%" main.py || goto fail
exit /b 0
:missing
echo Python 3.10-3.13 required. Install with winget install -e --id Python.Python.3.12
:fail
pause
exit /b 1
