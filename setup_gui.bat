@echo off
rem First-time setup for start_gui.html (messages are printed by GUI\launcher.py).
rem Run again after moving the project folder or changing the Python environment.
setlocal
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" --version >nul 2>&1
if errorlevel 1 goto nopython
"%PY%" "GUI\launcher.py" --setup
goto end
:nopython
echo Python was not found. Install Python 3.11 from https://www.python.org/ and add it to PATH.
:end
echo.
pause
