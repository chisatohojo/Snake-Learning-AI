@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Python environment missing. See README.md for setup.
    pause
    exit /b 1
)
for %%A in (%*) do if /i "%%~A"=="--once" goto console
start "" ".venv\Scripts\pythonw.exe" -B -m snake_learning_ai.progress_monitor %*
exit /b
:console
".venv\Scripts\python.exe" -B -m snake_learning_ai.progress_monitor %*
exit /b %errorlevel%
