@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv
    if errorlevel 1 exit /b 1
)

.venv\Scripts\python.exe -m pip install -r requirements-core.txt
if errorlevel 1 exit /b 1

.venv\Scripts\python.exe generate_all_figures.py
if errorlevel 1 exit /b 1

echo.
echo Figures generated in figures\figure_pack_week2
pause
