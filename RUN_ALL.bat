@echo off
setlocal
cd /d %~dp0

where py >nul 2>nul
if %errorlevel%==0 (
    set PY_CMD=py -3
) else (
    set PY_CMD=python
)

if not exist .venv\Scripts\python.exe (
    echo [1/4] Creating Python virtual environment...
    %PY_CMD% -m venv .venv || goto :error
)

set VENV_PY=.venv\Scripts\python.exe

echo [2/4] Installing core dependencies...
%VENV_PY% -m pip install --upgrade pip
%VENV_PY% -m pip install -r requirements-core.txt || goto :error

echo [3/4] Importing datasets, preprocessing, and running available baselines...
%VENV_PY% one_click.py --dataset auto || goto :error

echo [4/4] Finished.
echo Processed data: data\processed
echo Results: results\results_registry.csv
echo Figures: figures\figure_pack_week2
pause
exit /b 0

:error
echo.
echo Run failed. Check the error message above.
pause
exit /b 1
