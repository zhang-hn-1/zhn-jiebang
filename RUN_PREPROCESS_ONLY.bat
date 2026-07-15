@echo off
setlocal
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
    echo Please run RUN_ALL.bat once to create the environment.
    pause
    exit /b 1
)
.venv\Scripts\python.exe one_click.py --dataset auto --skip-baselines
pause
