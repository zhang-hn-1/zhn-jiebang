@echo off
if "%~1"=="" (
  echo Usage: run_snl_full.bat "D:\path\to\数据集.zip" [workers]
  exit /b 1
)
set WORKERS=%~2
if "%WORKERS%"=="" set WORKERS=4
python run_snl_full.py --raw-input "%~1" --workers %WORKERS%
