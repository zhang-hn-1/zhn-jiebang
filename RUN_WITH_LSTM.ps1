$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv/Scripts/python.exe")) {
    throw "Run RUN_ALL.bat first."
}
$python = ".venv/Scripts/python.exe"
& $python -m pip install -r requirements-dl.txt
& $python one_click.py --dataset auto --with-deep-learning
