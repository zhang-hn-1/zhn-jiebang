$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3 -m venv .venv
}

.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.venv\Scripts\python.exe generate_all_figures.py
Write-Host "Figures generated in figures\figure_pack_week2"
