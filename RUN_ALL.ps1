$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv/Scripts/python.exe")) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3 -m venv .venv
    } else {
        python -m venv .venv
    }
}

$python = ".venv/Scripts/python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install -r requirements-core.txt
& $python one_click.py --dataset auto
Write-Host "Completed. See data/processed, results/results_registry.csv, and figures/figure_pack_week2."
