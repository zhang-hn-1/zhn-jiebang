param(
    [Parameter(Mandatory=$true)]
    [string]$RawInput,
    [int]$Workers = 4
)

$ErrorActionPreference = "Stop"
python run_snl_full.py --raw-input $RawInput --workers $Workers
