#!/usr/bin/env python3
"""One-command SNL LFP preprocessing and report generation.

Example:
    python run_snl_full.py --raw-input "D:/data/数据集.zip" --workers 4
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
from preprocessing_pipeline import recursive_extract_zip  # noqa: E402


def run(command: list[str]) -> None:
    print('>', ' '.join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-input', type=Path, required=True, help='Outer ZIP or an extracted data directory.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--chemistry', default='LFP')
    parser.add_argument('--keep-extracted', action='store_true', help='Keep data/interim/snl_extracted after processing.')
    args = parser.parse_args()

    raw_input = args.raw_input.expanduser().resolve()
    interim_root = PROJECT_ROOT / 'data' / 'interim'
    extracted_root = interim_root / 'snl_extracted'
    processed_root = PROJECT_ROOT / 'data' / 'processed' / 'snl'
    log_root = PROJECT_ROOT / 'results' / 'run_logs'
    log_root.mkdir(parents=True, exist_ok=True)

    if raw_input.is_file() and raw_input.suffix.lower() == '.zip':
        recursive_extract_zip(raw_input, extracted_root)
        input_root = extracted_root
    elif raw_input.is_dir():
        input_root = raw_input
    else:
        raise FileNotFoundError(raw_input)

    run([
        sys.executable,
        str(PROJECT_ROOT / 'scripts' / 'run_snl_parallel_resume.py'),
        '--input-root', str(input_root),
        '--output-root', str(processed_root),
        '--workers', str(args.workers),
        '--chemistry', args.chemistry.upper(),
    ])
    run([
        sys.executable,
        str(PROJECT_ROOT / 'scripts' / 'build_snl_reports.py'),
        '--project-root', str(PROJECT_ROOT),
    ])
    run([
        sys.executable,
        str(PROJECT_ROOT / 'scripts' / 'export_excel_results.py'),
        '--project-root', str(PROJECT_ROOT),
    ])
    run([
        sys.executable,
        str(PROJECT_ROOT / 'plot_all_baselines.py'),
    ])

    if raw_input.is_file() and not args.keep_extracted and extracted_root.exists():
        shutil.rmtree(extracted_root)
        print(f'Removed extracted cache: {extracted_root}')

    print('\nCompleted.')
    print(f'Processed data: {processed_root}')
    print(f'CSV reports: {PROJECT_ROOT / "results"}')
    print(f'Excel report: {PROJECT_ROOT / "results" / "snl_lfp_run_report.xlsx"}')
    print(f'Sample data workbook: {processed_root / "snl_lfp_processed_samples.xlsx"}')
    print(f'Figures: {PROJECT_ROOT / "figures" / "run_outputs"}')


if __name__ == '__main__':
    main()
