#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
READER_DIR = PROJECT_ROOT / 'scripts' / 'readers'
sys.path.insert(0, str(READER_DIR))
sys.path.insert(0, str(PROJECT_ROOT))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def csv_row_count(path: Path) -> int:
    with path.open('rb') as f:
        return max(sum(1 for _ in f) - 1, 0)


def process_one(source_str: str, output_root_str: str) -> dict[str, object]:
    source = Path(source_str)
    output_root = Path(output_root_str)
    sys.path.insert(0, str(READER_DIR))
    sys.path.insert(0, str(PROJECT_ROOT))
    from read_snl_sample import read_snl_file
    from preprocessing_pipeline import normalise_points

    destination = output_root / f'{source.stem}_unified.csv'
    started = time.perf_counter()
    try:
        frame = normalise_points(read_snl_file(source))
        frame.to_csv(destination, index=False)
        return {
            'dataset': 'snl',
            'source_file': str(source),
            'source_sha256': sha256_file(source),
            'processed_file': str(destination),
            'rows': len(frame),
            'record_types': '|'.join(sorted(frame['record_type'].dropna().astype(str).unique())),
            'status': 'processed',
            'error': '',
            'runtime_s': round(time.perf_counter() - started, 3),
        }
    except Exception as exc:
        return {
            'dataset': 'snl',
            'source_file': str(source),
            'source_sha256': sha256_file(source),
            'processed_file': '',
            'rows': 0,
            'record_types': '',
            'status': 'failed',
            'error': f'{type(exc).__name__}: {exc}',
            'runtime_s': round(time.perf_counter() - started, 3),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--chemistry', default='LFP')
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    allowed = {'.xls', '.xlsx', '.txt'}
    files = sorted(
        p for p in args.input_root.rglob(f'{args.chemistry}_*')
        if p.is_file() and p.suffix.lower() in allowed
    )

    existing_rows: list[dict[str, object]] = []
    pending: list[Path] = []
    for source in files:
        destination = args.output_root / f'{source.stem}_unified.csv'
        if destination.exists() and destination.stat().st_size > 100:
            existing_rows.append({
                'dataset': 'snl',
                'source_file': str(source),
                'source_sha256': sha256_file(source),
                'processed_file': str(destination),
                'rows': csv_row_count(destination),
                'record_types': 'eis' if source.suffix.lower() == '.txt' else 'timeseries',
                'status': 'processed',
                'error': '',
                'runtime_s': '',
            })
        else:
            pending.append(source)

    index_path = args.output_root / 'processed_index.csv'
    fieldnames = [
        'dataset', 'source_file', 'source_sha256', 'processed_file', 'rows',
        'record_types', 'status', 'error', 'runtime_s'
    ]
    all_rows = existing_rows.copy()
    pd.DataFrame(all_rows, columns=fieldnames).to_csv(index_path, index=False)

    print(f'total={len(files)} existing={len(existing_rows)} pending={len(pending)} workers={args.workers}', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_one, str(source), str(args.output_root)): source
            for source in pending
        }
        completed = 0
        for future in as_completed(futures):
            row = future.result()
            all_rows.append(row)
            completed += 1
            pd.DataFrame(all_rows, columns=fieldnames).sort_values('source_file').to_csv(index_path, index=False)
            print(
                f'[{completed}/{len(pending)}] {row["status"]} '
                f'{Path(str(row["source_file"])).name} rows={row["rows"]} runtime={row["runtime_s"]}',
                flush=True,
            )

    index = pd.DataFrame(all_rows, columns=fieldnames).sort_values('source_file')
    index.to_csv(index_path, index=False)
    print(index['status'].value_counts(dropna=False).to_string())


if __name__ == '__main__':
    main()
