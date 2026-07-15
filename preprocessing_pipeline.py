#!/usr/bin/env python3
"""Unified preprocessing entry point for Stanford 49Ah and Sandia SNL data.

Default behavior processes the LFP subset only. The Sandia package is suitable
for SOC/rate/temperature/abuse generalization, but it is not treated as a full
lifetime RUL dataset and the pipeline does not fabricate SOH labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
READER_DIR = PROJECT_ROOT / "scripts" / "readers"
sys.path.insert(0, str(READER_DIR))

from read_snl_sample import read_snl_file  # noqa: E402
from read_stanford49_sample import read_stanford49_file  # noqa: E402

SUPPORTED_SNL = {".xls", ".xlsx", ".txt"}
SUPPORTED_STANFORD = {".csv", ".xls", ".xlsx", ".parquet"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def recursive_extract_zip(source_zip: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source_zip) as archive:
        archive.extractall(destination)
    pending = list(destination.rglob("*.zip"))
    for nested in pending:
        nested_destination = nested.with_suffix("")
        if nested_destination.exists() and any(nested_destination.iterdir()):
            continue
        nested_destination.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(nested) as archive:
                archive.extractall(nested_destination)
        except zipfile.BadZipFile:
            continue
    return destination


def discover_files(raw_input: Path, interim_root: Path, dataset: str) -> list[Path]:
    if raw_input.is_file() and raw_input.suffix.lower() == ".zip":
        extracted = interim_root / f"{dataset}_extracted"
        recursive_extract_zip(raw_input, extracted)
        search_root = extracted
    elif raw_input.is_dir():
        search_root = raw_input
    else:
        raise FileNotFoundError(raw_input)

    allowed = SUPPORTED_SNL if dataset == "snl" else SUPPORTED_STANFORD
    return sorted(
        path for path in search_root.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed
    )


def normalise_points(frame: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = [
        "cycle_index", "step_index", "timestamp_s", "step_time_s", "current_a",
        "voltage_v", "charge_capacity_ah", "discharge_capacity_ah",
        "charge_energy_wh", "discharge_energy_wh", "temperature_c",
        "temperature_max_c", "internal_resistance_ohm", "frequency_hz",
        "impedance_real_ohm", "impedance_imag_ohm", "soc", "soh",
    ]
    for column in numeric_columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    core = [c for c in ["timestamp_s", "current_a", "voltage_v", "frequency_hz"] if c in frame]
    if core:
        frame = frame.dropna(subset=core, how="all")

    duplicate_keys = [
        c for c in ["source_file", "record_type", "cycle_index", "step_index", "timestamp_s", "frequency_hz"]
        if c in frame
    ]
    if duplicate_keys:
        frame = frame.drop_duplicates(subset=duplicate_keys, keep="first")

    sort_keys = [c for c in ["source_file", "cycle_index", "timestamp_s", "frequency_hz"] if c in frame]
    if sort_keys:
        frame = frame.sort_values(sort_keys, kind="stable", na_position="last")
    return frame.reset_index(drop=True)


def build_cycle_summary(frame: pd.DataFrame) -> pd.DataFrame:
    points = frame[frame["record_type"].eq("timeseries")].copy()
    points = points.dropna(subset=["cycle_index"])
    if points.empty:
        return pd.DataFrame()

    group_columns = ["dataset_id", "cell_id", "chemistry", "test_type", "source_file", "cycle_index"]
    summary = points.groupby(group_columns, dropna=False).agg(
        n_points=("timestamp_s", "size"),
        start_time_s=("timestamp_s", "min"),
        end_time_s=("timestamp_s", "max"),
        min_voltage_v=("voltage_v", "min"),
        max_voltage_v=("voltage_v", "max"),
        min_current_a=("current_a", "min"),
        max_current_a=("current_a", "max"),
        max_charge_capacity_ah=("charge_capacity_ah", "max"),
        max_discharge_capacity_ah=("discharge_capacity_ah", "max"),
        mean_temperature_c=("temperature_c", "mean"),
        max_temperature_c=("temperature_max_c", "max"),
    ).reset_index()
    summary["duration_s"] = summary["end_time_s"] - summary["start_time_s"]
    summary["soh"] = np.nan
    summary["soh_label_status"] = "not_available_do_not_infer_from_rate_protocol"
    return summary


def process_dataset(
    dataset: str,
    raw_input: Path,
    interim_root: Path,
    processed_root: Path,
    chemistry: str | None,
    max_files: int,
) -> pd.DataFrame:
    files = discover_files(raw_input, interim_root, dataset)
    if dataset == "snl" and chemistry:
        files = [path for path in files if path.name.startswith(f"{chemistry}_")]
    if max_files > 0:
        files = files[:max_files]

    output_root = processed_root / dataset
    output_root.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict[str, object]] = []

    for number, source in enumerate(files, start=1):
        try:
            frame = read_snl_file(source) if dataset == "snl" else read_stanford49_file(source)
            frame = normalise_points(frame)
            relative_name = source.stem.replace(" ", "_") + "_unified.csv"
            destination = output_root / relative_name
            frame.to_csv(destination, index=False)
            index_rows.append({
                "dataset": dataset,
                "source_file": str(source),
                "source_sha256": sha256_file(source),
                "processed_file": str(destination),
                "rows": len(frame),
                "record_types": "|".join(sorted(frame["record_type"].dropna().astype(str).unique())),
                "status": "processed",
                "error": "",
            })
            print(f"[{number}/{len(files)}] processed {source.name}: {len(frame)} rows")
        except Exception as exc:
            index_rows.append({
                "dataset": dataset,
                "source_file": str(source),
                "source_sha256": sha256_file(source),
                "processed_file": "",
                "rows": 0,
                "record_types": "",
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"[{number}/{len(files)}] failed {source.name}: {exc}")

    index = pd.DataFrame(index_rows)
    index.to_csv(output_root / "processed_index.csv", index=False)

    processed_frames = []
    for processed_file in index.loc[index["status"].eq("processed"), "processed_file"]:
        processed_frames.append(pd.read_csv(processed_file))
    if processed_frames:
        combined = pd.concat(processed_frames, ignore_index=True)
        cycle_summary = build_cycle_summary(combined)
        cycle_summary.to_csv(output_root / "cycle_summary.csv", index=False)
    return index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["snl", "stanford49"], required=True)
    parser.add_argument("--raw-input", type=Path, required=True)
    parser.add_argument("--interim-root", type=Path, default=PROJECT_ROOT / "data" / "interim")
    parser.add_argument("--processed-root", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--chemistry", default="LFP", help="SNL filename chemistry filter; use ALL to disable.")
    parser.add_argument("--max-files", type=int, default=0, help="0 processes all discovered files.")
    args = parser.parse_args()

    chemistry = None if args.chemistry.upper() == "ALL" else args.chemistry.upper()
    index = process_dataset(
        dataset=args.dataset,
        raw_input=args.raw_input,
        interim_root=args.interim_root,
        processed_root=args.processed_root,
        chemistry=chemistry,
        max_files=args.max_files,
    )
    summary = {
        "dataset": args.dataset,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "discovered_or_attempted": len(index),
        "processed": int(index["status"].eq("processed").sum()) if not index.empty else 0,
        "failed": int(index["status"].eq("failed").sum()) if not index.empty else 0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
