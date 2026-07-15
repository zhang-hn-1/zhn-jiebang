#!/usr/bin/env python3
"""Candidate-column reader for Stanford 49Ah pouch-cell files.

The raw Stanford dataset was not supplied, so this script never invents labels.
It maps known candidate names to the unified point-level schema and reports the
missing EV-driving, GITT, capacity, SOC and SOH fields for each file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

UNIFIED_COLUMNS = [
    "dataset_id", "source_family", "cell_id", "chemistry",
    "nominal_temperature_c", "test_type", "record_type", "source_file",
    "cycle_index", "step_index", "timestamp_s", "step_time_s",
    "current_a", "voltage_v", "charge_capacity_ah",
    "discharge_capacity_ah", "charge_energy_wh", "discharge_energy_wh",
    "temperature_c", "temperature_max_c", "internal_resistance_ohm",
    "frequency_hz", "impedance_real_ohm", "impedance_imag_ohm",
    "soc", "soh", "quality_flag",
]

CANDIDATES = {
    "timestamp_s": ["time_s", "time", "Time", "Test_Time(s)", "timestamp_s"],
    "current_a": ["current_a", "current", "Current", "Current(A)", "I"],
    "voltage_v": ["voltage_v", "voltage", "Voltage", "Voltage(V)", "V"],
    "temperature_c": ["temperature_c", "temperature", "Temperature", "Temp_C"],
    "cycle_index": ["cycle_index", "cycle", "Cycle", "Cycle_Index"],
    "step_index": ["step_index", "step", "Step", "Step_Index"],
    "charge_capacity_ah": ["charge_capacity_ah", "Charge_Capacity(Ah)"],
    "discharge_capacity_ah": ["discharge_capacity_ah", "Discharge_Capacity(Ah)", "capacity_ah"],
    "soc": ["soc", "SOC", "state_of_charge"],
    "soh": ["soh", "SOH", "state_of_health"],
}


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(
        f"Unsupported Stanford file type {suffix}. Add a MAT/HDF5 loader after inspecting the raw files."
    )


def read_stanford49_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    raw = _read_table(path)
    output = pd.DataFrame(index=raw.index)
    missing: list[str] = []
    for target, candidates in CANDIDATES.items():
        source = next((c for c in candidates if c in raw.columns), None)
        if source is None:
            output[target] = np.nan
            missing.append(target)
        else:
            output[target] = pd.to_numeric(raw[source], errors="coerce")

    output["dataset_id"] = "STANFORD_49AH_POUCH"
    output["source_family"] = "stanford_49ah"
    output["cell_id"] = path.stem
    output["chemistry"] = "LFP"
    output["nominal_temperature_c"] = np.nan
    output["test_type"] = "unknown_until_manifested"
    output["record_type"] = "timeseries"
    output["source_file"] = str(path)
    output["temperature_max_c"] = output["temperature_c"]
    output["quality_flag"] = "ok" if not missing else "missing:" + "|".join(missing)

    for column in UNIFIED_COLUMNS:
        if column not in output.columns:
            output[column] = np.nan
    return output[UNIFIED_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("stanford49_sample_unified.csv"))
    args = parser.parse_args()
    frame = read_stanford49_file(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(frame["quality_flag"].value_counts(dropna=False).to_string())
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
