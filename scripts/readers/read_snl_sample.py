#!/usr/bin/env python3
"""Read one Sandia cell-testing file into the project-wide point-level schema.

Supported inputs:
- Sandia ARBIN OOXML workbooks, including files named .xls that are internally XLSX
- Sandia EIS TXT files

The reader intentionally ignores Statistics_* worksheets when loading point-level data.
"""
from __future__ import annotations

import argparse
import io
import re
from pathlib import Path
from typing import Iterable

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

COLUMN_MAP = {
    "Cycle_Index": "cycle_index",
    "Step_Index": "step_index",
    "Test_Time(s)": "timestamp_s",
    "Step_Time(s)": "step_time_s",
    "Current(A)": "current_a",
    "Voltage(V)": "voltage_v",
    "Charge_Capacity(Ah)": "charge_capacity_ah",
    "Discharge_Capacity(Ah)": "discharge_capacity_ah",
    "Charge_Energy(Wh)": "charge_energy_wh",
    "Discharge_Energy(Wh)": "discharge_energy_wh",
    "Internal_Resistance(Ohm)": "internal_resistance_ohm",
}


def parse_filename(path: Path) -> dict[str, object]:
    name = path.name
    chem = re.match(r"(LCO|LFP|NCA|NMC)", name)
    cell = re.match(r"(LCO|LFP|NCA|NMC)_(\d+)", name)
    temp = re.search(r"_(5C|15C|25C|35C|45C)(?:_|\.)", name)
    if "_Reg" in name:
        test_type = "cycle_regular"
    elif "_Mod" in name:
        test_type = "cycle_modified"
    elif "_Abuse" in name:
        test_type = "abuse"
    elif "_Cycling" in name:
        test_type = "eis_cycled"
    elif "_Pristine" in name:
        test_type = "eis_pristine"
    else:
        test_type = "unknown"
    return {
        "chemistry": chem.group(1) if chem else None,
        "cell_id": f"{cell.group(1)}_{cell.group(2)}" if cell else None,
        "nominal_temperature_c": int(temp.group(1)[:-1]) if temp else np.nan,
        "test_type": test_type,
    }


def _excel_source(path: Path) -> io.BytesIO:
    # Many Sandia files use an .xls suffix but contain an OOXML/XLSX payload.
    payload = path.read_bytes()
    if not payload.startswith(b"PK"):
        raise ValueError(
            f"{path.name} is not an OOXML workbook. Install xlrd and add a true-XLS "
            "branch if a legacy binary workbook is encountered."
        )
    return io.BytesIO(payload)


def read_snl_excel(path: Path) -> pd.DataFrame:
    source = _excel_source(path)
    book = pd.ExcelFile(source, engine="openpyxl")
    channel_sheets = [s for s in book.sheet_names if s.startswith("Channel_")]
    if not channel_sheets:
        raise ValueError(f"No Channel_* worksheet found in {path}")

    frames: list[pd.DataFrame] = []
    for sheet in channel_sheets:
        frame = pd.read_excel(book, sheet_name=sheet)
        frame["_source_sheet"] = sheet
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)

    metadata = parse_filename(path)
    output = raw.rename(columns=COLUMN_MAP).copy()

    temperature_columns = [
        c for c in raw.columns if str(c).startswith("Temperature (C)_")
    ]
    if temperature_columns:
        temperatures = raw[temperature_columns].apply(pd.to_numeric, errors="coerce")
        output["temperature_c"] = temperatures.mean(axis=1)
        output["temperature_max_c"] = temperatures.max(axis=1)
    else:
        output["temperature_c"] = np.nan
        output["temperature_max_c"] = np.nan

    output["dataset_id"] = "SNL_SANDIA_CELL_TESTING_2017"
    output["source_family"] = "sandia_cell_testing_archive"
    output["cell_id"] = metadata["cell_id"]
    output["chemistry"] = metadata["chemistry"]
    output["nominal_temperature_c"] = metadata["nominal_temperature_c"]
    output["test_type"] = metadata["test_type"]
    output["record_type"] = "timeseries"
    output["source_file"] = str(path)
    output["frequency_hz"] = np.nan
    output["impedance_real_ohm"] = np.nan
    output["impedance_imag_ohm"] = np.nan
    output["soc"] = np.nan
    output["soh"] = np.nan

    required = ["timestamp_s", "current_a", "voltage_v"]
    missing = [c for c in required if c not in output.columns]
    if missing:
        output["quality_flag"] = "missing:" + "|".join(missing)
    else:
        output["quality_flag"] = "ok"

    for column in UNIFIED_COLUMNS:
        if column not in output.columns:
            output[column] = np.nan
    return output[UNIFIED_COLUMNS]


def read_snl_eis(path: Path) -> pd.DataFrame:
    lines = path.read_text(errors="replace").splitlines()
    header_index = next(
        (i for i, line in enumerate(lines) if line.strip().startswith("Freq(Hz)")),
        None,
    )
    end_comments = next(
        (i for i, line in enumerate(lines) if line.strip() == "End Comments"),
        None,
    )
    if header_index is None or end_comments is None:
        raise ValueError(f"EIS table markers were not found in {path}")

    columns = re.split(r"\s+", lines[header_index].strip())
    data_text = "\n".join(lines[end_comments + 1 :])
    eis = pd.read_csv(
        io.StringIO(data_text),
        sep=r"\s+",
        names=columns,
        engine="python",
    )
    metadata = parse_filename(path)
    output = pd.DataFrame(index=eis.index)
    output["dataset_id"] = "SNL_SANDIA_CELL_TESTING_2017"
    output["source_family"] = "sandia_cell_testing_archive"
    output["cell_id"] = metadata["cell_id"]
    output["chemistry"] = metadata["chemistry"]
    output["nominal_temperature_c"] = metadata["nominal_temperature_c"]
    output["test_type"] = metadata["test_type"]
    output["record_type"] = "eis"
    output["source_file"] = str(path)
    output["frequency_hz"] = pd.to_numeric(eis.get("Freq(Hz)"), errors="coerce")
    output["impedance_real_ohm"] = pd.to_numeric(eis.get("Z'(a)"), errors="coerce")
    output["impedance_imag_ohm"] = pd.to_numeric(eis.get("Z''(b)"), errors="coerce")
    output["quality_flag"] = "ok"
    for column in UNIFIED_COLUMNS:
        if column not in output.columns:
            output[column] = np.nan
    return output[UNIFIED_COLUMNS]


def read_snl_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xls", ".xlsx"}:
        return read_snl_excel(path)
    if suffix == ".txt":
        return read_snl_eis(path)
    raise ValueError(f"Unsupported SNL file type: {path.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("snl_sample_unified.csv"))
    parser.add_argument("--head", type=int, default=0, help="Keep only the first N rows; 0 keeps all.")
    args = parser.parse_args()

    frame = read_snl_file(args.input)
    if args.head > 0:
        frame = frame.head(args.head)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"rows={len(frame)} columns={len(frame.columns)} output={args.output}")


if __name__ == "__main__":
    main()
