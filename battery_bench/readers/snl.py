from __future__ import annotations

from pathlib import Path
import re
import pandas as pd
import numpy as np

from .base import BaseReader
from battery_bench.io import DatasetBundle, align_schema


# Cells excluded by the official BatteryML SNL preprocessor because of
# severe format/capacity issues. Keeping this list here makes local processing
# consistent with the official benchmark by default.
BATTERYML_EXCLUDED_CELLS = {
    "SNL_18650_NMC_25C_20-80_0.5-0.5C_d",
    "SNL_18650_LFP_25C_20-80_0.5-3C_a",
    "SNL_18650_NMC_25C_20-80_0.5-0.5C_a",
    "SNL_18650_LFP_25C_40-60_0.5-3C_b",
    "SNL_18650_NMC_25C_40-60_0.5-0.5C_a",
    "SNL_18650_LFP_25C_40-60_0.5-3C_a",
    "SNL_18650_NMC_25C_40-60_0.5-0.5C_b",
    "SNL_18650_LFP_15C_0-100_0.5-1C_a",
    "SNL_18650_LFP_25C_20-80_0.5-0.5C_b",
    "SNL_18650_LFP_15C_0-100_0.5-1C_b",
    "SNL_18650_NMC_25C_20-80_0.5-3C_a",
    "SNL_18650_LFP_15C_0-100_0.5-2C_a",
    "SNL_18650_LFP_25C_40-60_0.5-0.5C_b",
    "SNL_18650_LFP_25C_20-80_0.5-0.5C_c",
    "SNL_18650_LFP_25C_40-60_0.5-0.5C_a",
    "SNL_18650_LFP_25C_20-80_0.5-0.5C_d",
    "SNL_18650_LFP_25C_20-80_0.5-0.5C_a",
    "SNL_18650_NMC_25C_0-100_0.5-0.5C_a",
    "SNL_18650_NCA_25C_40-60_0.5-0.5C_a",
    "SNL_18650_NMC_25C_40-60_0.5-3C_a",
    "SNL_18650_NMC_25C_20-80_0.5-0.5C_b",
    "SNL_18650_NMC_25C_40-60_0.5-3C_b",
    "SNL_18650_NMC_25C_20-80_0.5-0.5C_c",
    "SNL_18650_NCA_25C_40-60_0.5-0.5C_b",
    "SNL_18650_NMC_25C_20-80_0.5-3C_b",
}


def _metadata_from_cell_id(cell_id: str) -> dict:
    parts = cell_id.split("_")
    result = {
        "chemistry": parts[2] if len(parts) > 2 else "",
        "ambient_temperature_c": np.nan,
        "soc_window": "",
        "charge_c_rate": np.nan,
        "discharge_c_rate": np.nan,
        "nominal_capacity_ah": np.nan,
    }
    if len(parts) > 3 and parts[3].upper().endswith("C"):
        try:
            result["ambient_temperature_c"] = float(parts[3][:-1])
        except ValueError:
            pass
    if len(parts) > 4:
        result["soc_window"] = parts[4]
    if len(parts) > 5:
        rate_text = parts[5].upper().removesuffix("C")
        rate_parts = rate_text.split("-")
        if len(rate_parts) == 2:
            try:
                result["charge_c_rate"] = float(rate_parts[0])
                result["discharge_c_rate"] = float(rate_parts[1])
            except ValueError:
                pass
    result["nominal_capacity_ah"] = 1.1 if result["chemistry"] == "LFP" else np.nan
    return result

ALIASES = {
    "cycle_index": ["Cycle_Index", "cycle_index", "Cycle Index", "cycle"],
    "voltage_v": ["Voltage (V)", "Voltage_V", "voltage_v", "Voltage"],
    "current_a": ["Current (A)", "Current_A", "current_a", "Current"],
    "temperature_c": ["Cell_Temperature (C)", "Temperature (C)", "temperature_c", "Temperature"],
    "charge_capacity_ah": ["Charge_Capacity (Ah)", "charge_capacity_ah", "Charge Capacity (Ah)"],
    "discharge_capacity_ah": ["Discharge_Capacity (Ah)", "discharge_capacity_ah", "Discharge Capacity (Ah)"],
    "time_s": ["Test_Time (s)", "test_time_s", "time_s", "Test Time (s)"],
}

def _find_col(columns, key, required=False):
    for name in ALIASES[key]:
        if name in columns:
            return name
    if required:
        raise KeyError(f"Missing required SNL column for {key}; available={list(columns)}")
    return None


def _cell_id_from_name(path: Path) -> str:
    name = path.stem
    name = re.sub(r"(?i)[_-]?(timeseries|cycle[_-]?data)$", "", name)
    return name

class SNLReader(BaseReader):
    """Read local Battery Archive/BatteryML-style SNL CSV files.

    The reader is deliberately local-first. It does not download data.
    """

    dataset_id = "snl_lfp"

    def __init__(self, data_dir: str | Path, chemistry: str = "LFP", eol_threshold: float = 0.8, reference_cycles: int = 5, exclude_batteryml_bad_cells: bool = True):
        super().__init__(data_dir)
        self.chemistry = chemistry.upper()
        self.eol_threshold = float(eol_threshold)
        self.reference_cycles = int(reference_cycles)
        self.exclude_batteryml_bad_cells = bool(exclude_batteryml_bad_cells)
        self.excluded_cells: list[str] = []

    def discover(self) -> list[tuple[str, Path | None, Path | None]]:
        csvs = list(self.data_dir.rglob("*.csv"))
        grouped: dict[str, dict[str, Path]] = {}
        for path in csvs:
            lower = path.name.lower()
            if "timeseries" in lower:
                kind = "timeseries"
            elif "cycle_data" in lower or "cycle-data" in lower or "cycledata" in lower:
                kind = "cycles"
            else:
                continue
            cell_id = _cell_id_from_name(path)
            grouped.setdefault(cell_id, {})[kind] = path
        rows = []
        for cell_id, paths in sorted(grouped.items()):
            if self.chemistry and self.chemistry not in cell_id.upper():
                continue
            if self.exclude_batteryml_bad_cells and cell_id in BATTERYML_EXCLUDED_CELLS:
                self.excluded_cells.append(cell_id)
                continue
            rows.append((cell_id, paths.get("timeseries"), paths.get("cycles")))
        return rows

    def _read_timeseries(self, cell_id: str, path: Path, sample_rows: int | None) -> pd.DataFrame:
        raw = pd.read_csv(path, nrows=sample_rows)
        cycle_col = _find_col(raw.columns, "cycle_index")
        voltage_col = _find_col(raw.columns, "voltage_v", required=True)
        current_col = _find_col(raw.columns, "current_a", required=True)
        temp_col = _find_col(raw.columns, "temperature_c")
        charge_col = _find_col(raw.columns, "charge_capacity_ah")
        discharge_col = _find_col(raw.columns, "discharge_capacity_ah")
        time_col = _find_col(raw.columns, "time_s", required=True)
        frame = pd.DataFrame({
            "dataset_id": self.dataset_id,
            "cell_id": cell_id,
            "experiment_id": "aging_cycle",
            "source_file": str(path.relative_to(self.data_dir)),
            "cycle_index": raw[cycle_col] if cycle_col else pd.NA,
            "profile_id": pd.NA,
            "time_s": pd.to_numeric(raw[time_col], errors="coerce"),
            "voltage_v": pd.to_numeric(raw[voltage_col], errors="coerce"),
            "current_a": pd.to_numeric(raw[current_col], errors="coerce"),
            "temperature_c": pd.to_numeric(raw[temp_col], errors="coerce") if temp_col else pd.NA,
            "soc": pd.NA,
            "soh": pd.NA,
            "charge_capacity_ah": pd.to_numeric(raw[charge_col], errors="coerce") if charge_col else pd.NA,
            "discharge_capacity_ah": pd.to_numeric(raw[discharge_col], errors="coerce") if discharge_col else pd.NA,
            "split": "unassigned",
            "label_source": "raw_snl_measurement",
            "quality_flag": "ok",
        })
        bad = ~(np.isfinite(frame["time_s"]) & np.isfinite(frame["voltage_v"]) & np.isfinite(frame["current_a"]))
        frame.loc[bad, "quality_flag"] = "nonfinite_required_field"
        return align_schema(frame, "timeseries")

    def _read_cycles(self, cell_id: str, path: Path) -> pd.DataFrame:
        raw = pd.read_csv(path)
        cell_meta = _metadata_from_cell_id(cell_id)
        cycle_col = _find_col(raw.columns, "cycle_index")
        charge_col = _find_col(raw.columns, "charge_capacity_ah")
        discharge_col = _find_col(raw.columns, "discharge_capacity_ah")
        temp_col = _find_col(raw.columns, "temperature_c")
        if cycle_col is None:
            raw = raw.copy()
            raw["__cycle_index"] = np.arange(len(raw))
            cycle_col = "__cycle_index"
        if discharge_col is None:
            raise KeyError(f"No discharge-capacity column in {path}")
        discharge = pd.to_numeric(raw[discharge_col], errors="coerce")
        valid_reference = discharge[(discharge > 0) & np.isfinite(discharge)].head(self.reference_cycles)
        if valid_reference.empty:
            raise ValueError(f"No valid reference capacity in {path}")
        q_ref = float(valid_reference.median())
        soh = discharge / q_ref
        cycle_index = pd.to_numeric(raw[cycle_col], errors="coerce")
        below = np.flatnonzero((soh <= self.eol_threshold).fillna(False).to_numpy())
        eol_cycle = int(cycle_index.iloc[below[0]]) if len(below) else None
        rul = (eol_cycle - cycle_index).clip(lower=0) if eol_cycle is not None else pd.Series(pd.NA, index=raw.index, dtype="Float64")
        quality = pd.Series("ok", index=raw.index, dtype="object")
        quality[discharge.isna()] = "missing_discharge_capacity"
        quality[(soh > 1.2) | (soh < 0)] = "capacity_outlier"
        frame = pd.DataFrame({
            "dataset_id": self.dataset_id,
            "cell_id": cell_id,
            "cycle_index": cycle_index,
            "nominal_capacity_ah": cell_meta["nominal_capacity_ah"],
            "reference_capacity_ah": q_ref,
            "charge_capacity_ah": pd.to_numeric(raw[charge_col], errors="coerce") if charge_col else pd.NA,
            "discharge_capacity_ah": discharge,
            "soh_capacity": soh,
            "rul_cycles": rul,
            "temperature_mean_c": pd.to_numeric(raw[temp_col], errors="coerce") if temp_col else cell_meta["ambient_temperature_c"],
            "charge_c_rate": cell_meta["charge_c_rate"],
            "discharge_c_rate": cell_meta["discharge_c_rate"],
            "eol_threshold": self.eol_threshold,
            "split": "unassigned",
            "source_file": str(path.relative_to(self.data_dir)),
            "quality_flag": quality,
            "reference_capacity_rule": f"median_first_{self.reference_cycles}_valid_cycles",
        })
        return align_schema(frame, "cycles")

    def read(self, sample_rows: int | None = None) -> DatasetBundle:
        discovered = self.discover()
        if not discovered:
            raise FileNotFoundError(
                f"No paired SNL CSV files found under {self.data_dir}. "
                "Expected names containing timeseries and cycle_data, with LFP in the cell ID."
            )
        timeseries_parts, cycle_parts, issues = [], [], []
        for cell_id in self.excluded_cells:
            issues.append({"cell_id": cell_id, "severity": "warning", "stage": "discover", "message": "Excluded by official BatteryML SNL bad-cell list"})
        for cell_id, ts_path, cycle_path in discovered:
            if ts_path:
                try:
                    timeseries_parts.append(self._read_timeseries(cell_id, ts_path, sample_rows))
                except Exception as exc:
                    issues.append({"cell_id": cell_id, "severity": "error", "stage": "timeseries", "message": str(exc)})
            else:
                issues.append({"cell_id": cell_id, "severity": "warning", "stage": "discover", "message": "timeseries file missing"})
            if cycle_path:
                try:
                    cycle_parts.append(self._read_cycles(cell_id, cycle_path))
                except Exception as exc:
                    issues.append({"cell_id": cell_id, "severity": "error", "stage": "cycles", "message": str(exc)})
            else:
                issues.append({"cell_id": cell_id, "severity": "warning", "stage": "discover", "message": "cycle_data file missing"})
        return DatasetBundle(
            dataset_id=self.dataset_id,
            timeseries=pd.concat(timeseries_parts, ignore_index=True) if timeseries_parts else pd.DataFrame(),
            cycles=pd.concat(cycle_parts, ignore_index=True) if cycle_parts else pd.DataFrame(),
            pulses=align_schema(pd.DataFrame(), "pulses"),
            metadata={
                "dataset_id": self.dataset_id,
                "chemistry_filter": self.chemistry,
                "cell_count_discovered": len(discovered),
                "eol_threshold": self.eol_threshold,
                "reference_cycles": self.reference_cycles,
                "batteryml_excluded_cell_count": len(self.excluded_cells),
                "exclude_batteryml_bad_cells": self.exclude_batteryml_bad_cells,
                "schema_version": "1.0.0",
            },
            issues=issues,
        )
