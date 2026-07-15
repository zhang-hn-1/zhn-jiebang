from __future__ import annotations

from dataclasses import dataclass
from typing import Final

SCHEMA_VERSION: Final[str] = "1.0.0"

TIMESERIES_COLUMNS: Final[list[str]] = [
    "dataset_id", "cell_id", "experiment_id", "source_file",
    "cycle_index", "profile_id", "time_s", "voltage_v", "current_a",
    "temperature_c", "soc", "soh", "charge_capacity_ah",
    "discharge_capacity_ah", "split", "label_source", "quality_flag",
]

CYCLE_COLUMNS: Final[list[str]] = [
    "dataset_id", "cell_id", "cycle_index", "nominal_capacity_ah",
    "reference_capacity_ah", "charge_capacity_ah", "discharge_capacity_ah",
    "soh_capacity", "rul_cycles", "temperature_mean_c", "charge_c_rate",
    "discharge_c_rate", "eol_threshold", "split", "source_file",
    "quality_flag", "reference_capacity_rule",
]

PULSE_COLUMNS: Final[list[str]] = [
    "dataset_id", "cell_id", "pulse_id", "source_file", "mode", "c_rate",
    "soc_start", "soc_end", "pulse_start_s", "pulse_duration_s",
    "rest_duration_s", "current_mean_a", "voltage_before_v",
    "voltage_onset_v", "voltage_end_v", "voltage_relaxed_v", "r0_ohm",
    "quality_flag",
]

@dataclass(frozen=True)
class SchemaCheck:
    table_name: str
    missing_columns: tuple[str, ...]
    extra_columns: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.missing_columns


def expected_columns(table_name: str) -> list[str]:
    table_name = table_name.lower()
    if table_name == "timeseries":
        return TIMESERIES_COLUMNS
    if table_name == "cycles":
        return CYCLE_COLUMNS
    if table_name == "pulses":
        return PULSE_COLUMNS
    raise ValueError(f"Unknown table_name: {table_name}")
