from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

from .base import BaseReader
from battery_bench.io import DatasetBundle, align_schema

class Stanford49Reader(BaseReader):
    """Read the prepared Stanford 49 Ah tables and map them to the unified schema."""

    dataset_id = "stanford49_lfp_49ah"

    def _find(self, candidates: list[str]) -> Path | None:
        for name in candidates:
            path = self.data_dir / name
            if path.exists():
                return path
        return None

    def read(self, sample_rows: int | None = None) -> DatasetBundle:
        real_path = self._find(["real_world_1hz.csv.gz", "timeseries.csv.gz"])
        cc_path = self._find(["constant_current_1hz.csv.gz", "constant_current.csv.gz"])
        pulse_path = self._find(["gitt_main_pulses.csv", "pulses.csv.gz", "pulses.csv"])
        config_path = self._find(["dataset_config.json", "metadata.json"])
        if real_path is None:
            raise FileNotFoundError(f"Stanford real-driving table not found under {self.data_dir}")

        raw = pd.read_csv(real_path, nrows=sample_rows)
        timeseries = pd.DataFrame({
            "dataset_id": self.dataset_id,
            "cell_id": raw.get("cell_id", "LG_Chem_LFP_49Ah_01"),
            "experiment_id": raw.get("experiment", "real_driving").astype(str) + "_profile_" + raw["profile_id"].astype(str),
            "source_file": raw["source_file"],
            "cycle_index": pd.NA,
            "profile_id": raw["profile_id"],
            "time_s": raw["time_s"],
            "voltage_v": raw["voltage_v"],
            "current_a": raw["current_a"],
            "temperature_c": pd.NA,
            "soc": raw["soc_target"],
            "soh": pd.NA,
            "charge_capacity_ah": pd.NA,
            "discharge_capacity_ah": pd.NA,
            "split": raw.get("split", "unspecified"),
            "label_source": raw.get("label_quality", "coulomb_counting_qref"),
            "quality_flag": "ok",
        })

        if cc_path is not None:
            cc = pd.read_csv(cc_path, nrows=sample_rows)
            cc_ts = pd.DataFrame({
                "dataset_id": self.dataset_id,
                "cell_id": cc.get("cell_id", "LG_Chem_LFP_49Ah_01"),
                "experiment_id": "constant_current_" + cc["mode"].astype(str) + "_" + cc["c_rate"].round(4).astype(str),
                "source_file": cc["source_file"],
                "cycle_index": pd.NA,
                "profile_id": pd.NA,
                "time_s": cc["time_s"],
                "voltage_v": cc["voltage_v"],
                "current_a": cc["current_a"],
                "temperature_c": pd.NA,
                "soc": cc["soc_target"],
                "soh": pd.NA,
                "charge_capacity_ah": pd.NA,
                "discharge_capacity_ah": pd.NA,
                "split": "characterization",
                "label_source": cc.get("label_quality", "measured_run_capacity"),
                "quality_flag": "ok",
            })
            timeseries = pd.concat([timeseries, cc_ts], ignore_index=True)

        pulses = pd.DataFrame()
        if pulse_path is not None:
            p = pd.read_csv(pulse_path, nrows=sample_rows)
            pulses = pd.DataFrame({
                "dataset_id": self.dataset_id,
                "cell_id": p.get("cell_id", "LG_Chem_LFP_49Ah_01"),
                "pulse_id": p["pulse_id"],
                "source_file": p["source_file"],
                "mode": p["mode"],
                "c_rate": p["c_rate"],
                "soc_start": p["soc_start"],
                "soc_end": p["soc_end"],
                "pulse_start_s": p["pulse_start_s"],
                "pulse_duration_s": p["pulse_duration_s"],
                "rest_duration_s": p["rest_duration_s"],
                "current_mean_a": p["current_mean_a"],
                "voltage_before_v": p["voltage_before_v"],
                "voltage_onset_v": p["voltage_onset_v"],
                "voltage_end_v": p["voltage_end_pulse_v"],
                "voltage_relaxed_v": p["voltage_after_rest_v"],
                "r0_ohm": p["apparent_r0_ohm"],
                "quality_flag": p.get("pulse_class", "ok"),
            })

        metadata = {}
        if config_path is not None:
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
        metadata.update({
            "dataset_id": self.dataset_id,
            "schema_version": "1.0.0",
            "supported_tasks": ["soc", "ecm_identification", "gitt_analysis"],
            "limitations": ["single_cell", "no_temperature_channel", "no_long_term_aging_soh"],
        })
        issues = [
            {"severity": "info", "code": "NO_TEMPERATURE", "message": "Temperature is unavailable."},
            {"severity": "info", "code": "NO_AGING", "message": "Long-term SOH labels are unavailable."},
        ]
        return DatasetBundle(
            dataset_id=self.dataset_id,
            timeseries=align_schema(timeseries, "timeseries"),
            cycles=align_schema(pd.DataFrame(), "cycles"),
            pulses=align_schema(pulses, "pulses"),
            metadata=metadata,
            issues=issues,
        )
