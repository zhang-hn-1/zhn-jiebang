from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import pandas as pd

from .io import sha256_file


def _safe_min(series: pd.Series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.min()) if not values.empty else ""


def _safe_max(series: pd.Series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.max()) if not values.empty else ""


def build_stanford_manifest(project_root: str | Path) -> Path:
    root = Path(project_root)
    processed = root / "data/processed/stanford49"
    ts_path = processed / "timeseries.csv.gz"
    pulse_path = processed / "pulses.csv.gz"
    if not ts_path.exists():
        raise FileNotFoundError(f"Missing {ts_path}")
    ts = pd.read_csv(ts_path)
    pulses = pd.read_csv(pulse_path) if pulse_path.exists() else pd.DataFrame()
    rows: list[dict] = []
    for source_file, group in ts.groupby("source_file", dropna=False):
        experiment = str(group["experiment_id"].dropna().iloc[0]) if group["experiment_id"].notna().any() else "unknown"
        rows.append({
            "dataset_id": "stanford49_lfp_49ah",
            "cell_id": str(group["cell_id"].dropna().iloc[0]) if group["cell_id"].notna().any() else "LG_Chem_LFP_49Ah_01",
            "source_file": source_file,
            "experiment_type": "real_driving" if group["profile_id"].notna().any() else "constant_current",
            "experiment_id": experiment,
            "chemistry": "LFP/graphite",
            "form_factor": "pouch",
            "nominal_capacity_ah": 49.0,
            "reference_capacity_ah": 49.856031516090276,
            "temperature_available": False,
            "soc_available": bool(group["soc"].notna().any()),
            "soh_available": False,
            "aging_available": False,
            "sample_count": int(len(group)),
            "cycle_count": "",
            "time_min_s": _safe_min(group["time_s"]),
            "time_max_s": _safe_max(group["time_s"]),
            "voltage_min_v": _safe_min(group["voltage_v"]),
            "voltage_max_v": _safe_max(group["voltage_v"]),
            "current_min_a": _safe_min(group["current_a"]),
            "current_max_a": _safe_max(group["current_a"]),
            "current_sign": "positive_discharge",
            "label_source": str(group["label_source"].dropna().iloc[0]) if group["label_source"].notna().any() else "",
            "processing_status": "PROCESSED_READY",
            "quality_notes": "single cell; no temperature; no long-term aging SOH",
        })
    if not pulses.empty:
        for source_file, group in pulses.groupby("source_file", dropna=False):
            rows.append({
                "dataset_id": "stanford49_lfp_49ah",
                "cell_id": str(group["cell_id"].dropna().iloc[0]) if group["cell_id"].notna().any() else "LG_Chem_LFP_49Ah_01",
                "source_file": source_file,
                "experiment_type": "gitt",
                "experiment_id": f"gitt_{source_file}",
                "chemistry": "LFP/graphite",
                "form_factor": "pouch",
                "nominal_capacity_ah": 49.0,
                "reference_capacity_ah": 49.856031516090276,
                "temperature_available": False,
                "soc_available": True,
                "soh_available": False,
                "aging_available": False,
                "sample_count": int(len(group)),
                "cycle_count": "",
                "time_min_s": _safe_min(group["pulse_start_s"]),
                "time_max_s": _safe_max(group["pulse_start_s"]),
                "voltage_min_v": min(_safe_min(group["voltage_before_v"]), _safe_min(group["voltage_end_v"])),
                "voltage_max_v": max(_safe_max(group["voltage_before_v"]), _safe_max(group["voltage_end_v"])),
                "current_min_a": _safe_min(group["current_mean_a"]),
                "current_max_a": _safe_max(group["current_mean_a"]),
                "current_sign": "positive_discharge",
                "label_source": "provided_soc_vector_and_pulse_extraction",
                "processing_status": "PROCESSED_READY",
                "quality_notes": "R0 is apparent first-sample pulse resistance",
            })
    out = root / "manifests/stanford49_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    return out


def build_snl_manifest(project_root: str | Path) -> Path:
    root = Path(project_root)
    processed = root / "data/processed/snl"
    ts_path = processed / "timeseries.csv.gz"
    cycles_path = processed / "cycles.csv.gz"
    if not cycles_path.exists():
        raise FileNotFoundError(f"Missing {cycles_path}")
    cycles = pd.read_csv(cycles_path)
    ts = pd.read_csv(ts_path) if ts_path.exists() else pd.DataFrame()
    rows: list[dict] = []
    for cell_id, group in cycles.groupby("cell_id", dropna=False):
        ts_group = ts[ts["cell_id"] == cell_id] if not ts.empty else pd.DataFrame()
        source_cycle = str(group["source_file"].dropna().iloc[0]) if group["source_file"].notna().any() else ""
        ts_sources = ";".join(sorted(ts_group["source_file"].dropna().astype(str).unique())) if not ts_group.empty else ""
        final_soh_values = pd.to_numeric(group["soh_capacity"], errors="coerce").dropna()
        rows.append({
            "dataset_id": "snl_lfp",
            "cell_id": cell_id,
            "cathode_material": "LFP",
            "form_factor": "18650",
            "cycle_data_file": source_cycle,
            "timeseries_file": ts_sources,
            "valid_cycle_count": int(group["soh_capacity"].notna().sum()),
            "excluded_cycle_count": int((group["quality_flag"].fillna("ok") != "ok").sum()),
            "imputed_cycle_count": int(group["quality_flag"].fillna("").str.contains("imput", case=False).sum()),
            "temperature_min_c": _safe_min(ts_group["temperature_c"]) if not ts_group.empty else _safe_min(group["temperature_mean_c"]),
            "temperature_max_c": _safe_max(ts_group["temperature_c"]) if not ts_group.empty else _safe_max(group["temperature_mean_c"]),
            "reference_capacity_ah": _safe_max(group["reference_capacity_ah"]),
            "eol_threshold": _safe_max(group["eol_threshold"]),
            "eol_reached": bool(group["rul_cycles"].notna().any()),
            "final_soh": float(final_soh_values.iloc[-1]) if not final_soh_values.empty else "",
            "split": str(group["split"].dropna().iloc[0]) if group["split"].notna().any() else "unassigned",
            "batteryml_compatible": True,
            "processing_status": "PROCESSED_READY",
            "quality_notes": "review quality_flag before modeling",
        })
    out = root / "manifests/snl_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    return out


def build_master_manifest(project_root: str | Path) -> Path:
    root = Path(project_root)
    now = datetime.now(timezone.utc).isoformat()
    rows: list[dict] = []
    st49_ts = root / "data/processed/stanford49/timeseries.csv.gz"
    st49_pulses = root / "data/processed/stanford49/pulses.csv.gz"
    rows.append({
        "dataset_id": "stanford49_lfp_49ah",
        "dataset_version": "one_click_v1",
        "owner": "Dr.Zhang",
        "task_role": "medium_capacity_ev_real_driving_gitt_validation",
        "chemistry": "LFP",
        "form_factor": "pouch",
        "cell_count": 1 if st49_ts.exists() else 0,
        "has_timeseries": st49_ts.exists(),
        "has_cycle_data": False,
        "has_soc": st49_ts.exists(),
        "has_soh": False,
        "has_rul": False,
        "has_temperature": False,
        "has_dynamic_profile": st49_ts.exists(),
        "has_aging": False,
        "raw_path": "datasets_put_here/stanford49",
        "processed_path": "data/processed/stanford49",
        "reader_script": "scripts/readers/read_stanford49_sample.py",
        "manifest_path": "manifests/stanford49_manifest.csv",
        "status": "BASELINE_READY" if st49_ts.exists() and st49_pulses.exists() else "NOT_RECEIVED",
        "blocking_issue": "",
        "last_validated_at": now,
        "schema_version": "1.0.0",
    })
    snl_cycles = root / "data/processed/snl/cycles.csv.gz"
    snl_ts = root / "data/processed/snl/timeseries.csv.gz"
    snl_cell_count = 0
    if snl_cycles.exists():
        try:
            snl_cell_count = int(pd.read_csv(snl_cycles, usecols=["cell_id"])["cell_id"].nunique())
        except Exception:
            snl_cell_count = 0
    rows.append({
        "dataset_id": "snl_lfp",
        "dataset_version": "local_battery_archive_v1",
        "owner": "Dr.Zhang",
        "task_role": "degradation_benchmark_and_generalization",
        "chemistry": "LFP",
        "form_factor": "18650",
        "cell_count": snl_cell_count,
        "has_timeseries": snl_ts.exists(),
        "has_cycle_data": snl_cycles.exists(),
        "has_soc": False,
        "has_soh": snl_cycles.exists(),
        "has_rul": snl_cycles.exists(),
        "has_temperature": snl_ts.exists(),
        "has_dynamic_profile": False,
        "has_aging": snl_cycles.exists(),
        "raw_path": "datasets_put_here/snl or data/raw/snl",
        "processed_path": "data/processed/snl",
        "reader_script": "scripts/readers/read_snl_sample.py",
        "manifest_path": "manifests/snl_manifest.csv",
        "status": "PROCESSED_READY" if snl_cycles.exists() else "BLOCKED",
        "blocking_issue": "" if snl_cycles.exists() else "Place paired SNL LFP CSV files in datasets_put_here/snl",
        "last_validated_at": now,
        "schema_version": "1.0.0",
    })
    out = root / "manifests/dataset_manifest_master.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    return out


def write_source_info(path: str | Path, source_file: str | Path) -> None:
    source_file = Path(source_file)
    payload = {
        "source_file": str(source_file),
        "sha256": sha256_file(source_file),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
