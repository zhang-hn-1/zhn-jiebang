from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import os
import tempfile
import uuid

REGISTRY_COLUMNS = [
    "run_id", "run_timestamp_utc", "dataset_id", "dataset_version", "task",
    "method_family", "model_name", "input_features", "target", "window_length",
    "split_name", "train_partition", "validation_partition", "test_partition",
    "random_seed", "mae", "rmse", "r2", "max_abs_error",
    "training_runtime_s", "inference_runtime_ms", "owner", "git_commit",
    "config_path", "checkpoint_path", "prediction_path", "figure_path",
    "status", "notes",
]

def new_run_id(prefix: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{timestamp}_{uuid.uuid4().hex[:6]}"


def append_result(registry_path: str | Path, record: dict) -> dict:
    path = Path(registry_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = {column: record.get(column, "") for column in REGISTRY_COLUMNS}
    normalized["run_id"] = normalized["run_id"] or new_run_id(str(normalized.get("task") or "run"))
    normalized["run_timestamp_utc"] = normalized["run_timestamp_utc"] or datetime.now(timezone.utc).isoformat()
    normalized["input_features"] = json.dumps(normalized["input_features"], ensure_ascii=False) if isinstance(normalized["input_features"], (list, tuple, dict)) else normalized["input_features"]
    existing = []
    if path.exists() and path.stat().st_size:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            existing = list(csv.DictReader(handle))
    existing.append(normalized)
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem, suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REGISTRY_COLUMNS)
            writer.writeheader()
            writer.writerows(existing)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return normalized
