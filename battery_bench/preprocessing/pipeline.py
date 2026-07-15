from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd

from battery_bench.readers import Stanford49Reader, SNLReader
from battery_bench.io import sha256_file


def _assign_cell_splits(cycles: pd.DataFrame, train_fraction: float = 0.7, val_fraction: float = 0.15) -> pd.DataFrame:
    if cycles.empty:
        return cycles
    frame = cycles.copy()
    cells = sorted(frame["cell_id"].dropna().unique())
    n = len(cells)
    n_train = max(1, int(n * train_fraction)) if n else 0
    n_val = max(1, int(n * val_fraction)) if n >= 3 else 0
    train_cells = set(cells[:n_train])
    val_cells = set(cells[n_train:n_train+n_val])
    frame["split"] = frame["cell_id"].map(lambda x: "train" if x in train_cells else ("validation" if x in val_cells else "test"))
    return frame


def preprocess_dataset(dataset: str, source_dir: str | Path, output_dir: str | Path, sample_rows: int | None = None):
    dataset = dataset.lower()
    if dataset in {"stanford49", "stanford", "stanford49_lfp_49ah"}:
        reader = Stanford49Reader(source_dir)
    elif dataset in {"snl", "snl_lfp"}:
        reader = SNLReader(source_dir)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    bundle = reader.read(sample_rows=sample_rows)
    if dataset.startswith("snl") and not bundle.cycles.empty:
        bundle.cycles = _assign_cell_splits(bundle.cycles)
        if not bundle.timeseries.empty:
            split_map = bundle.cycles.groupby("cell_id")["split"].first().to_dict()
            bundle.timeseries["split"] = bundle.timeseries["cell_id"].map(split_map).fillna("unassigned")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale tables before saving. This prevents a previous full run from
    # leaving old cycles/pulses files behind when a later dataset has no such table.
    for table_name in ("timeseries", "cycles", "pulses"):
        stale = output_dir / f"{table_name}.csv.gz"
        if stale.exists():
            stale.unlink()
    paths = bundle.save(output_dir)
    checks = bundle.validate()
    run_report = {
        "dataset_id": bundle.dataset_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(Path(source_dir).resolve()),
        "output_dir": str(output_dir.resolve()),
        "sample_rows": sample_rows,
        "row_counts": {
            "timeseries": len(bundle.timeseries),
            "cycles": len(bundle.cycles),
            "pulses": len(bundle.pulses),
        },
        "schema_checks": {
            name: {"valid": check.valid, "missing": list(check.missing_columns), "extra": list(check.extra_columns)}
            for name, check in checks.items()
        },
        "outputs": paths,
    }
    for key, path in paths.items():
        if key in {"timeseries", "cycles", "pulses"}:
            run_report.setdefault("sha256", {})[key] = sha256_file(path)
    (output_dir / "preprocessing_report.json").write_text(json.dumps(run_report, ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle, run_report
