from __future__ import annotations

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
from time import perf_counter
import joblib
import pandas as pd

from battery_bench.models.ml import train_random_forest_soh
from battery_bench.registry import append_result, new_run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="SNL LFP random-forest SOH baseline")
    parser.add_argument("--project-root", default=PROJECT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--owner", default="Dr.Zhang")
    args = parser.parse_args()
    root = Path(args.project_root)
    path = root / "data/processed/snl/cycles.csv.gz"
    if not path.exists():
        raise FileNotFoundError(
            "SNL processed cycles are missing. Put paired SNL LFP CSV files under "
            "datasets_put_here/snl and run one_click.py."
        )
    cycles = pd.read_csv(path)
    if cycles["cell_id"].nunique() < 2:
        raise ValueError("At least two SNL LFP cells are required for cell-level train/test evaluation.")
    start = perf_counter()
    result = train_random_forest_soh(cycles, seed=args.seed)
    runtime = perf_counter() - start

    run_id = new_run_id("SOH_SNL_RF")
    run_dir = root / "results/runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = run_dir / "predictions.csv"
    checkpoint_path = run_dir / "model.joblib"
    result.predictions.to_csv(prediction_path, index=False)
    joblib.dump(result.model, checkpoint_path, compress=3)
    (run_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")

    append_result(root / "results/results_registry.csv", {
        "run_id": run_id,
        "dataset_id": "snl_lfp",
        "dataset_version": "local_battery_archive_v1",
        "task": "soh",
        "method_family": "machine_learning",
        "model_name": "RandomForestRegressor",
        "input_features": result.feature_columns,
        "target": "soh_capacity",
        "split_name": "cell_level_holdout",
        "train_partition": "split=train cells",
        "validation_partition": "split=validation cells",
        "test_partition": "split=test cells",
        "random_seed": args.seed,
        **result.metrics,
        "training_runtime_s": runtime,
        "owner": args.owner,
        "checkpoint_path": str(checkpoint_path.relative_to(root)),
        "prediction_path": str(prediction_path.relative_to(root)),
        "status": "completed",
        "notes": "SOH reference capacity is median of first five valid discharge-capacity cycles.",
    })
    print(run_id, result.metrics)


if __name__ == "__main__":
    main()
