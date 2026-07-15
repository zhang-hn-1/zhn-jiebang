from __future__ import annotations

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "experiments" else Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from pathlib import Path
from time import perf_counter
import json
import joblib
import pandas as pd

from battery_bench.datasets import WindowConfig, make_soc_feature_table
from battery_bench.models.ml import train_random_forest_soc
from battery_bench.registry import append_result, new_run_id


def main():
    parser = argparse.ArgumentParser(description="Random-forest SOC baseline")
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--owner", default="Dr.Zhang")
    args = parser.parse_args()
    root = Path(args.project_root)
    ts_path = root / "data/processed/stanford49/timeseries.csv.gz"
    frame = pd.read_csv(ts_path, nrows=args.max_rows)
    frame = frame[frame["profile_id"].notna()].copy()
    cfg = WindowConfig(window_length=args.window, stride=args.stride)
    start = perf_counter()
    features = make_soc_feature_table(frame, cfg)
    result = train_random_forest_soc(features, seed=args.seed)
    runtime = perf_counter() - start
    run_id = new_run_id("SOC_ST49_RF")
    run_dir = root / "results/runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(run_dir / "predictions.csv", index=False)
    joblib.dump(result.model, run_dir / "model.joblib", compress=3)
    (run_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    append_result(root / "results/results_registry.csv", {
        "run_id": run_id, "dataset_id": "stanford49_lfp_49ah", "dataset_version": "prepared_1hz_v1",
        "task": "soc", "method_family": "machine_learning", "model_name": "RandomForestRegressor",
        "input_features": result.feature_columns, "target": "soc", "window_length": args.window,
        "split_name": "fixed_profile_split", "train_partition": "profiles_1_5", "validation_partition": "profile_6",
        "test_partition": "profile_7", "random_seed": args.seed, **result.metrics,
        "training_runtime_s": runtime, "owner": args.owner,
        "prediction_path": (run_dir / "predictions.csv").relative_to(root).as_posix(),
        "checkpoint_path": (run_dir / "model.joblib").relative_to(root).as_posix(), "status": "completed",
    })
    print(run_id, result.metrics)

if __name__ == "__main__":
    main()
