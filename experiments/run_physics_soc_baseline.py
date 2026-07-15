from __future__ import annotations

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "experiments" else Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from pathlib import Path
import pandas as pd

from battery_bench.models.physics import CoulombCounter
from battery_bench.evaluation import regression_metrics
from battery_bench.registry import append_result, new_run_id


def main():
    parser = argparse.ArgumentParser(description="Coulomb-counting SOC baseline")
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--capacity-ah", type=float, default=49.0)
    parser.add_argument("--owner", default="Dr.Zhang")
    args = parser.parse_args()
    root = Path(args.project_root)
    frame = pd.read_csv(root / "data/processed/stanford49/timeseries.csv.gz")
    frame = frame[(frame["profile_id"].notna()) & (frame["split"] == "test")].copy()
    if frame.empty:
        raise ValueError("No test-profile rows found. Re-run full preprocessing without --sample-rows before executing this baseline.")
    outputs = []
    counter = CoulombCounter(args.capacity_ah)
    for profile_id, group in frame.groupby("profile_id"):
        group = group.sort_values("time_s").copy()
        pred = counter.run(group["time_s"], group["current_a"], float(group["soc"].iloc[0]))
        group["prediction"] = pred
        outputs.append(group[["profile_id", "time_s", "soc", "prediction"]])
    pred = pd.concat(outputs, ignore_index=True)
    metrics = regression_metrics(pred["soc"], pred["prediction"])
    run_id = new_run_id("SOC_ST49_CC")
    run_dir = root / "results/runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(run_dir / "predictions.csv", index=False)
    append_result(root / "results/results_registry.csv", {
        "run_id": run_id, "dataset_id": "stanford49_lfp_49ah", "dataset_version": "prepared_1hz_v1",
        "task": "soc", "method_family": "physics", "model_name": "CoulombCounter",
        "input_features": ["current_a", "time_s", "initial_soc"], "target": "soc",
        "split_name": "fixed_profile_split", "test_partition": "profile_7", **metrics,
        "owner": args.owner, "prediction_path": (run_dir / "predictions.csv").relative_to(root).as_posix(), "status": "completed",
        "notes": f"capacity_ah={args.capacity_ah}",
    })
    print(run_id, metrics)

if __name__ == "__main__":
    main()
