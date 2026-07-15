from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from battery_bench.datasets import WindowConfig, make_soc_feature_table
from battery_bench.models.ml import train_random_forest_soc
from battery_bench.models.physics import CoulombCounter
from scripts.figures.common import resolve_output


def _regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    error = y_pred - y_true
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "mae": float(error.abs().mean()),
        "rmse": float((error.pow(2).mean()) ** 0.5),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "max_abs_error": float(error.abs().max()),
    }


def plot_stanford49(project_root: Path, output_dir: Path) -> list[dict]:
    ts_path = project_root / "data/processed/stanford49/timeseries.csv.gz"
    pulse_path = project_root / "data/processed/stanford49/pulses.csv.gz"
    cc_path = project_root / "data/interim/stanford49/constant_current_1hz.csv.gz"
    for path in [ts_path, pulse_path, cc_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required Stanford file not found: {path}")

    timeseries = pd.read_csv(ts_path)
    pulses = pd.read_csv(pulse_path)
    constant_current = pd.read_csv(cc_path)
    profile = timeseries[timeseries["profile_id"] == 7].copy().sort_values("time_s")
    if profile.empty:
        raise ValueError("Profile 7 is missing. Run full Stanford preprocessing first.")
    profile["time_h"] = profile["time_s"] / 3600.0

    figures: list[dict] = []

    def save(name: str, description: str) -> None:
        plt.tight_layout()
        plt.savefig(output_dir / name, dpi=200)
        plt.close()
        figures.append({"figure_file": name, "dataset_id": "stanford49_lfp_49ah", "description": description})

    plt.figure(figsize=(9, 4.8))
    plt.plot(profile["time_h"], profile["current_a"])
    plt.xlabel("Time (h)")
    plt.ylabel("Current (A)")
    plt.title("Stanford 49Ah Profile 7 Current")
    save("stanford_profile7_current.png", "Profile 7 current time series")

    plt.figure(figsize=(9, 4.8))
    plt.plot(profile["time_h"], profile["voltage_v"])
    plt.xlabel("Time (h)")
    plt.ylabel("Voltage (V)")
    plt.title("Stanford 49Ah Profile 7 Voltage")
    save("stanford_profile7_voltage.png", "Profile 7 voltage time series")

    plt.figure(figsize=(9, 4.8))
    plt.plot(profile["time_h"], profile["soc"])
    plt.xlabel("Time (h)")
    plt.ylabel("SOC")
    plt.title("Stanford 49Ah Profile 7 Reference SOC")
    save("stanford_profile7_soc_truth.png", "Profile 7 reference SOC")

    valid_pulses = pulses.dropna(subset=["soc_start", "soc_end", "r0_ohm"]).copy()
    valid_pulses["soc_mid"] = (valid_pulses["soc_start"] + valid_pulses["soc_end"]) / 2.0

    plt.figure(figsize=(9, 4.8))
    plt.scatter(valid_pulses["soc_mid"], valid_pulses["r0_ohm"], s=12)
    plt.xlabel("SOC")
    plt.ylabel("R0 (ohm)")
    plt.title("Stanford 49Ah GITT Pulse Resistance vs SOC")
    save("stanford_gitt_r0_vs_soc.png", "GITT pulse resistance versus SOC")

    relaxed = valid_pulses.dropna(subset=["voltage_relaxed_v"])
    plt.figure(figsize=(9, 4.8))
    plt.scatter(relaxed["soc_mid"], relaxed["voltage_relaxed_v"], s=12)
    plt.xlabel("SOC")
    plt.ylabel("Relaxed Voltage (V)")
    plt.title("Stanford 49Ah GITT Relaxed Voltage vs SOC")
    save("stanford_gitt_relaxed_voltage_vs_soc.png", "GITT relaxed voltage versus SOC")

    for source_file, rate_label in [("cc_0_08.mat", "C/12"), ("cc_0_17.mat", "C/6")]:
        part = constant_current[constant_current["source_file"] == source_file].copy()
        plt.figure(figsize=(9, 4.8))
        for mode, group in part.groupby("mode"):
            group = group.sort_values("soc_target")
            plt.plot(group["soc_target"], group["voltage_v"], label=mode)
        plt.xlabel("SOC")
        plt.ylabel("Voltage (V)")
        plt.title(f"Stanford 49Ah {rate_label} Constant-Current Voltage Curves")
        plt.legend()
        name = f"stanford_{source_file.replace('.mat', '')}_voltage_vs_soc.png"
        save(name, f"{rate_label} charge and discharge voltage curves")

    counter = CoulombCounter(capacity_ah=49.0)
    physics_prediction = profile[["profile_id", "time_s", "soc"]].copy()
    physics_prediction["prediction"] = counter.run(
        profile["time_s"], profile["current_a"], float(profile["soc"].iloc[0])
    )
    physics_prediction["time_h"] = physics_prediction["time_s"] / 3600.0

    plt.figure(figsize=(9, 4.8))
    plt.plot(physics_prediction["time_h"], physics_prediction["soc"], label="reference")
    plt.plot(physics_prediction["time_h"], physics_prediction["prediction"], label="prediction")
    plt.xlabel("Time (h)")
    plt.ylabel("SOC")
    plt.title("Stanford 49Ah Profile 7 SOC Prediction CoulombCounter")
    plt.legend()
    save("stanford_profile7_soc_prediction_cc.png", "Coulomb-counting baseline on Profile 7")

    feature_table = make_soc_feature_table(
        timeseries[timeseries["profile_id"].notna()].copy(),
        WindowConfig(window_length=120, stride=10),
    )
    rf_result = train_random_forest_soc(feature_table, seed=42)
    rf_prediction = rf_result.predictions.copy().sort_values("time_s")
    rf_prediction["time_h"] = rf_prediction["time_s"] / 3600.0

    plt.figure(figsize=(9, 4.8))
    plt.plot(rf_prediction["time_h"], rf_prediction["soc"], label="reference")
    plt.plot(rf_prediction["time_h"], rf_prediction["prediction"], label="prediction")
    plt.xlabel("Time (h)")
    plt.ylabel("SOC")
    plt.title("Stanford 49Ah Profile 7 SOC Prediction RandomForestRegressor")
    plt.legend()
    save("stanford_profile7_soc_prediction_rf.png", "Random-forest baseline on Profile 7")

    metrics = pd.DataFrame([
        {"model_name": "CoulombCounter", "method_family": "physics", **_regression_metrics(physics_prediction["soc"], physics_prediction["prediction"])},
        {"model_name": "RandomForestRegressor", "method_family": "machine_learning", **rf_result.metrics},
    ])
    metrics.to_csv(output_dir / "soc_run_metrics.csv", index=False)

    plt.figure(figsize=(8, 4.8))
    plt.bar(metrics["model_name"], metrics["rmse"])
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.title("Stanford 49Ah SOC Baseline RMSE Comparison")
    save("soc_baseline_rmse.png", "SOC baseline RMSE comparison")

    return figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stanford 49Ah data and baseline figures")
    parser.add_argument("--project-root", default=PROJECT_ROOT)
    parser.add_argument("--output", default="figures/figure_pack_week2")
    args = parser.parse_args()
    project_root = Path(args.project_root).resolve()
    output = resolve_output(project_root, args.output)
    rows = plot_stanford49(project_root, output)
    pd.DataFrame(rows).to_csv(output / "stanford49_figure_index.csv", index=False)
    print(f"Generated {len(rows)} Stanford figures in {output}")


if __name__ == "__main__":
    main()
