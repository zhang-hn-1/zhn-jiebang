from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="results/results_registry.csv")
    parser.add_argument("--output", default="figures/figure_pack_week2")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    registry_path = Path(args.registry)
    if not registry_path.is_absolute():
        registry_path = root / registry_path
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    output.mkdir(parents=True, exist_ok=True)
    registry = pd.read_csv(registry_path)
    completed = registry[registry["status"] == "completed"].copy()
    figure_index = []
    for task in ["soc", "soh"]:
        part = completed[completed["task"] == task].dropna(subset=["rmse"])
        if part.empty:
            continue
        values = part.groupby(["method_family", "model_name"], as_index=False)["rmse"].min()
        labels = values["method_family"] + ": " + values["model_name"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(labels, values["rmse"])
        ax.set_ylabel("RMSE")
        ax.set_title(f"{task.upper()} baseline comparison")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        filename = f"{task}_baseline_rmse.png"
        fig.savefig(output / filename, dpi=200)
        plt.close(fig)
        figure_index.append({"figure_file": filename, "task": task, "source": str(registry_path), "generation_script": "plot_all_baselines.py"})
    pd.DataFrame(figure_index).to_csv(output / "figure_index.csv", index=False)
    print(f"Generated {len(figure_index)} figures in {output}")

if __name__ == "__main__":
    main()
