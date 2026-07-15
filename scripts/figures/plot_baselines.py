from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def plot_registry(registry_path: Path, output_dir: Path) -> list[dict]:
    if not registry_path.exists():
        print(f"Registry not found, skipping registry figures: {registry_path}")
        return []
    registry = pd.read_csv(registry_path)
    if registry.empty or "status" not in registry.columns:
        print("Registry contains no completed experiment rows.")
        return []
    completed = registry[registry["status"] == "completed"].copy()
    rows: list[dict] = []
    for task in ["soc", "soh"]:
        part = completed[completed["task"] == task].dropna(subset=["rmse"])
        if part.empty:
            continue
        values = part.groupby(["method_family", "model_name"], as_index=False)["rmse"].min()
        labels = values["method_family"].astype(str) + ": " + values["model_name"].astype(str)
        plt.figure(figsize=(8, 4.8))
        plt.bar(labels, values["rmse"])
        plt.ylabel("RMSE")
        plt.title(f"{task.upper()} Baseline Comparison from Registry")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        name = f"registry_{task}_baseline_rmse.png"
        plt.savefig(output_dir / name, dpi=200)
        plt.close()
        rows.append({"figure_file": name, "dataset_id": "registry", "description": f"{task.upper()} registry RMSE comparison"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot baseline results from results_registry.csv")
    parser.add_argument("--project-root", default=PROJECT_ROOT)
    parser.add_argument("--registry", default="results/results_registry.csv")
    parser.add_argument("--output", default="figures/figure_pack_week2")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    registry = Path(args.registry)
    if not registry.is_absolute():
        registry = root / registry
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    output.mkdir(parents=True, exist_ok=True)
    rows = plot_registry(registry, output)
    pd.DataFrame(rows).to_csv(output / "registry_figure_index.csv", index=False)
    print(f"Generated {len(rows)} registry figures in {output}")


if __name__ == "__main__":
    main()
