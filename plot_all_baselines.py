#!/usr/bin/env python3
"""Plot all completed baseline runs registered in results_registry.csv."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def expand_metrics(registry: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for _, row in registry.iterrows():
        base = row.to_dict()
        metric_name = str(row.get("primary_metric_name", "")).strip()
        metric_value = pd.to_numeric(row.get("primary_metric_value"), errors="coerce")
        if metric_name and pd.notna(metric_value):
            records.append({**base, "metric_name": metric_name, "metric_value": float(metric_value)})
        raw_json = row.get("metrics_json", "")
        if isinstance(raw_json, str) and raw_json.strip():
            try:
                metrics = json.loads(raw_json)
            except json.JSONDecodeError:
                metrics = {}
            for name, value in metrics.items():
                numeric = pd.to_numeric(value, errors="coerce")
                if pd.notna(numeric) and str(name) != metric_name:
                    records.append({**base, "metric_name": str(name), "metric_value": float(numeric)})
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=Path("results_registry.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("figure_pack_week2"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(args.registry)
    if "status" in registry:
        registry = registry[registry["status"].astype(str).str.lower().isin({"completed", "success", "done"})]
    long = expand_metrics(registry)
    if long.empty:
        (args.output_dir / "NO_BASELINE_RESULTS_YET.txt").write_text(
            "results_registry.csv contains no completed runs with numeric metrics.\n",
            encoding="utf-8",
        )
        print("No completed baseline metrics found.")
        return

    for (task, metric), group in long.groupby(["task", "metric_name"], dropna=False):
        plot_data = group.copy()
        plot_data["label"] = plot_data["dataset"].astype(str) + " | " + plot_data["model"].astype(str)
        plot_data = plot_data.sort_values("metric_value")
        plt.figure(figsize=(10, max(4, 0.45 * len(plot_data))))
        plt.barh(plot_data["label"], plot_data["metric_value"])
        plt.xlabel(str(metric))
        plt.ylabel("Dataset | Model")
        plt.title(f"{task}: {metric}")
        plt.tight_layout()
        output = args.output_dir / f"{safe_name(str(task))}__{safe_name(str(metric))}.png"
        plt.savefig(output, dpi=180)
        plt.close()
        print(output)


if __name__ == "__main__":
    main()
