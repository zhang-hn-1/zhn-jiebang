from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.figures.common import resolve_output


def plot_snl(project_root: Path, output_dir: Path) -> list[dict]:
    cycles_path = project_root / "data/processed/snl/cycles.csv.gz"
    if not cycles_path.exists():
        print(f"SNL cycles file not found, skipping SNL figures: {cycles_path}")
        return []

    cycles = pd.read_csv(cycles_path)
    required = {"cell_id", "cycle_index", "discharge_capacity_ah", "soh_capacity", "rul_cycles"}
    missing = sorted(required.difference(cycles.columns))
    if missing:
        raise ValueError(f"SNL cycles table is missing required columns: {missing}")

    rows: list[dict] = []

    def save(name: str, description: str) -> None:
        plt.tight_layout()
        plt.savefig(output_dir / name, dpi=200)
        plt.close()
        rows.append({"figure_file": name, "dataset_id": "snl_lfp", "description": description})

    plt.figure(figsize=(9, 5.2))
    for cell_id, group in cycles.groupby("cell_id"):
        group = group.sort_values("cycle_index")
        plt.plot(group["cycle_index"], group["discharge_capacity_ah"], label=str(cell_id))
    plt.xlabel("Cycle Index")
    plt.ylabel("Discharge Capacity (Ah)")
    plt.title("SNL LFP Capacity Degradation Curves")
    if cycles["cell_id"].nunique() <= 12:
        plt.legend(fontsize=7)
    save("snl_capacity_degradation.png", "SNL capacity degradation by cell")

    plt.figure(figsize=(9, 5.2))
    for cell_id, group in cycles.groupby("cell_id"):
        group = group.sort_values("cycle_index")
        plt.plot(group["cycle_index"], group["soh_capacity"], label=str(cell_id))
    plt.axhline(0.8, linestyle="--")
    plt.xlabel("Cycle Index")
    plt.ylabel("Capacity SOH")
    plt.title("SNL LFP SOH Degradation Curves")
    if cycles["cell_id"].nunique() <= 12:
        plt.legend(fontsize=7)
    save("snl_soh_degradation.png", "SNL SOH degradation by cell")

    final_soh = cycles.sort_values("cycle_index").groupby("cell_id", as_index=False).tail(1)
    plt.figure(figsize=(8, 4.8))
    plt.hist(final_soh["soh_capacity"].dropna(), bins=min(20, max(5, len(final_soh))))
    plt.xlabel("Final SOH")
    plt.ylabel("Cell Count")
    plt.title("SNL LFP Final SOH Distribution")
    save("snl_final_soh_distribution.png", "Distribution of final observed SOH")

    eol = cycles.dropna(subset=["rul_cycles"]).groupby("cell_id", as_index=False)["cycle_index"].max()
    if not eol.empty:
        plt.figure(figsize=(8, 4.8))
        plt.hist(eol["cycle_index"], bins=min(20, max(5, len(eol))))
        plt.xlabel("EOL Cycle")
        plt.ylabel("Cell Count")
        plt.title("SNL LFP End-of-Life Cycle Distribution")
        save("snl_eol_cycle_distribution.png", "Distribution of EOL cycle indices")

    if "temperature_mean_c" in cycles.columns and cycles["temperature_mean_c"].notna().any():
        plt.figure(figsize=(8, 4.8))
        plt.scatter(cycles["temperature_mean_c"], cycles["soh_capacity"], s=10)
        plt.xlabel("Mean Temperature (°C)")
        plt.ylabel("Capacity SOH")
        plt.title("SNL LFP SOH vs Temperature")
        save("snl_soh_vs_temperature.png", "SOH versus mean cycle temperature")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SNL degradation figures")
    parser.add_argument("--project-root", default=PROJECT_ROOT)
    parser.add_argument("--output", default="figures/figure_pack_week2")
    args = parser.parse_args()
    project_root = Path(args.project_root).resolve()
    output = resolve_output(project_root, args.output)
    rows = plot_snl(project_root, output)
    pd.DataFrame(rows).to_csv(output / "snl_figure_index.csv", index=False)
    print(f"Generated {len(rows)} SNL figures in {output}")


if __name__ == "__main__":
    main()
