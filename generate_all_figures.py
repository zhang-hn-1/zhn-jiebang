from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.figures.plot_stanford49 import plot_stanford49
from scripts.figures.plot_snl import plot_snl
from scripts.figures.plot_baselines import plot_registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all available data and baseline figures")
    parser.add_argument("--project-root", default=PROJECT_ROOT)
    parser.add_argument("--output", default="figures/figure_pack_week2")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    output.mkdir(parents=True, exist_ok=True)

    index_rows: list[dict] = []
    index_rows.extend(plot_stanford49(root, output))
    index_rows.extend(plot_snl(root, output))
    index_rows.extend(plot_registry(root / "results/results_registry.csv", output))

    index = pd.DataFrame(index_rows)
    index["generation_script"] = "generate_all_figures.py"
    index.to_csv(output / "figure_index.csv", index=False)
    print(f"Generated {len(index_rows)} figures in {output}")


if __name__ == "__main__":
    main()
