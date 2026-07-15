from __future__ import annotations

import argparse
from pathlib import Path
from battery_bench.preprocessing import preprocess_dataset


def main():
    parser = argparse.ArgumentParser(description="Unified Stanford49/SNL preprocessing pipeline")
    parser.add_argument("--dataset", choices=["stanford49", "snl", "all"], required=True)
    parser.add_argument("--project-root", default=Path(__file__).resolve().parent)
    parser.add_argument("--sample-rows", type=int, default=None)
    args = parser.parse_args()
    root = Path(args.project_root)
    targets = ["stanford49", "snl"] if args.dataset == "all" else [args.dataset]
    for dataset in targets:
        source = root / "data" / ("interim" if dataset == "stanford49" else "raw") / dataset
        if dataset == "stanford49" and not (source / "real_world_1hz.csv.gz").exists():
            source = root / "data" / "raw" / dataset
        output = root / "data" / "processed" / dataset
        print(f"[{dataset}] source={source} output={output}")
        try:
            _, report = preprocess_dataset(dataset, source, output, sample_rows=args.sample_rows)
            print(report["row_counts"])
        except FileNotFoundError as exc:
            print(f"[{dataset}] BLOCKED: {exc}")
            if args.dataset != "all":
                raise

if __name__ == "__main__":
    main()
