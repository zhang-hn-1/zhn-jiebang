from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "experiments" else Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from pathlib import Path
import pandas as pd
from battery_bench.schema import expected_columns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", required=True)
    args = parser.parse_args()
    base = Path(args.processed_dir)
    failed = False
    for table in ["timeseries", "cycles", "pulses"]:
        path = base / f"{table}.csv.gz"
        if not path.exists():
            print(f"{table}: absent")
            continue
        columns = list(pd.read_csv(path, nrows=0).columns)
        missing = [c for c in expected_columns(table) if c not in columns]
        print(f"{table}: rows={sum(1 for _ in pd.read_csv(path, chunksize=100000))} chunks, missing={missing}")
        failed |= bool(missing)
    raise SystemExit(1 if failed else 0)

if __name__ == "__main__":
    main()
