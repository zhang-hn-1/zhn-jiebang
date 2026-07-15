from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "experiments" else Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from battery_bench.readers import SNLReader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw/snl")
    parser.add_argument("--output-dir", default="data/interim/snl/sample")
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--chemistry", default="LFP")
    args = parser.parse_args()
    bundle = SNLReader(args.data_dir, chemistry=args.chemistry).read(sample_rows=args.rows)
    paths = bundle.save(args.output_dir)
    print(bundle.metadata)
    print(paths)
    if bundle.issues:
        print("issues:", bundle.issues)

if __name__ == "__main__":
    main()
