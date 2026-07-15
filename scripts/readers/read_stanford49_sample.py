from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "experiments" else Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pathlib import Path
import argparse
from battery_bench.readers import Stanford49Reader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/interim/stanford49")
    parser.add_argument("--output-dir", default="data/interim/stanford49/sample")
    parser.add_argument("--rows", type=int, default=1000)
    args = parser.parse_args()
    bundle = Stanford49Reader(args.data_dir).read(sample_rows=args.rows)
    paths = bundle.save(args.output_dir)
    print(bundle.metadata)
    print(paths)

if __name__ == "__main__":
    main()
