#!/usr/bin/env python3
"""One-command data staging, preprocessing, baselines, manifests, and figures.

Default behavior:
1. Use the bundled Stanford 49 Ah raw ZIP and prepared tables.
2. Import any SNL ZIP/CSV files placed under datasets_put_here/snl.
3. Build unified processed tables.
4. Run available physics/ML baselines.
5. Update manifests, result registry, and figures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_command(args: list[str], required: bool = True) -> bool:
    print("\n$", " ".join(str(x) for x in args))
    completed = subprocess.run(args, cwd=ROOT)
    if completed.returncode != 0 and required:
        raise SystemExit(completed.returncode)
    return completed.returncode == 0


def non_readme_entries(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return [p for p in path.iterdir() if p.name.lower() not in {"readme.md", "readme_cn.md", ".gitkeep"}]


def stage_stanford(force: bool = False) -> bool:
    inbox = ROOT / "datasets_put_here/stanford49"
    interim = ROOT / "data/interim/stanford49"
    sources = non_readme_entries(inbox)
    zip_sources = sorted([p for p in sources if p.is_file() and p.suffix.lower() == ".zip"])
    dir_sources = sorted([p for p in sources if p.is_dir()])
    source = zip_sources[0] if zip_sources else (dir_sources[0] if dir_sources else None)
    prepared_file = interim / "real_world_1hz.csv.gz"
    marker = interim / "source_info.json"

    if source is None:
        if prepared_file.exists():
            print("[Stanford49] No inbox source found; using bundled prepared data.")
            return True
        print("[Stanford49] Missing source. Put the raw ZIP in datasets_put_here/stanford49/.")
        return False

    source_hash = sha256(source) if source.is_file() else "directory_source"
    marker_hash = ""
    if marker.exists():
        try:
            marker_hash = json.loads(marker.read_text(encoding="utf-8")).get("sha256", "")
        except Exception:
            pass
    if prepared_file.exists() and not force and marker_hash == source_hash:
        print("[Stanford49] Prepared data matches the inbox source; skipping raw conversion.")
        return True

    print(f"[Stanford49] Preparing raw source: {source}")
    temp_out = ROOT / "data/interim/.stanford49_build"
    shutil.rmtree(temp_out, ignore_errors=True)
    temp_out.mkdir(parents=True, exist_ok=True)
    run_command([
        sys.executable,
        str(ROOT / "scripts/preparation/prepare_stanford49_raw.py"),
        "--input", str(source),
        "--output", str(temp_out),
    ])
    shutil.rmtree(interim, ignore_errors=True)
    temp_out.replace(interim)
    marker.write_text(json.dumps({
        "source_file": str(source.relative_to(ROOT)),
        "sha256": source_hash,
        "prepared": True,
    }, indent=2), encoding="utf-8")
    return True


def _copy_tree_contents(source: Path, destination: Path) -> None:
    if source.is_file():
        shutil.copy2(source, destination / source.name)
        return
    for item in source.rglob("*"):
        if item.is_file():
            relative = item.relative_to(source)
            target = destination / source.name / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def stage_snl(force: bool = False) -> bool:
    inbox = ROOT / "datasets_put_here/snl"
    raw = ROOT / "data/raw/snl"
    raw.mkdir(parents=True, exist_ok=True)
    entries = non_readme_entries(inbox)

    # Users may also put official CSV files directly in data/raw/snl.
    direct_csv = list(raw.rglob("*.csv"))
    if not entries:
        if direct_csv:
            print(f"[SNL] Using {len(direct_csv)} CSV files already under data/raw/snl.")
            return True
        print("[SNL] Not present. Put SNL ZIP/CSV files in datasets_put_here/snl/. Skipping SNL.")
        return False

    fingerprint = hashlib.sha256()
    for path in sorted(entries, key=lambda p: p.as_posix()):
        fingerprint.update(path.name.encode("utf-8"))
        if path.is_file():
            fingerprint.update(str(path.stat().st_size).encode("ascii"))
            fingerprint.update(sha256(path).encode("ascii"))
    source_hash = fingerprint.hexdigest()
    marker = raw / ".source_info.json"
    old_hash = ""
    if marker.exists():
        try:
            old_hash = json.loads(marker.read_text(encoding="utf-8")).get("sha256", "")
        except Exception:
            pass
    if direct_csv and old_hash == source_hash and not force:
        print("[SNL] Raw staging already matches inbox; skipping extraction/copy.")
        return True

    print("[SNL] Importing files from datasets_put_here/snl ...")
    for item in list(raw.iterdir()):
        if item.name.lower() == "readme.md":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()

    for source in entries:
        if source.is_file() and source.suffix.lower() == ".zip":
            target = raw / source.stem
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(source) as archive:
                archive.extractall(target)
        elif source.is_file() and source.suffix.lower() == ".csv":
            shutil.copy2(source, raw / source.name)
        elif source.is_dir():
            _copy_tree_contents(source, raw)
        else:
            print(f"[SNL] Ignored unsupported item: {source.name}")

    csv_count = len(list(raw.rglob("*.csv")))
    marker.write_text(json.dumps({
        "sha256": source_hash,
        "csv_count": csv_count,
        "source_folder": "datasets_put_here/snl",
    }, indent=2), encoding="utf-8")
    if csv_count == 0:
        print("[SNL] No CSV files found after import.")
        return False
    print(f"[SNL] Imported {csv_count} CSV files.")
    return True


def update_manifests(stanford_ready: bool, snl_ready: bool) -> None:
    from battery_bench.manifests import build_master_manifest, build_snl_manifest, build_stanford_manifest

    if stanford_ready and (ROOT / "data/processed/stanford49/timeseries.csv.gz").exists():
        build_stanford_manifest(ROOT)
    if snl_ready and (ROOT / "data/processed/snl/cycles.csv.gz").exists():
        build_snl_manifest(ROOT)
    build_master_manifest(ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click Stanford49 + SNL SOC/SOH framework")
    parser.add_argument("--dataset", choices=["auto", "stanford49", "snl", "all"], default="auto")
    parser.add_argument("--force-import", action="store_true", help="Reimport inbox datasets")
    parser.add_argument("--rebuild-stanford", action="store_true", help="Rebuild Stanford interim tables from raw ZIP")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--with-deep-learning", action="store_true", help="Run LSTM if torch is installed")
    parser.add_argument("--owner", default="Dr.Zhang")
    args = parser.parse_args()

    want_stanford = args.dataset in {"auto", "stanford49", "all"}
    want_snl = args.dataset in {"auto", "snl", "all"}
    stanford_ready = stage_stanford(force=args.force_import or args.rebuild_stanford) if want_stanford else False
    snl_ready = stage_snl(force=args.force_import) if want_snl else False

    if stanford_ready:
        run_command([sys.executable, "preprocessing_pipeline.py", "--dataset", "stanford49"])
    if snl_ready:
        run_command([sys.executable, "preprocessing_pipeline.py", "--dataset", "snl"], required=args.dataset == "snl")

    update_manifests(stanford_ready, snl_ready)

    if not args.skip_baselines:
        if stanford_ready:
            run_command([sys.executable, "experiments/run_physics_soc_baseline.py", "--owner", args.owner])
            run_command([sys.executable, "experiments/run_soc_baseline.py", "--owner", args.owner])
            if args.with_deep_learning:
                run_command([sys.executable, "experiments/run_lstm_soc_baseline.py", "--owner", args.owner], required=False)
        if snl_ready and (ROOT / "data/processed/snl/cycles.csv.gz").exists():
            run_command([sys.executable, "experiments/run_soh_baseline.py", "--owner", args.owner], required=False)
        run_command([sys.executable, "plot_all_baselines.py"])

    print("\n=== COMPLETE ===")
    print("Processed data: data/processed/")
    print("Experiment registry: results/results_registry.csv")
    print("Figures: figures/figure_pack_week2/")
    if not snl_ready:
        print("SNL was skipped because no SNL CSV/ZIP files were found.")


if __name__ == "__main__":
    main()
