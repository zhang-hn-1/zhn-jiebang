from __future__ import annotations

from pathlib import Path
import pandas as pd


def project_root_from_file(file_path: str | Path) -> Path:
    return Path(file_path).resolve().parents[2]


def resolve_output(project_root: Path, output: str | Path) -> Path:
    path = Path(output)
    if not path.is_absolute():
        path = project_root / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_figure_index(rows: list[dict], output_dir: Path) -> None:
    pd.DataFrame(rows).to_csv(output_dir / "figure_index.csv", index=False)
