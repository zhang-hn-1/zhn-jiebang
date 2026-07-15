from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import hashlib
import json
import pandas as pd

from .schema import expected_columns, SchemaCheck

@dataclass
class DatasetBundle:
    dataset_id: str
    timeseries: pd.DataFrame = field(default_factory=pd.DataFrame)
    cycles: pd.DataFrame = field(default_factory=pd.DataFrame)
    pulses: pd.DataFrame = field(default_factory=pd.DataFrame)
    metadata: dict[str, Any] = field(default_factory=dict)
    issues: list[dict[str, Any]] = field(default_factory=list)

    def validate(self) -> dict[str, SchemaCheck]:
        checks: dict[str, SchemaCheck] = {}
        for name, frame in (("timeseries", self.timeseries), ("cycles", self.cycles), ("pulses", self.pulses)):
            expected = expected_columns(name)
            if frame.empty and len(frame.columns) == 0:
                missing = tuple(expected)
                extra: tuple[str, ...] = ()
            else:
                missing = tuple(c for c in expected if c not in frame.columns)
                extra = tuple(c for c in frame.columns if c not in expected)
            checks[name] = SchemaCheck(name, missing, extra)
        return checks

    def save(self, output_dir: str | Path) -> dict[str, str]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}
        for name, frame in (("timeseries", self.timeseries), ("cycles", self.cycles), ("pulses", self.pulses)):
            if frame.empty:
                continue
            path = output_dir / f"{name}.csv.gz"
            frame.to_csv(path, index=False, compression="gzip")
            paths[name] = str(path)
        metadata_path = output_dir / "metadata.json"
        metadata_path.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        paths["metadata"] = str(metadata_path)
        issues_path = output_dir / "issues.json"
        issues_path.write_text(json.dumps(self.issues, ensure_ascii=False, indent=2), encoding="utf-8")
        paths["issues"] = str(issues_path)
        return paths


def align_schema(frame: pd.DataFrame, table_name: str) -> pd.DataFrame:
    frame = frame.copy()
    columns = expected_columns(table_name)
    for column in columns:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame[columns]


def read_table(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, nrows=nrows)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
