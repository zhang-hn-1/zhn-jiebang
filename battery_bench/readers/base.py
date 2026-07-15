from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from battery_bench.io import DatasetBundle

class BaseReader(ABC):
    dataset_id: str

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)

    @abstractmethod
    def read(self, sample_rows: int | None = None) -> DatasetBundle:
        raise NotImplementedError
