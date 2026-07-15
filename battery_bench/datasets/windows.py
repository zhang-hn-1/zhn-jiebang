from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class WindowConfig:
    window_length: int = 120
    stride: int = 10
    feature_columns: tuple[str, ...] = ("voltage_v", "current_a")
    target_column: str = "soc"


def _iter_groups(frame: pd.DataFrame):
    keys = [c for c in ["cell_id", "profile_id", "experiment_id"] if c in frame.columns]
    return frame.sort_values(keys + ["time_s"]).groupby(keys, dropna=False, sort=False)


def make_soc_feature_table(frame: pd.DataFrame, config: WindowConfig = WindowConfig()) -> pd.DataFrame:
    rows = []
    w, stride = config.window_length, config.stride
    for key, group in _iter_groups(frame):
        group = group.dropna(subset=[*config.feature_columns, config.target_column, "time_s"]).reset_index(drop=True)
        if len(group) < w:
            continue
        for end in range(w - 1, len(group), stride):
            part = group.iloc[end-w+1:end+1]
            dt = np.diff(part["time_s"].to_numpy(float), prepend=part["time_s"].iloc[0])
            current = part["current_a"].to_numpy(float)
            voltage = part["voltage_v"].to_numpy(float)
            row = {
                "cell_id": part["cell_id"].iloc[-1],
                "profile_id": part["profile_id"].iloc[-1],
                "experiment_id": part["experiment_id"].iloc[-1],
                "split": part["split"].iloc[-1],
                "time_s": part["time_s"].iloc[-1],
                "voltage_last": voltage[-1],
                "voltage_mean": voltage.mean(),
                "voltage_std": voltage.std(),
                "voltage_min": voltage.min(),
                "voltage_max": voltage.max(),
                "voltage_delta": voltage[-1] - voltage[0],
                "current_last": current[-1],
                "current_mean": current.mean(),
                "current_std": current.std(),
                "current_min": current.min(),
                "current_max": current.max(),
                "current_abs_mean": np.abs(current).mean(),
                "ah_net_window": np.sum(current * dt) / 3600.0,
                "ah_throughput_window": np.sum(np.abs(current) * dt) / 3600.0,
                "soc": part[config.target_column].iloc[-1],
            }
            rows.append(row)
    return pd.DataFrame(rows)


class SequenceWindowDataset:
    """Framework-neutral sequence dataset. Convert outputs to torch tensors in a training script."""
    def __init__(self, frame: pd.DataFrame, config: WindowConfig = WindowConfig()):
        self.x: list[np.ndarray] = []
        self.y: list[float] = []
        self.meta: list[dict] = []
        w, stride = config.window_length, config.stride
        for _, group in _iter_groups(frame):
            group = group.dropna(subset=[*config.feature_columns, config.target_column]).reset_index(drop=True)
            for end in range(w - 1, len(group), stride):
                part = group.iloc[end-w+1:end+1]
                self.x.append(part.loc[:, config.feature_columns].to_numpy(np.float32))
                self.y.append(float(part[config.target_column].iloc[-1]))
                self.meta.append({
                    "cell_id": part["cell_id"].iloc[-1],
                    "profile_id": part["profile_id"].iloc[-1],
                    "split": part["split"].iloc[-1],
                    "time_s": float(part["time_s"].iloc[-1]),
                })

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index], self.meta[index]
