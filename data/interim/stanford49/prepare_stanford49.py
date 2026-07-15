#!/usr/bin/env python3
"""Prepare the LG Chem 49 Ah LFP pouch-cell dataset for SOC/modeling tasks.

Usage:
    python prepare_stanford49.py --input data1.zip --output stanford49_ready

Dependencies: numpy, pandas, scipy
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy.io import loadmat

NOMINAL_CAPACITY_AH = 49.0
CELL_ID = "LG_Chem_LFP_49Ah_01"
DATASET_ID = "stanford_49ah_lfp"


def _find_dataset_root(root: Path) -> Path:
    candidates = [root] + [p for p in root.rglob("*") if p.is_dir()]
    for p in candidates:
        if (p / "const_current_data").is_dir() and (p / "real_world_data").is_dir() and (p / "GITT_data").is_dir():
            return p
    raise FileNotFoundError("Could not find const_current_data, real_world_data, and GITT_data.")


def _materialize_input(input_path: Path) -> Tuple[Path, tempfile.TemporaryDirectory | None]:
    if input_path.is_dir():
        return _find_dataset_root(input_path), None
    if input_path.suffix.lower() != ".zip":
        raise ValueError("Input must be the dataset ZIP or an extracted dataset directory.")
    tmp = tempfile.TemporaryDirectory(prefix="stanford49_")
    with zipfile.ZipFile(input_path) as zf:
        zf.extractall(tmp.name)
    return _find_dataset_root(Path(tmp.name)), tmp


def _trapezoid_cumulative(current: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    dt = np.diff(time_s)
    increments = 0.5 * (current[:-1] + current[1:]) * dt / 3600.0
    return np.r_[0.0, np.cumsum(increments)]


def _rate_from_name(name: str) -> float:
    stem = Path(name).stem.lower().replace("gitt_", "").replace("cc_", "")
    return {"0_08": 1 / 12, "0_17": 1 / 6, "0_17c": 1 / 6,
            "0_33c": 1 / 3, "0_5c": 0.5, "1c": 1.0}[stem]


def estimate_reference_capacity(root: Path) -> Tuple[float, List[Dict[str, float]]]:
    rows: List[Dict[str, float]] = []
    for path in sorted((root / "const_current_data").glob("*.mat")):
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        for mode in ("charge", "discharge"):
            block = mat[mode]
            time_s = np.asarray(block.time, dtype=float).reshape(-1)
            current = np.asarray(block.current, dtype=float).reshape(-1)
            throughput = abs(float(np.trapezoid(current, time_s) / 3600.0))
            rows.append({"file": path.name, "mode": mode, "measured_capacity_ah": throughput})
        del mat
    q_ref = float(np.mean([r["measured_capacity_ah"] for r in rows]))
    return q_ref, rows


def process_constant_current(root: Path, out: Path, q_ref: float) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for path in sorted((root / "const_current_data").glob("*.mat")):
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        c_rate = _rate_from_name(path.name)
        for mode in ("charge", "discharge"):
            block = mat[mode]
            t = np.asarray(block.time, dtype=float).reshape(-1)
            i = np.asarray(block.current, dtype=float).reshape(-1)
            v = np.asarray(block.voltage, dtype=float).reshape(-1)
            soc_start = float(block.soc_start)
            cumulative_ah = _trapezoid_cumulative(i, t)
            total_ah = abs(float(cumulative_ah[-1]))
            soc_nominal = soc_start - cumulative_ah / NOMINAL_CAPACITY_AH
            soc_calibrated = soc_start - cumulative_ah / q_ref
            if mode == "charge":
                soc_experiment = np.abs(cumulative_ah) / total_ah
            else:
                soc_experiment = 1.0 - np.abs(cumulative_ah) / total_ah
            frame = pd.DataFrame({
                "dataset": DATASET_ID,
                "cell_id": CELL_ID,
                "experiment": "constant_current",
                "source_file": path.name,
                "mode": mode,
                "c_rate": c_rate,
                "time_s": t,
                "current_a": i,
                "voltage_v": v,
                "soc_nominal_49ah": soc_nominal,
                "soc_calibrated_qref": soc_calibrated,
                "soc_target": np.clip(soc_experiment, 0.0, 1.0),
                "label_quality": "normalized_by_measured_run_capacity",
            })
            frames.append(frame)
        del mat
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(out / "constant_current_1hz.csv.gz", index=False, compression="gzip", float_format="%.8g")
    return result


def _deduplicate_time(t: np.ndarray, i: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    order = np.argsort(t, kind="stable")
    t, i, v = t[order], i[order], v[order]
    keep = np.r_[t[1:] != t[:-1], True]  # keep last sample at a duplicate timestamp
    removed = int((~keep).sum())
    return t[keep], i[keep], v[keep], removed


def process_real_world(root: Path, out: Path, q_ref: float) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    frames: List[pd.DataFrame] = []
    quality: List[Dict[str, object]] = []
    split_map = {1: "train", 2: "train", 3: "train", 4: "train", 5: "train", 6: "validation", 7: "test"}
    for path in sorted((root / "real_world_data").glob("profile_*.mat")):
        profile_id = int(path.stem.split("_")[-1])
        mat = loadmat(path, squeeze_me=True)
        t0 = np.asarray(mat["time"], dtype=float).reshape(-1)
        i0 = np.asarray(mat["current"], dtype=float).reshape(-1)
        v0 = np.asarray(mat["voltage"], dtype=float).reshape(-1)
        soc_start = float(mat["soc_start"])
        finite = np.isfinite(t0) & np.isfinite(i0) & np.isfinite(v0)
        t, i, v, duplicates_removed = _deduplicate_time(t0[finite], i0[finite], v0[finite])
        cumulative_ah = _trapezoid_cumulative(i, t)
        soc_nominal = soc_start - cumulative_ah / NOMINAL_CAPACITY_AH
        soc_calibrated = soc_start - cumulative_ah / q_ref

        raw = pd.DataFrame({
            "time_s": t,
            "current_a": i,
            "voltage_v": v,
            "soc_nominal_49ah": soc_nominal,
            "soc_calibrated_qref": soc_calibrated,
        })
        raw["second"] = np.floor(raw["time_s"] + 1e-9).astype(np.int64)
        one_hz = raw.groupby("second", sort=True, as_index=False).agg(
            current_a=("current_a", "mean"),
            voltage_v=("voltage_v", "mean"),
            soc_nominal_49ah=("soc_nominal_49ah", "last"),
            soc_calibrated_qref=("soc_calibrated_qref", "last"),
            samples_in_bin=("time_s", "size"),
        ).rename(columns={"second": "time_s"})
        one_hz.insert(0, "dataset", DATASET_ID)
        one_hz.insert(1, "cell_id", CELL_ID)
        one_hz.insert(2, "experiment", "real_world")
        one_hz.insert(3, "source_file", path.name)
        one_hz.insert(4, "profile_id", profile_id)
        one_hz["soc_start"] = soc_start
        one_hz["soc_target"] = np.clip(one_hz["soc_calibrated_qref"], 0.0, 1.0)
        one_hz["label_quality"] = "coulomb_counted_from_soc_start_qref"
        one_hz["split"] = split_map[profile_id]
        one_hz["logo_fold"] = profile_id - 1
        frames.append(one_hz)
        quality.append({
            "source_file": path.name,
            "profile_id": profile_id,
            "raw_samples": int(len(t0)),
            "finite_samples": int(finite.sum()),
            "duplicates_removed": duplicates_removed,
            "duration_h": float(t[-1] / 3600.0),
            "soc_start": soc_start,
            "soc_end_nominal_49ah": float(soc_nominal[-1]),
            "soc_end_calibrated_qref": float(soc_calibrated[-1]),
            "current_min_a": float(i.min()),
            "current_max_a": float(i.max()),
            "voltage_min_v": float(v.min()),
            "voltage_max_v": float(v.max()),
            "split": split_map[profile_id],
        })
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(out / "real_world_1hz.csv.gz", index=False, compression="gzip", float_format="%.8g")
    pd.DataFrame(quality).to_csv(out / "real_world_quality.csv", index=False, float_format="%.8g")
    return result, quality


def _active_runs(active: np.ndarray) -> Iterable[Tuple[int, int, bool]]:
    changes = np.flatnonzero(np.diff(active.astype(np.int8)) != 0) + 1
    bounds = np.r_[0, changes, len(active)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        yield int(a), int(b), bool(active[a])


def extract_gitt_pulses(root: Path, out: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for path in sorted((root / "GITT_data").glob("*.mat")):
        c_rate = _rate_from_name(path.name)
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        for mode in ("charge", "discharge"):
            block = mat[mode]
            t = np.asarray(block.time, dtype=float).reshape(-1)
            i = np.asarray(block.current, dtype=float).reshape(-1)
            v = np.asarray(block.voltage, dtype=float).reshape(-1)
            soc = np.asarray(block.soc, dtype=float).reshape(-1)
            active = np.abs(i) > 1.0
            runs = list(_active_runs(active))
            pulse_id = 0
            for run_idx, (a, b, is_active) in enumerate(runs):
                if not is_active:
                    continue
                pulse_id += 1
                prev_idx = a - 1 if a > 0 else a
                next_active_a = len(t)
                for a2, b2, act2 in runs[run_idx + 1:]:
                    if act2:
                        next_active_a = a2
                        break
                rest_end_idx = max(b, next_active_a - 1) if next_active_a < len(t) else len(t) - 1
                delta_i = float(i[a] - i[prev_idx])
                delta_v = float(v[a] - v[prev_idx])
                r0 = abs(delta_v / delta_i) if abs(delta_i) > 1e-9 else np.nan
                dsoc = abs(float(soc[b - 1] - soc[a]))
                current_mean = float(np.mean(i[a:b]))
                current_std = float(np.std(i[a:b]))
                row = {
                    "dataset": DATASET_ID,
                    "cell_id": CELL_ID,
                    "source_file": path.name,
                    "mode": mode,
                    "c_rate": c_rate,
                    "pulse_id": pulse_id,
                    "soc_start": float(soc[a]),
                    "soc_end": float(soc[b - 1]),
                    "delta_soc": dsoc,
                    "pulse_start_s": float(t[a]),
                    "pulse_duration_s": float(t[b - 1] - t[a]),
                    "current_mean_a": current_mean,
                    "current_std_a": current_std,
                    "voltage_before_v": float(v[prev_idx]),
                    "voltage_onset_v": float(v[a]),
                    "voltage_end_pulse_v": float(v[b - 1]),
                    "voltage_after_rest_v": float(v[rest_end_idx]),
                    "onset_sample_delay_s": float(t[a] - t[prev_idx]),
                    "rest_duration_s": float(t[rest_end_idx] - t[b - 1]),
                    "apparent_r0_ohm": r0,
                    "apparent_r0_mohm": r0 * 1000.0,
                    "pulse_class": "main" if dsoc >= 0.005 else "conditioning_or_boundary",
                    "quality_note": "R0 includes dynamics up to first post-step sample; compare within the same C-rate/sampling regime.",
                }
                rows.append(row)
        del mat
        gc.collect()
    result = pd.DataFrame(rows)
    result.to_csv(out / "gitt_pulse_summary.csv", index=False, float_format="%.8g")
    main = result[result["pulse_class"] == "main"].copy()
    main.to_csv(out / "gitt_main_pulses.csv", index=False, float_format="%.8g")
    return result


def build_manifest(root: Path, out: Path, q_ref: float, capacity_rows: List[Dict[str, float]]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for path in sorted(root.rglob("*.mat")):
        rel = path.relative_to(root).as_posix()
        category = rel.split("/")[0]
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        if category == "real_world_data":
            t = np.asarray(mat["time"], dtype=float).reshape(-1)
            i = np.asarray(mat["current"], dtype=float).reshape(-1)
            v = np.asarray(mat["voltage"], dtype=float).reshape(-1)
            rows.append({
                "dataset": DATASET_ID, "relative_path": rel, "category": category,
                "mode": "mixed", "n_samples": len(t), "duration_h": (t[-1] - t[0]) / 3600,
                "median_dt_s": np.median(np.diff(t)), "current_min_a": i.min(), "current_max_a": i.max(),
                "voltage_min_v": v.min(), "voltage_max_v": v.max(), "has_soc_vector": False,
                "soc_start": float(mat["soc_start"]), "recommended_use": "SOC train/validation/test by profile",
            })
        else:
            for mode in ("charge", "discharge"):
                block = mat[mode]
                t = np.asarray(block.time, dtype=float).reshape(-1)
                i = np.asarray(block.current, dtype=float).reshape(-1)
                v = np.asarray(block.voltage, dtype=float).reshape(-1)
                rows.append({
                    "dataset": DATASET_ID, "relative_path": rel, "category": category,
                    "mode": mode, "n_samples": len(t), "duration_h": (t[-1] - t[0]) / 3600,
                    "median_dt_s": np.median(np.diff(t)), "current_min_a": i.min(), "current_max_a": i.max(),
                    "voltage_min_v": v.min(), "voltage_max_v": v.max(),
                    "has_soc_vector": hasattr(block, "soc"),
                    "soc_start": float(block.soc_start) if hasattr(block, "soc_start") else float(np.asarray(block.soc).reshape(-1)[0]),
                    "recommended_use": "capacity/low-rate voltage curve" if category == "const_current_data" else "GITT pulse resistance and ECM identification",
                })
        del mat
        gc.collect()
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out / "dataset_manifest.csv", index=False, float_format="%.8g")
    pd.DataFrame(capacity_rows).to_csv(out / "capacity_reference_runs.csv", index=False, float_format="%.8g")
    config = {
        "dataset_id": DATASET_ID,
        "cell_id": CELL_ID,
        "chemistry": "LiFePO4/graphite",
        "manufacturer": "LG Chem",
        "nominal_capacity_ah": NOMINAL_CAPACITY_AH,
        "reference_capacity_ah_from_four_cc_runs": q_ref,
        "nominal_voltage_v": 3.2,
        "charge_cutoff_v": 3.6,
        "discharge_cutoff_v": 2.5,
        "current_sign": "positive=discharge, negative=charge",
        "fixed_profile_split": {"train": [1, 2, 3, 4, 5], "validation": [6], "test": [7]},
        "preferred_evaluation": "leave-one-profile-out cross-validation",
    }
    (out / "dataset_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return manifest


def write_readme(out: Path, q_ref: float) -> None:
    text = f"""# 49 Ah LFP 软包电芯数据：可直接使用版本

## 数据定位

这套数据对应 LG Chem 49 Ah LiFePO4/graphite 软包电芯，不是 SNL 18650 循环老化数据。

最适合的任务：

1. 真实车辆工况下的 SOC 估计；
2. 恒流容量标定与低倍率电压特性分析；
3. GITT 脉冲电阻、OCV 松弛特性和等效电路参数辨识；
4. 物理模型、机器学习模型和混合模型的单电芯验证。

不适合作为 SOH/RUL 主数据集，因为只有单电芯、缺少长期循环老化轨迹、循环寿命标签和多电芯统计。

## 已完成的处理

- 由四条恒流充放电记录估计参考容量：**{q_ref:.4f} Ah**；
- 明确电流符号：正值为放电，负值为充电；
- 对真实工况删除重复时间戳，并降采样为 1 Hz；
- 真实工况 SOC 由初始 SOC 和库仑积分得到；
- 恒流数据同时保留 49 Ah 标称 SOC、参考容量 SOC 和按单次实验归一化 SOC；
- GITT 原始数据不盲目统一采样率，而是提取脉冲级汇总表；
- 固定划分为 profile 1–5 训练、profile 6 验证、profile 7 测试；更推荐 7 折 leave-one-profile-out。

## 文件说明

| 文件 | 用途 |
|---|---|
| `real_world_1hz.csv.gz` | SOC 模型的直接训练数据 |
| `constant_current_1hz.csv.gz` | 容量标定、低倍率电压曲线、SOC 标签核验 |
| `gitt_pulse_summary.csv` | 全部 GITT 脉冲及边界脉冲 |
| `gitt_main_pulses.csv` | 主要 GITT 脉冲，适合画 R0–SOC 曲线 |
| `dataset_manifest.csv` | 原始文件规模、采样周期、范围和推荐用途 |
| `real_world_quality.csv` | 每条真实工况的数据质量与 SOC 终值 |
| `dataset_config.json` | 电芯参数、符号约定和划分配置 |
| `quick_start.py` | 最小读取与滑动窗口示例 |
| `prepare_stanford49.py` | 从原始 ZIP 重新生成本目录 |

## SOC 任务建议

建议输入为过去 60–300 秒的 `voltage_v`、`current_a`，预测窗口末端的 `soc_target`。不要把同一 profile 的相邻窗口随机拆到训练集和测试集，否则会产生明显数据泄漏。

优先评估：MAE、RMSE、最大绝对误差，并分别报告高 SOC、中 SOC、低 SOC 区间误差。LFP 平台区电压对 SOC 不敏感，因此仅用瞬时电压回归通常效果不可靠，应使用时间窗口、库仑积分特征或 ECM/EKF 混合结构。

## 标签说明

- `soc_nominal_49ah`：按 49 Ah 标称容量积分，部分工况末端会略低于 0；
- `soc_calibrated_qref`：按恒流实验估计的 {q_ref:.4f} Ah 积分；
- `soc_target`：将校准 SOC 限制在 0–1，作为工程训练标签；
- 真实工况没有独立 SOC 传感器标签，因此其 SOC 本质上仍是库仑积分参考值，不应表述为完全独立的真值。

## GITT 注意事项

`gitt_0_17C.mat` 为约 0.1 s 采样，其他倍率混合使用 1 s 与 60 s 采样。不能直接把四个文件按行拼接训练。`apparent_r0_ohm` 使用电流阶跃前后首个采样点估计，包含首采样延迟内的动态影响，适合做同一采样制度下的相对比较，而不是无条件当成严格瞬时欧姆内阻。
"""
    (out / "README_CN.md").write_text(text, encoding="utf-8")


def write_quick_start(out: Path) -> None:
    code = r'''from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

df = pd.read_csv(ROOT / "real_world_1hz.csv.gz")
train = df[df["split"] == "train"].copy()
valid = df[df["split"] == "validation"].copy()
test = df[df["split"] == "test"].copy()
print("rows:", len(train), len(valid), len(test))


def make_windows(frame: pd.DataFrame, window: int = 120, stride: int = 10):
    """Create windows without crossing profile boundaries."""
    xs, ys, meta = [], [], []
    for profile_id, group in frame.groupby("profile_id", sort=True):
        group = group.sort_values("time_s")
        features = group[["voltage_v", "current_a"]].to_numpy(np.float32)
        target = group["soc_target"].to_numpy(np.float32)
        times = group["time_s"].to_numpy()
        for end in range(window - 1, len(group), stride):
            start = end - window + 1
            xs.append(features[start:end + 1])
            ys.append(target[end])
            meta.append((int(profile_id), float(times[end])))
    return np.stack(xs), np.asarray(ys), meta


X_train, y_train, meta_train = make_windows(train, window=120, stride=10)
X_valid, y_valid, meta_valid = make_windows(valid, window=120, stride=10)
X_test, y_test, meta_test = make_windows(test, window=120, stride=10)
print("window tensors:", X_train.shape, X_valid.shape, X_test.shape)
print("feature order: [voltage_v, current_a]")
'''
    (out / "quick_start.py").write_text(code, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root, tmp = _materialize_input(args.input)
    q_ref, cap_rows = estimate_reference_capacity(root)
    process_constant_current(root, args.output, q_ref)
    process_real_world(root, args.output, q_ref)
    extract_gitt_pulses(root, args.output)
    build_manifest(root, args.output, q_ref, cap_rows)
    write_readme(args.output, q_ref)
    write_quick_start(args.output)
    shutil.copy2(Path(__file__), args.output / "prepare_stanford49.py")
    print(json.dumps({"output": str(args.output), "q_ref_ah": q_ref}, indent=2))
    if tmp is not None:
        tmp.cleanup()


if __name__ == "__main__":
    main()
