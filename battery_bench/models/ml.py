from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

@dataclass
class BaselineResult:
    model: object
    predictions: pd.DataFrame
    metrics: dict[str, float]
    feature_columns: list[str]


def _metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
        "max_abs_error": float(abs(y_true - y_pred).max()),
    }


def train_random_forest_soc(features: pd.DataFrame, feature_columns: Sequence[str] | None = None, seed: int = 42) -> BaselineResult:
    if feature_columns is None:
        feature_columns = [c for c in features.columns if c not in {"cell_id", "profile_id", "experiment_id", "split", "time_s", "soc"}]
    train = features[features["split"] == "train"]
    test = features[features["split"] == "test"]
    if train.empty or test.empty:
        raise ValueError("SOC baseline requires non-empty train and test splits.")
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=seed)),
    ])
    model.fit(train[list(feature_columns)], train["soc"])
    pred = model.predict(test[list(feature_columns)])
    out = test[["cell_id", "profile_id", "time_s", "soc"]].copy()
    out["prediction"] = pred
    out["error"] = out["prediction"] - out["soc"]
    return BaselineResult(model, out, _metrics(out["soc"], out["prediction"]), list(feature_columns))


def train_random_forest_soh(cycles: pd.DataFrame, feature_columns: Sequence[str] | None = None, seed: int = 42) -> BaselineResult:
    if feature_columns is None:
        feature_columns = ["cycle_index", "temperature_mean_c", "charge_capacity_ah"]
    train = cycles[cycles["split"] == "train"].dropna(subset=["soh_capacity"])
    test = cycles[cycles["split"] == "test"].dropna(subset=["soh_capacity"])
    if train.empty or test.empty:
        raise ValueError("SOH baseline requires cell-level train and test splits.")
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)),
    ])
    model.fit(train[list(feature_columns)], train["soh_capacity"])
    pred = model.predict(test[list(feature_columns)])
    out = test[["cell_id", "cycle_index", "soh_capacity"]].copy()
    out["prediction"] = pred
    out["error"] = out["prediction"] - out["soh_capacity"]
    return BaselineResult(model, out, _metrics(out["soh_capacity"], out["prediction"]), list(feature_columns))
