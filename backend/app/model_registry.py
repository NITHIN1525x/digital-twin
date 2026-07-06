from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .cmapss import FD001_ACTIVE_SENSORS, WINDOW_SIZE


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_model_path() -> Path:
    return project_root() / "models" / "rul_baseline_fd001.joblib"


def default_scaler_path() -> Path:
    return project_root() / "data" / "processed" / "fd001_minmax_scaler.joblib"


@lru_cache(maxsize=1)
def load_rul_bundle() -> dict | None:
    model_path = default_model_path()
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@lru_cache(maxsize=1)
def load_fd001_scaler():
    scaler_path = default_scaler_path()
    if not scaler_path.exists():
        return None
    return joblib.load(scaler_path)


def sensor_window_to_array(window: list[dict[str, float]]) -> np.ndarray:
    rows: list[list[float]] = []
    for row in window[-WINDOW_SIZE:]:
        rows.append([float(row.get(sensor, 0.0)) for sensor in FD001_ACTIVE_SENSORS])

    if len(rows) < WINDOW_SIZE:
        padding = [[0.0] * len(FD001_ACTIVE_SENSORS) for _ in range(WINDOW_SIZE - len(rows))]
        rows = padding + rows

    values = np.asarray(rows, dtype=np.float32)
    non_padding = np.any(values != 0.0, axis=1)

    # Dashboard/WebSocket inputs are raw C-MAPSS sensor values. The saved model
    # was trained on MinMax-scaled values, so transform real rows and leave
    # front-padding zeros untouched.
    scaler = load_fd001_scaler()
    if scaler is not None and non_padding.any() and values[non_padding].max() > 1.5:
        raw_rows = pd.DataFrame(values[non_padding], columns=FD001_ACTIVE_SENSORS)
        values[non_padding] = scaler.transform(raw_rows)

    return values


def predict_rul_from_array(values: np.ndarray) -> float | None:
    bundle = load_rul_bundle()
    if bundle is None:
        return None
    model = bundle["model"]
    x = values.reshape(1, -1)
    prediction = float(model.predict(x)[0])
    return max(0.0, min(125.0, prediction))


def predict_rul_with_model(window: list[dict[str, float]]) -> tuple[float, float] | None:
    bundle = load_rul_bundle()
    if bundle is None:
        return None

    values = sensor_window_to_array(window)
    prediction = predict_rul_from_array(values)
    if prediction is None:
        return None
    rmse_value = float(bundle.get("metrics", {}).get("val_rmse", 10.0))
    return round(prediction, 2), round(rmse_value, 2)


def default_anomaly_model_path() -> Path:
    return project_root() / "models" / "anomaly_isolation_fd001.joblib"


def default_rul_metrics_path() -> Path:
    return project_root() / "models" / "rul_baseline_fd001_metrics.json"


def default_anomaly_metrics_path() -> Path:
    return project_root() / "models" / "anomaly_isolation_fd001_metrics.json"


@lru_cache(maxsize=1)
def load_anomaly_bundle() -> dict | None:
    model_path = default_anomaly_model_path()
    if not model_path.exists():
        return None
    return joblib.load(model_path)
