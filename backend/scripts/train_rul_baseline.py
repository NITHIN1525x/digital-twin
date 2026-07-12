from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.metrics import nasa_score, rmse


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def flatten_windows(x: np.ndarray) -> np.ndarray:
    return x.reshape(x.shape[0], -1)


def engine_split(units: np.ndarray, val_ratio: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    unique_units = np.unique(units)
    val_count = max(1, int(round(len(unique_units) * val_ratio)))
    val_units = unique_units[-val_count:]
    train_mask = ~np.isin(units, val_units)
    val_mask = np.isin(units, val_units)
    return train_mask, val_mask


def main() -> None:
    project_root = default_project_root()
    parser = argparse.ArgumentParser(description="Train C-MAPSS RUL baseline model.")
    parser.add_argument("--dataset", choices=["FD001", "FD002", "FD003", "FD004"], default="FD001")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--model-out", type=Path, default=None)
    parser.add_argument("--metrics-out", type=Path, default=None)
    args = parser.parse_args()
    dataset_name = args.dataset.upper()
    dataset_key = dataset_name.lower()
    data_path = args.data or project_root / "data" / "processed" / f"{dataset_key}_windows.npz"
    model_out = args.model_out or project_root / "models" / f"rul_baseline_{dataset_key}.joblib"
    metrics_out = args.metrics_out or project_root / "models" / f"rul_baseline_{dataset_key}_metrics.json"

    dataset = np.load(data_path, allow_pickle=True)
    x_train = dataset["X_train"]
    y_train = dataset["y_train"]
    train_units = dataset["train_units"]
    x_test = dataset["X_test"]
    y_test = dataset["y_test"]
    sensor_names = [str(sensor) for sensor in dataset["sensor_names"]]
    feature_source = dataset["feature_names"] if "feature_names" in dataset.files else dataset["sensor_names"]
    feature_names = [str(feature) for feature in feature_source]

    train_mask, val_mask = engine_split(train_units)
    x_fit = flatten_windows(x_train[train_mask])
    y_fit = y_train[train_mask]
    x_val = flatten_windows(x_train[val_mask])
    y_val = y_train[val_mask]
    x_eval = flatten_windows(x_test)

    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.045,
        max_iter=450,
        max_leaf_nodes=31,
        l2_regularization=0.02,
        random_state=42,
    )
    model.fit(x_fit, y_fit)

    val_pred = np.clip(model.predict(x_val), 0, 125)
    test_pred = np.clip(model.predict(x_eval), 0, 125)

    metrics = {
        "model": "HistGradientBoostingRegressor baseline",
        "dataset": dataset_name,
        "window_size": int(x_train.shape[1]),
        "features": int(x_train.shape[2]),
        "train_windows": int(train_mask.sum()),
        "val_windows": int(val_mask.sum()),
        "test_windows": int(len(x_test)),
        "val_rmse": round(rmse(y_val, val_pred), 4),
        "val_nasa_score": round(nasa_score(y_val, val_pred), 4),
        "test_rmse": round(rmse(y_test, test_pred), 4),
        "test_nasa_score": round(nasa_score(y_test, test_pred), 4),
        "sensor_names": sensor_names,
        "feature_names": feature_names,
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "metrics": metrics,
        "sensor_names": sensor_names,
        "feature_names": feature_names,
    }
    joblib.dump(bundle, model_out)
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
