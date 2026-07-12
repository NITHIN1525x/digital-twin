from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .cmapss import DATASETS, FD001_ACTIVE_SENSORS, WINDOW_SIZE
from .autoencoder_model import build_autoencoder_from_config
from .transformer_model import build_transformer_from_config


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def normalize_dataset(dataset: str = "FD001") -> str:
    dataset = dataset.upper()
    return dataset if dataset in DATASETS else "FD001"


def dataset_key(dataset: str = "FD001") -> str:
    return normalize_dataset(dataset).lower()


def default_model_path(dataset: str = "FD001") -> Path:
    return project_root() / "models" / f"rul_baseline_{dataset_key(dataset)}.joblib"


def default_transformer_model_path(dataset: str = "FD001") -> Path:
    return project_root() / "models" / f"rul_transformer_{dataset_key(dataset)}.pt"


def default_scaler_path(dataset: str = "FD001") -> Path:
    return project_root() / "data" / "processed" / f"{dataset_key(dataset)}_minmax_scaler.joblib"


def default_metadata_path(dataset: str = "FD001") -> Path:
    return project_root() / "data" / "processed" / f"{dataset_key(dataset)}_metadata.json"


@lru_cache(maxsize=4)
def load_metadata(dataset: str = "FD001") -> dict | None:
    path = default_metadata_path(dataset)
    if not path.exists():
        return None
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def feature_names_for_dataset(dataset: str = "FD001") -> list[str]:
    metadata = load_metadata(dataset)
    if metadata is None:
        return FD001_ACTIVE_SENSORS
    return [str(feature) for feature in metadata.get("feature_columns", FD001_ACTIVE_SENSORS)]


@lru_cache(maxsize=4)
def load_rul_bundle(dataset: str = "FD001") -> dict | None:
    model_path = default_model_path(dataset)
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@lru_cache(maxsize=4)
def load_transformer_bundle(dataset: str = "FD001") -> dict | None:
    model_path = default_transformer_model_path(dataset)
    if not model_path.exists():
        return None
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = build_transformer_from_config(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return {
        "model": model,
        "config": checkpoint["config"],
        "metrics": checkpoint.get("metrics", {}),
    }


@lru_cache(maxsize=4)
def load_scaler(dataset: str = "FD001"):
    scaler_path = default_scaler_path(dataset)
    if not scaler_path.exists():
        return None
    return joblib.load(scaler_path)


def sensor_window_to_array(window: list[dict[str, float]], dataset: str = "FD001") -> np.ndarray:
    feature_names = feature_names_for_dataset(dataset)
    rows: list[list[float]] = []
    for row in window[-WINDOW_SIZE:]:
        flat_row = dict(row)
        settings = flat_row.get("settings")
        if isinstance(settings, dict):
            flat_row.update(settings)
        sensors = flat_row.get("sensors")
        if isinstance(sensors, dict):
            flat_row.update(sensors)
        rows.append([float(flat_row.get(feature, 0.0)) for feature in feature_names])

    if len(rows) < WINDOW_SIZE:
        padding = [[0.0] * len(feature_names) for _ in range(WINDOW_SIZE - len(rows))]
        rows = padding + rows

    values = np.asarray(rows, dtype=np.float32)
    non_padding = np.any(values != 0.0, axis=1)

    # Dashboard/WebSocket inputs are raw C-MAPSS sensor values. The saved model
    # was trained on MinMax-scaled values, so transform real rows and leave
    # front-padding zeros untouched.
    scaler = load_scaler(dataset)
    if scaler is not None and non_padding.any() and values[non_padding].max() > 1.5:
        raw_rows = pd.DataFrame(values[non_padding], columns=feature_names)
        values[non_padding] = scaler.transform(raw_rows)

    return values


def predict_rul_from_array(values: np.ndarray, dataset: str = "FD001") -> float | None:
    transformer_bundle = load_transformer_bundle(dataset)
    if transformer_bundle is not None:
        model = transformer_bundle["model"]
        model.eval()
        x = torch.from_numpy(values.reshape(1, *values.shape)).float()
        with torch.no_grad():
            prediction = float(model(x).item())
        return max(0.0, min(125.0, prediction))

    bundle = load_rul_bundle(dataset)
    if bundle is None:
        return None
    model = bundle["model"]
    x = values.reshape(1, -1)
    prediction = float(model.predict(x)[0])
    return max(0.0, min(125.0, prediction))


def predict_rul_with_model(window: list[dict[str, float]], dataset: str = "FD001") -> tuple[float, float] | None:
    transformer_bundle = load_transformer_bundle(dataset)
    if transformer_bundle is not None:
        values = sensor_window_to_array(window, dataset)
        model = transformer_bundle["model"]
        x = torch.from_numpy(values.reshape(1, *values.shape)).float()
        preds: list[float] = []
        model.train()
        with torch.no_grad():
            for _ in range(50):
                preds.append(float(model(x).item()))
        model.eval()
        preds_arr = np.clip(np.asarray(preds, dtype=np.float32), 0.0, 125.0)
        mean_prediction = float(preds_arr.mean())
        std_prediction = float(preds_arr.std(ddof=0))
        fallback_std = float(transformer_bundle.get("metrics", {}).get("val_rmse", 10.0))
        return round(mean_prediction, 2), round(max(std_prediction, fallback_std * 0.25), 2)

    bundle = load_rul_bundle(dataset)
    if bundle is None:
        return None

    values = sensor_window_to_array(window, dataset)
    prediction = predict_rul_from_array(values, dataset)
    if prediction is None:
        return None
    rmse_value = float(bundle.get("metrics", {}).get("val_rmse", 10.0))
    return round(prediction, 2), round(rmse_value, 2)


def default_anomaly_model_path(dataset: str = "FD001") -> Path:
    return project_root() / "models" / f"anomaly_isolation_{dataset_key(dataset)}.joblib"


def default_autoencoder_model_path(dataset: str = "FD001") -> Path:
    return project_root() / "models" / f"anomaly_autoencoder_{dataset_key(dataset)}.pt"


def default_rul_metrics_path(dataset: str = "FD001") -> Path:
    return project_root() / "models" / f"rul_baseline_{dataset_key(dataset)}_metrics.json"


def default_anomaly_metrics_path(dataset: str = "FD001") -> Path:
    return project_root() / "models" / f"anomaly_isolation_{dataset_key(dataset)}_metrics.json"


def default_autoencoder_metrics_path(dataset: str = "FD001") -> Path:
    return project_root() / "models" / f"anomaly_autoencoder_{dataset_key(dataset)}_metrics.json"


@lru_cache(maxsize=4)
def load_anomaly_bundle(dataset: str = "FD001") -> dict | None:
    model_path = default_anomaly_model_path(dataset)
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@lru_cache(maxsize=4)
def load_autoencoder_bundle(dataset: str = "FD001") -> dict | None:
    model_path = default_autoencoder_model_path(dataset)
    if not model_path.exists():
        return None
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = build_autoencoder_from_config(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return {
        "model": model,
        "config": checkpoint["config"],
        "metrics": checkpoint.get("metrics", {}),
    }


def predict_autoencoder_anomaly_score(window: list[dict[str, float]], threshold_scale: float = 0.18, dataset: str = "FD001") -> float | None:
    bundle = load_autoencoder_bundle(dataset)
    if bundle is None:
        return None
    values = sensor_window_to_array(window, dataset)
    model = bundle["model"]
    x = torch.from_numpy(values.reshape(1, *values.shape)).float()
    with torch.no_grad():
        recon = model(x)
        mse = float(torch.mean((recon - x) ** 2).item())
    threshold = float(bundle.get("metrics", {}).get("reconstruction_threshold", 1.0))
    score = threshold_scale * (mse / max(threshold, 1e-8))
    return round(max(0.0, min(0.6, score)), 4)


def integrated_gradients_attribution(window: list[dict[str, float]], dataset: str = "FD001", steps: int = 32) -> np.ndarray | None:
    bundle = load_transformer_bundle(dataset)
    if bundle is None:
        return None
    model = bundle["model"]
    model.eval()
    values = sensor_window_to_array(window, dataset)
    x = torch.from_numpy(values.reshape(1, *values.shape)).float()
    baseline = torch.zeros_like(x)
    total_gradients = torch.zeros_like(x)

    for alpha in torch.linspace(0.0, 1.0, steps):
        interpolated = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)
        output = model(interpolated).sum()
        gradients = torch.autograd.grad(output, interpolated)[0]
        total_gradients += gradients.detach()

    avg_gradients = total_gradients / float(steps)
    attribution = (x - baseline) * avg_gradients
    return attribution.squeeze(0).detach().cpu().numpy()


def attention_rollout_map(window: list[dict[str, float]], dataset: str = "FD001") -> np.ndarray | None:
    bundle = load_transformer_bundle(dataset)
    if bundle is None:
        return None
    model = bundle["model"]
    model.eval()
    values = sensor_window_to_array(window, dataset)
    x = torch.from_numpy(values.reshape(1, *values.shape)).float()
    with torch.no_grad():
        rollout = model.attention_rollout(x).squeeze(0).detach().cpu().numpy()
    token_importance = rollout.mean(axis=0)
    return token_importance / max(float(token_importance.max()), 1e-8)
