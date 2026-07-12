from __future__ import annotations

import math
from statistics import mean

import numpy as np

from .cmapss import FD001_ACTIVE_SENSORS
from .model_registry import (
    attention_rollout_map,
    feature_names_for_dataset,
    integrated_gradients_attribution,
    load_anomaly_bundle,
    predict_autoencoder_anomaly_score,
    predict_rul_from_array,
    predict_rul_with_model,
    sensor_window_to_array,
)
from .simulation import SENSOR_NAMES, SENSOR_RANGES


ANOMALY_THRESHOLD = 0.18


def _sensor_deviation(sensor: str, value: float) -> float:
    low, high = SENSOR_RANGES[sensor]
    span = max(high - low, 1.0)
    nominal = (low + high) / 2
    return abs(value - nominal) / span


def _latest(window: list[dict[str, float]]) -> dict[str, float]:
    return window[-1] if window else {}


def estimate_degradation(window: list[dict[str, float]]) -> float:
    latest = _latest(window)
    deviations = [_sensor_deviation(sensor, latest.get(sensor, 0.0)) for sensor in SENSOR_NAMES]
    recent_weight = min(len(window), 30) / 30
    return max(0.0, min(1.0, mean(deviations) * 2.4 + (1 - recent_weight) * 0.05))


def predict_rul(window: list[dict[str, float]], dataset: str = "FD001") -> tuple[float, float]:
    model_prediction = predict_rul_with_model(window, dataset)
    if model_prediction is not None:
        return model_prediction

    degradation = estimate_degradation(window)
    rul = max(0.0, min(125.0, 125.0 * (1.0 - degradation)))
    uncertainty = 4.0 + degradation * 18.0 + max(0, 30 - len(window)) * 0.18
    return round(rul, 2), round(uncertainty, 2)


def predict_anomaly(window: list[dict[str, float]], dataset: str = "FD001") -> float:
    autoencoder_score = predict_autoencoder_anomaly_score(window, threshold_scale=ANOMALY_THRESHOLD, dataset=dataset)
    if autoencoder_score is not None:
        return autoencoder_score

    model_bundle = load_anomaly_bundle(dataset)
    if model_bundle is not None:
        values = sensor_window_to_array(window, dataset).reshape(1, -1)
        model = model_bundle["model"]
        calibration = model_bundle["calibration"]
        raw_score = float(max(0.0, -model.decision_function(values)[0]))
        raw_threshold = float(calibration.get("raw_threshold", 1.0))
        denom = max(raw_threshold, 1e-6)
        score = ANOMALY_THRESHOLD * (raw_score / denom)
        return round(max(0.0, min(0.6, score)), 4)

    latest = _latest(window)
    deviations = [_sensor_deviation(sensor, latest.get(sensor, 0.0)) for sensor in SENSOR_NAMES]
    trend = 0.0
    if len(window) >= 2:
        previous = window[-2]
        deltas = [
            abs(latest.get(sensor, 0.0) - previous.get(sensor, 0.0)) / max(SENSOR_RANGES[sensor][1] - SENSOR_RANGES[sensor][0], 1.0)
            for sensor in SENSOR_NAMES
        ]
        trend = mean(deltas)
    score = mean(deviations) * 0.85 + trend * 0.65
    return round(max(0.0, min(0.6, score)), 4)


def predict_risk(rul_mean: float, anomaly_score: float) -> float:
    rul_component = max(0.0, min(1.0, (125.0 - rul_mean) / 125.0))
    anomaly_component = max(0.0, min(1.0, anomaly_score / ANOMALY_THRESHOLD))
    fused = 0.62 * rul_component + 0.38 * anomaly_component
    probability = 1 / (1 + math.exp(-7.0 * (fused - 0.52)))
    return round(probability, 4)


def explain_importance(window: list[dict[str, float]], dataset: str = "FD001") -> dict[str, float]:
    attribution = integrated_gradients_attribution(window, dataset)
    if attribution is not None:
        feature_names = feature_names_for_dataset(dataset)
        scores = np.abs(attribution).sum(axis=0)
        total = float(scores.sum()) or 1.0
        return {feature: round(float(score / total), 4) for feature, score in zip(feature_names, scores)}

    values = sensor_window_to_array(window, dataset)
    baseline_pred = predict_rul_from_array(values, dataset)
    if baseline_pred is not None:
        impacts: dict[str, float] = {}
        epsilon = 0.04
        feature_names = feature_names_for_dataset(dataset)
        for feature_index, feature in enumerate(feature_names):
            perturbed = values.copy()
            perturbed[:, feature_index] = np.clip(perturbed[:, feature_index] + epsilon, 0.0, 1.0)
            perturbed_pred = predict_rul_from_array(perturbed, dataset)
            if perturbed_pred is None:
                impacts[feature] = 0.002
            else:
                impacts[feature] = abs(perturbed_pred - baseline_pred) + 0.002
        total = sum(impacts.values()) or 1.0
        return {feature: round(value / total, 4) for feature, value in impacts.items()}

    latest = _latest(window)
    raw = {sensor: _sensor_deviation(sensor, latest.get(sensor, 0.0)) + 0.002 for sensor in SENSOR_NAMES}
    total = sum(raw.values()) or 1.0
    return {sensor: round(value / total, 4) for sensor, value in raw.items()}


def timestep_heatmap(window: list[dict[str, float]], dataset: str = "FD001") -> list[list[float]]:
    attribution = integrated_gradients_attribution(window, dataset)
    rollout = attention_rollout_map(window, dataset)
    if attribution is not None:
        heatmap = np.abs(attribution)
        if rollout is not None:
            heatmap = heatmap * rollout.reshape(-1, 1)
        peak = float(heatmap.max()) or 1.0
        return [[round(float(value / peak), 3) for value in row] for row in heatmap]

    sensor_weights = explain_importance(window, dataset)
    padded = list(window)[-30:]
    if len(padded) < 30:
        baseline = {sensor: (SENSOR_RANGES[sensor][0] + SENSOR_RANGES[sensor][1]) / 2 for sensor in SENSOR_NAMES}
        padded = [baseline for _ in range(30 - len(padded))] + padded
    rows: list[list[float]] = []
    for index, row in enumerate(padded):
        time_weight = (index + 1) / 30
        values = [
            _sensor_deviation(sensor, row.get(sensor, 0.0)) * sensor_weights.get(sensor, 0.0) * time_weight
            for sensor in SENSOR_NAMES
        ]
        peak = max(values) or 1.0
        rows.append([round(value / peak, 3) for value in values])
    return rows
