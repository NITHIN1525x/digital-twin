from __future__ import annotations

import math
from statistics import mean

from .model_registry import predict_rul_with_model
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


def predict_rul(window: list[dict[str, float]]) -> tuple[float, float]:
    model_prediction = predict_rul_with_model(window)
    if model_prediction is not None:
        return model_prediction

    degradation = estimate_degradation(window)
    rul = max(0.0, min(125.0, 125.0 * (1.0 - degradation)))
    uncertainty = 4.0 + degradation * 18.0 + max(0, 30 - len(window)) * 0.18
    return round(rul, 2), round(uncertainty, 2)


def predict_anomaly(window: list[dict[str, float]]) -> float:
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


def explain_importance(window: list[dict[str, float]]) -> dict[str, float]:
    latest = _latest(window)
    raw = {sensor: _sensor_deviation(sensor, latest.get(sensor, 0.0)) + 0.002 for sensor in SENSOR_NAMES}
    total = sum(raw.values()) or 1.0
    return {sensor: round(value / total, 4) for sensor, value in raw.items()}


def timestep_heatmap(window: list[dict[str, float]]) -> list[list[float]]:
    padded = list(window)[-30:]
    if len(padded) < 30:
        baseline = {sensor: (SENSOR_RANGES[sensor][0] + SENSOR_RANGES[sensor][1]) / 2 for sensor in SENSOR_NAMES}
        padded = [baseline for _ in range(30 - len(padded))] + padded

    rows: list[list[float]] = []
    for index, row in enumerate(padded):
        time_weight = (index + 1) / 30
        values = [_sensor_deviation(sensor, row.get(sensor, 0.0)) * time_weight for sensor in SENSOR_NAMES]
        peak = max(values) or 1.0
        rows.append([round(value / peak, 3) for value in values])
    return rows
