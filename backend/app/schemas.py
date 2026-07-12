from pydantic import BaseModel, Field


class SensorWindowRequest(BaseModel):
    window: list[dict[str, float]] = Field(..., min_length=1)
    dataset: str = "FD001"


class RiskRequest(BaseModel):
    rul_mean: float
    anomaly_score: float


class WhatIfRequest(BaseModel):
    window: list[dict[str, float]] = Field(..., min_length=1)
    modified_sensors: dict[str, float] = Field(default_factory=dict)
    dataset: str = "FD001"


class RULResponse(BaseModel):
    rul_mean: float
    rul_std: float


class AnomalyResponse(BaseModel):
    anomaly_score: float
    is_anomaly: bool
    threshold: float


class RiskResponse(BaseModel):
    failure_probability: float


class ExplainResponse(BaseModel):
    importance: dict[str, float]


class HeatmapResponse(BaseModel):
    heatmap: list[list[float]]
