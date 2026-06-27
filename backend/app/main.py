from __future__ import annotations

import asyncio
from contextlib import suppress

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    AnomalyResponse,
    ExplainResponse,
    HeatmapResponse,
    RiskRequest,
    RiskResponse,
    RULResponse,
    SensorWindowRequest,
    WhatIfRequest,
)
from .services import (
    ANOMALY_THRESHOLD,
    explain_importance,
    predict_anomaly,
    predict_risk,
    predict_rul,
    timestep_heatmap,
)
from .cmapss_stream import engine_max_cycles, engine_reading, initial_reading


app = FastAPI(title="Digital Twin Predictive Maintenance API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict/rul", response_model=RULResponse)
async def rul_prediction(payload: SensorWindowRequest) -> RULResponse:
    rul_mean, rul_std = predict_rul(payload.window)
    return RULResponse(rul_mean=rul_mean, rul_std=rul_std)


@app.post("/predict/anomaly", response_model=AnomalyResponse)
async def anomaly_prediction(payload: SensorWindowRequest) -> AnomalyResponse:
    score = predict_anomaly(payload.window)
    return AnomalyResponse(anomaly_score=score, is_anomaly=score >= ANOMALY_THRESHOLD, threshold=ANOMALY_THRESHOLD)


@app.post("/predict/risk", response_model=RiskResponse)
async def risk_prediction(payload: RiskRequest) -> RiskResponse:
    return RiskResponse(failure_probability=predict_risk(payload.rul_mean, payload.anomaly_score))


@app.post("/explain", response_model=ExplainResponse)
async def explain(payload: SensorWindowRequest) -> ExplainResponse:
    return ExplainResponse(importance=explain_importance(payload.window))


@app.post("/explain/heatmap", response_model=HeatmapResponse)
async def heatmap(payload: SensorWindowRequest) -> HeatmapResponse:
    return HeatmapResponse(heatmap=timestep_heatmap(payload.window))


@app.post("/whatif")
async def whatif(payload: WhatIfRequest) -> dict:
    window = [dict(row) for row in payload.window]
    if window:
        window[-1].update(payload.modified_sensors)
    rul_mean, rul_std = predict_rul(window)
    anomaly_score = predict_anomaly(window)
    return {
        "rul_mean": rul_mean,
        "rul_std": rul_std,
        "anomaly_score": anomaly_score,
        "failure_probability": predict_risk(rul_mean, anomaly_score),
        "importance": explain_importance(window),
        "heatmap": timestep_heatmap(window),
    }


@app.get("/stream/init")
async def stream_init(engine_id: int = Query(0, ge=0)) -> dict:
    return initial_reading(engine_id)


@app.get("/experiments")
async def experiments() -> list[dict]:
    return [
        {"id": "run_001", "model": "Temporal Transformer", "valRmse": 12.43, "nasaScore": 247.8, "trainLoss": 0.0312, "lr": 0.001, "window": 30, "layers": 4},
        {"id": "run_002", "model": "Baseline LSTM", "valRmse": 18.67, "nasaScore": 412.3, "trainLoss": 0.0541, "lr": 0.001, "window": 30, "layers": 2},
        {"id": "run_003", "model": "Federated FedAvg", "valRmse": 14.21, "nasaScore": 289.3, "trainLoss": 0.0388, "lr": 0.0005, "window": 30, "layers": 4},
    ]


@app.get("/federated")
async def federated() -> dict:
    return {
        "centralized": {"rmse": 12.43, "nasaScore": 247.8, "epochs": 80},
        "federated": {"rmse": 14.21, "nasaScore": 289.3, "epochs": 80, "clients": 3},
        "sota": {"rmse": 11.4, "nasaScore": 216.0, "label": "Reference benchmark"},
    }


@app.websocket("/stream")
async def stream(websocket: WebSocket) -> None:
    await websocket.accept()
    state = {"engine_id": 0, "cycle": 1, "delay_ms": 600, "running": True}

    async def sender() -> None:
        while True:
            if state["running"]:
                engine_id = int(state["engine_id"])
                max_cycles = engine_max_cycles(engine_id)
                await websocket.send_json(engine_reading(engine_id, int(state["cycle"])))
                state["cycle"] = 1 if state["cycle"] >= max_cycles else state["cycle"] + 1
            await asyncio.sleep(max(50, int(state["delay_ms"])) / 1000)

    send_task = asyncio.create_task(sender())
    try:
        while True:
            message = await websocket.receive_json()
            action = message.get("action")
            if action == "start":
                state["engine_id"] = int(message.get("engine_id", state["engine_id"]))
                state["delay_ms"] = int(message.get("delay_ms", state["delay_ms"]))
                state["running"] = True
            elif action == "stop":
                state["running"] = False
            elif action == "reset":
                state["engine_id"] = int(message.get("engine_id", state["engine_id"]))
                state["cycle"] = 1
                state["running"] = False
    except WebSocketDisconnect:
        pass
    finally:
        send_task.cancel()
        with suppress(asyncio.CancelledError):
            await send_task
