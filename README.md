# AI-Powered Multimodal Spatiotemporal Digital Twin for Predictive Maintenance

This project is a software-based digital twin for turbofan predictive maintenance using the NASA C-MAPSS dataset. It streams engine telemetry from dataset rows, predicts Remaining Useful Life (RUL), detects anomalies, estimates risk, explains predictions, and visualizes component health in a React + Three.js dashboard.

## Current Capabilities

- Real NASA C-MAPSS data support for FD001, FD002, FD003, and FD004
- 30-cycle sliding-window preprocessing with RUL capping at 125 cycles
- Dataset-specific MinMax scaling fitted only on training data
- FastAPI REST and WebSocket backend
- React dashboard with live charts, gauges, what-if simulation, and 3D engine visualization
- PyTorch Temporal Transformer RUL models for FD001-FD004
- PyTorch Conv1D autoencoder anomaly models for FD001-FD004
- MC Dropout-style inference for RUL uncertainty
- Integrated Gradients-style feature attribution from the Transformer
- Attention rollout-style timestep weighting from Transformer self-attention
- FedAvg-style federated simulation across engine-client shards
- Baseline scikit-learn RUL/anomaly artifacts retained for comparison

## Project Structure

```text
digital-twin/
  backend/
    app/
      main.py                 FastAPI app and API routes
      cmapss.py               C-MAPSS preprocessing utilities
      cmapss_stream.py        Dataset-backed telemetry streaming
      transformer_model.py    Temporal Transformer RUL model
      autoencoder_model.py    Conv1D anomaly autoencoder
      model_registry.py       Model/scaler loading and inference helpers
      services.py             Prediction, anomaly, risk, and XAI logic
    scripts/
      preprocess_cmapss.py
      train_rul_transformer.py
      train_anomaly_autoencoder.py
      federated_fd_clients.py
  data/
    raw/CMaps/                NASA C-MAPSS raw files
    processed/                Windowed arrays, scalers, metadata
  models/                     Trained model artifacts and metrics
  src/                        React dashboard
```

## Run Backend

```powershell
cd "C:\Users\sagar\OneDrive\Desktop\SNP\digital-twin\backend"
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Backend docs:

```text
http://127.0.0.1:8000/docs
```

## Run Frontend

```powershell
cd "C:\Users\sagar\OneDrive\Desktop\SNP\digital-twin"
npm run dev
```

Open:

```text
http://localhost:5173
```

## Useful API Checks

```text
GET http://127.0.0.1:8000/health
GET http://127.0.0.1:8000/datasets
GET http://127.0.0.1:8000/stream/init?engine_id=0&dataset=FD004
GET http://127.0.0.1:8000/experiments
GET http://127.0.0.1:8000/federated
```

## Preprocess Data

```powershell
cd "C:\Users\sagar\OneDrive\Desktop\SNP\digital-twin"
backend\.venv\Scripts\python.exe backend\scripts\preprocess_cmapss.py --dataset all
```

Output examples:

```text
data/processed/fd001_windows.npz
data/processed/fd002_windows.npz
data/processed/fd003_windows.npz
data/processed/fd004_windows.npz
```

## Train Models

Train a Transformer RUL model:

```powershell
backend\.venv\Scripts\python.exe backend\scripts\train_rul_transformer.py --dataset FD001 --epochs 10
```

Train an anomaly autoencoder:

```powershell
backend\.venv\Scripts\python.exe backend\scripts\train_anomaly_autoencoder.py --dataset FD001 --epochs 10
```

Run federated simulation:

```powershell
backend\.venv\Scripts\python.exe backend\scripts\federated_fd_clients.py
```

## Current Results

Representative metrics from saved artifacts:

| Dataset | Transformer Test RMSE | Transformer NASA Score |
|---|---:|---:|
| FD001 | 14.4074 | 368.3201 |
| FD002 | 20.2061 | 3187.7783 |
| FD003 | 16.5353 | 1131.7086 |
| FD004 | 24.9527 | 16157.0127 |

| Dataset | Autoencoder Degraded Detection | Normal False Positive |
|---|---:|---:|
| FD001 | 84.00% | 9.33% |
| FD002 | 6.56% | 7.07% |
| FD003 | 100.00% | 18.75% |
| FD004 | 5.66% | 6.67% |

FD002 and FD003 were fine-tuned with validation-RMSE checkpoint selection. FD004 improved slightly on RMSE, but its NASA Score is weaker than the earlier checkpoint, so it should still be tuned before claiming SOTA performance.

## Resume Summary

Built an AI-powered digital twin for turbofan predictive maintenance using NASA C-MAPSS, with FastAPI model-serving APIs, real-time WebSocket telemetry simulation, React/Three.js dashboard, Transformer-based RUL prediction, Conv1D autoencoder anomaly detection, uncertainty estimation, what-if analysis, and federated-learning simulation.

## Known Limitations

- FD004 model quality still needs more tuning and longer training.
- MLflow logging hooks are optional and activate only if `mlflow` is installed.
- Attention rollout uses exposed Transformer self-attention from PyTorch layers and is best treated as an interpretability aid, not a formal causal explanation.
- The frontend still has some visual/text polish work and a large bundle warning from Vite.
