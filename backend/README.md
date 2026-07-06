# Backend

FastAPI backend for the digital-twin dashboard.

This backend now uses FD001 data preprocessing + trained model artifacts for:
- RUL prediction (`HistGradientBoostingRegressor`)
- anomaly scoring (`IsolationForest`)
- model-driven sensor attribution and timestep heatmaps
- dataset-backed streaming from NASA C-MAPSS test units

## Run

```powershell
cd "C:\Users\sagar\OneDrive\Desktop\SNP\digital-twin\backend"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Train / refresh model artifacts

From `backend/` after activating `.venv`:

```powershell
python scripts\preprocess_cmapss.py
python scripts\train_rul_baseline.py
python scripts\train_anomaly_baseline.py
```

Then run the frontend from the project root:

```powershell
cd "C:\Users\sagar\OneDrive\Desktop\SNP\digital-twin"
npm run dev
```
