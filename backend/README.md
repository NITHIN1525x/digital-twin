# Backend

FastAPI backend for the digital-twin dashboard.

This first version provides simulated C-MAPSS-like telemetry and heuristic prediction endpoints so the React dashboard can run online. The next step is replacing the heuristic services with real preprocessing, trained PyTorch models, MLflow tracking, Captum explanations, and dataset streaming.

## Run

```powershell
cd "C:\Users\sagar\OneDrive\Desktop\SNP\digital-twin\backend"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Then run the frontend from the project root:

```powershell
cd "C:\Users\sagar\OneDrive\Desktop\SNP\digital-twin"
npm run dev
```
