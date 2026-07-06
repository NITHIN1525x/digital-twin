from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


def flatten_windows(x: np.ndarray) -> np.ndarray:
    return x.reshape(x.shape[0], -1)


def main() -> None:
    project_root = default_project_root()
    parser = argparse.ArgumentParser(description="Train FD001 anomaly baseline model.")
    parser.add_argument("--data", type=Path, default=project_root / "data" / "processed" / "fd001_windows.npz")
    parser.add_argument("--model-out", type=Path, default=project_root / "models" / "anomaly_isolation_fd001.joblib")
    parser.add_argument("--metrics-out", type=Path, default=project_root / "models" / "anomaly_isolation_fd001_metrics.json")
    parser.add_argument("--healthy-rul-min", type=float, default=100.0)
    args = parser.parse_args()

    dataset = np.load(args.data, allow_pickle=True)
    x_train = flatten_windows(dataset["X_train"])
    y_train = dataset["y_train"]
    x_test = flatten_windows(dataset["X_test"])
    y_test = dataset["y_test"]

    healthy_mask = y_train >= args.healthy_rul_min
    if not healthy_mask.any():
        raise ValueError("No healthy windows found. Reduce --healthy-rul-min.")

    x_healthy = x_train[healthy_mask]
    model = IsolationForest(
        n_estimators=300,
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_healthy)

    healthy_raw = np.maximum(0.0, -model.decision_function(x_healthy))
    raw_q50 = float(np.quantile(healthy_raw, 0.5))
    raw_q95 = float(np.quantile(healthy_raw, 0.95))
    raw_q99 = float(np.quantile(healthy_raw, 0.99))
    raw_threshold = max(raw_q95, raw_q99 * 0.5, 1e-3)

    test_raw = np.maximum(0.0, -model.decision_function(x_test))
    test_score = np.clip(0.18 * (test_raw / raw_threshold), 0.0, 0.6)
    degraded_mask = y_test <= 30
    normal_mask = y_test > 30

    metrics = {
        "model": "IsolationForest baseline",
        "dataset": "FD001",
        "healthy_rul_min": float(args.healthy_rul_min),
        "healthy_windows": int(len(x_healthy)),
        "test_windows": int(len(x_test)),
        "raw_score_q50": round(raw_q50, 6),
        "raw_score_q95": round(raw_q95, 6),
        "raw_score_q99": round(raw_q99, 6),
        "raw_threshold": round(raw_threshold, 6),
        "test_score_mean": round(float(test_score.mean()), 4),
        "test_score_p95": round(float(np.quantile(test_score, 0.95)), 4),
        "degraded_detection_rate_at_0.18": round(float((test_score[degraded_mask] >= 0.18).mean()), 4) if degraded_mask.any() else None,
        "normal_false_positive_rate_at_0.18": round(float((test_score[normal_mask] >= 0.18).mean()), 4) if normal_mask.any() else None,
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "calibration": {
            "raw_threshold": raw_threshold,
            "raw_q50": raw_q50,
            "raw_q99": raw_q99,
        },
        "metrics": metrics,
    }
    joblib.dump(bundle, args.model_out)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
