from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.autoencoder_model import ConvAutoencoder1D
from app.experiment_tracking import log_mlflow_run


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def reconstruction_errors(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    errors: list[np.ndarray] = []
    loader = DataLoader(TensorDataset(torch.from_numpy(x).float()), batch_size=batch_size)
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            recon = model(batch_x)
            mse = torch.mean((recon - batch_x) ** 2, dim=(1, 2))
            errors.append(mse.detach().cpu().numpy())
    return np.concatenate(errors)


def main() -> None:
    project_root = default_project_root()
    parser = argparse.ArgumentParser(description="Train Conv1D autoencoder anomaly model on healthy C-MAPSS windows.")
    parser.add_argument("--dataset", choices=["FD001", "FD002", "FD003", "FD004"], default="FD001")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--model-out", type=Path, default=None)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--healthy-rul-min", type=float, default=100.0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    dataset_name = args.dataset.upper()
    dataset_key = dataset_name.lower()
    data_path = args.data or project_root / "data" / "processed" / f"{dataset_key}_windows.npz"
    model_out = args.model_out or project_root / "models" / f"anomaly_autoencoder_{dataset_key}.pt"
    metrics_out = args.metrics_out or project_root / "models" / f"anomaly_autoencoder_{dataset_key}_metrics.json"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = np.load(data_path, allow_pickle=True)
    x_train = dataset["X_train"].astype(np.float32)
    y_train = dataset["y_train"].astype(np.float32)
    x_test = dataset["X_test"].astype(np.float32)
    y_test = dataset["y_test"].astype(np.float32)

    healthy_mask = y_train >= args.healthy_rul_min
    if not healthy_mask.any():
        raise ValueError("No healthy windows found. Reduce --healthy-rul-min.")
    x_healthy = x_train[healthy_mask]

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_healthy).float()),
        batch_size=args.batch_size,
        shuffle=True,
    )
    config = {
        "input_dim": int(x_train.shape[2]),
        "window_size": int(x_train.shape[1]),
        "latent_channels": 32,
    }
    model = ConvAutoencoder1D(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.MSELoss()
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad(set_to_none=True)
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        row = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 7)}
        history.append(row)
        print(json.dumps(row))

    healthy_errors = reconstruction_errors(model, x_healthy, device, args.batch_size)
    threshold = float(np.quantile(healthy_errors, 0.95))
    test_errors = reconstruction_errors(model, x_test, device, args.batch_size)
    test_scores = np.clip(0.18 * (test_errors / max(threshold, 1e-8)), 0.0, 0.6)
    degraded_mask = y_test <= 30
    normal_mask = y_test > 30

    metrics = {
        "model": "Conv1D Autoencoder",
        "dataset": dataset_name,
        "healthy_rul_min": float(args.healthy_rul_min),
        "healthy_windows": int(len(x_healthy)),
        "test_windows": int(len(x_test)),
        "threshold_percentile": 95,
        "reconstruction_threshold": round(threshold, 8),
        "healthy_error_mean": round(float(healthy_errors.mean()), 8),
        "test_error_mean": round(float(test_errors.mean()), 8),
        "test_score_mean": round(float(test_scores.mean()), 4),
        "test_score_p95": round(float(np.quantile(test_scores, 0.95)), 4),
        "degraded_detection_rate_at_0.18": round(float((test_scores[degraded_mask] >= 0.18).mean()), 4) if degraded_mask.any() else None,
        "normal_false_positive_rate_at_0.18": round(float((test_scores[normal_mask] >= 0.18).mean()), 4) if normal_mask.any() else None,
        "history": history,
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": config, "metrics": metrics}, model_out)
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log_mlflow_run(
        experiment_name="cmapss-anomaly-autoencoder",
        run_name=f"autoencoder-{dataset_name.lower()}",
        params={"dataset": dataset_name, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, **config},
        metrics={key: value for key, value in metrics.items() if key != "history"},
        artifact_paths=[model_out, metrics_out],
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
