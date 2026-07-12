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

from app.metrics import nasa_score, rmse
from app.experiment_tracking import log_mlflow_run
from app.transformer_model import TemporalTransformerRUL


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def engine_split(units: np.ndarray, val_ratio: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    unique_units = np.unique(units)
    val_count = max(1, int(round(len(unique_units) * val_ratio)))
    val_units = unique_units[-val_count:]
    return ~np.isin(units, val_units), np.isin(units, val_units)


def predict(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    loader = DataLoader(TensorDataset(torch.from_numpy(x).float()), batch_size=batch_size)
    with torch.no_grad():
        for (batch_x,) in loader:
            y = model(batch_x.to(device)).detach().cpu().numpy()
            preds.append(y)
    return np.clip(np.concatenate(preds), 0, 125)


def main() -> None:
    project_root = default_project_root()
    parser = argparse.ArgumentParser(description="Train Temporal Transformer RUL model on a C-MAPSS subset.")
    parser.add_argument("--dataset", choices=["FD001", "FD002", "FD003", "FD004"], default="FD001")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--model-out", type=Path, default=None)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument(
        "--selection-metric",
        choices=["rmse", "nasa"],
        default="rmse",
        help="Validation metric used to choose the saved checkpoint.",
    )
    args = parser.parse_args()
    dataset_name = args.dataset.upper()
    dataset_key = dataset_name.lower()
    data_path = args.data or project_root / "data" / "processed" / f"{dataset_key}_windows.npz"
    model_out = args.model_out or project_root / "models" / f"rul_transformer_{dataset_key}.pt"
    metrics_out = args.metrics_out or project_root / "models" / f"rul_transformer_{dataset_key}_metrics.json"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = np.load(data_path, allow_pickle=True)
    x_train = dataset["X_train"].astype(np.float32)
    y_train = dataset["y_train"].astype(np.float32)
    train_units = dataset["train_units"]
    x_test = dataset["X_test"].astype(np.float32)
    y_test = dataset["y_test"].astype(np.float32)
    sensor_names = [str(sensor) for sensor in dataset["sensor_names"]]
    feature_source = dataset["feature_names"] if "feature_names" in dataset.files else dataset["sensor_names"]
    feature_names = [str(feature) for feature in feature_source]

    train_mask, val_mask = engine_split(train_units)
    x_fit, y_fit = x_train[train_mask], y_train[train_mask]
    x_val, y_val = x_train[val_mask], y_train[val_mask]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_fit).float(), torch.from_numpy(y_fit).float()),
        batch_size=args.batch_size,
        shuffle=True,
    )

    config = {
        "input_dim": int(x_train.shape[2]),
        "window_size": int(x_train.shape[1]),
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
    }
    model = TemporalTransformerRUL(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.HuberLoss(delta=10.0)

    history: list[dict] = []
    best_state = None
    best_score = float("inf")
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        scheduler.step()
        val_pred = predict(model, x_val, device)
        val_rmse = rmse(y_val, val_pred)
        val_score = nasa_score(y_val, val_pred)
        row = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(losses)), 6),
            "val_rmse": round(val_rmse, 4),
            "val_nasa_score": round(val_score, 4),
            "lr": round(float(scheduler.get_last_lr()[0]), 8),
        }
        history.append(row)
        print(json.dumps(row), flush=True)

        selection_score = val_rmse if args.selection_metric == "rmse" else val_score
        if selection_score < best_score:
            best_score = selection_score
            best_epoch = epoch
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_pred = predict(model, x_val, device)
    test_pred = predict(model, x_test, device)
    metrics = {
        "model": "TemporalTransformerRUL",
        "dataset": dataset_name,
        "best_epoch": int(best_epoch),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "selection_metric": args.selection_metric,
        "device": str(device),
        "window_size": int(x_train.shape[1]),
        "features": int(x_train.shape[2]),
        "train_windows": int(train_mask.sum()),
        "val_windows": int(val_mask.sum()),
        "test_windows": int(len(x_test)),
        "val_rmse": round(rmse(y_val, val_pred), 4),
        "val_nasa_score": round(nasa_score(y_val, val_pred), 4),
        "test_rmse": round(rmse(y_test, test_pred), 4),
        "test_nasa_score": round(nasa_score(y_test, test_pred), 4),
        "sensor_names": sensor_names,
        "feature_names": feature_names,
        "history": history,
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": config, "metrics": metrics}, model_out)
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log_mlflow_run(
        experiment_name="cmapss-rul-transformer",
        run_name=f"transformer-{dataset_name.lower()}",
        params={"dataset": dataset_name, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, **config},
        metrics={key: value for key, value in metrics.items() if key != "history"},
        artifact_paths=[model_out, metrics_out],
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
