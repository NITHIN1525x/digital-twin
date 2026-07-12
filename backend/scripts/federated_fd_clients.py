from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.metrics import nasa_score, rmse


DATASETS = ["FD001", "FD002", "FD003", "FD004"]


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def flatten(x: np.ndarray) -> np.ndarray:
    return x.reshape(x.shape[0], -1)


def fit_client(x: np.ndarray, y: np.ndarray, seed: int) -> SGDRegressor:
    model = make_pipeline(
        StandardScaler(),
        SGDRegressor(loss="huber", penalty="l2", alpha=1e-4, max_iter=1500, random_state=seed, tol=1e-3),
    )
    model.fit(x, y)
    return model


def average_clients(clients: list, weights: list[int]):
    template = clients[0]
    total = float(sum(weights))
    avg_coef = sum(client[-1].coef_ * (weight / total) for client, weight in zip(clients, weights))
    avg_intercept = sum(client[-1].intercept_ * (weight / total) for client, weight in zip(clients, weights))
    template[-1].coef_ = avg_coef
    template[-1].intercept_ = avg_intercept
    return template


def split_unit_clients(units: np.ndarray, num_clients: int) -> list[np.ndarray]:
    unit_groups = np.array_split(np.unique(units), num_clients)
    return [np.isin(units, unit_group) for unit_group in unit_groups if len(unit_group)]


def main() -> None:
    project_root = default_project_root()
    parser = argparse.ArgumentParser(description="Simulate FedAvg across engine-client shards for FD001-FD004.")
    parser.add_argument("--processed-dir", type=Path, default=project_root / "data" / "processed")
    parser.add_argument("--model-out", type=Path, default=project_root / "models" / "federated_sgd_fd_clients.joblib")
    parser.add_argument("--metrics-out", type=Path, default=project_root / "models" / "federated_sgd_fd_clients_metrics.json")
    parser.add_argument("--clients-per-dataset", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    federated_models = {}
    aggregate_metrics = {
        "model": "FedAvg SGDRegressor simulation",
        "clients_per_dataset": int(args.clients_per_dataset),
        "datasets": [],
    }
    for index, dataset_name in enumerate(DATASETS):
        data = np.load(args.processed_dir / f"{dataset_name.lower()}_windows.npz", allow_pickle=True)
        x_train = flatten(data["X_train"].astype(np.float32))
        y_train = data["y_train"].astype(np.float32)
        train_units = data["train_units"]
        x_test = flatten(data["X_test"].astype(np.float32))
        y_test = data["y_test"].astype(np.float32)

        clients = []
        weights = []
        client_metrics = []
        for client_index, mask in enumerate(split_unit_clients(train_units, args.clients_per_dataset), start=1):
            client = fit_client(x_train[mask], y_train[mask], args.seed + index * 10 + client_index)
            client_pred = np.clip(client.predict(x_test), 0, 125)
            clients.append(client)
            weights.append(int(mask.sum()))
            client_metrics.append(
                {
                    "client": client_index,
                    "train_windows": int(mask.sum()),
                    "test_rmse": round(rmse(y_test, client_pred), 4),
                    "test_nasa_score": round(nasa_score(y_test, client_pred), 4),
                }
            )

        fed_model = average_clients(clients, weights)
        federated_models[dataset_name] = fed_model
        pred = np.clip(fed_model.predict(x_test), 0, 125)
        aggregate_metrics["datasets"].append(
            {
                "dataset": dataset_name,
                "fedavg_rmse": round(rmse(y_test, pred), 4),
                "fedavg_nasa_score": round(nasa_score(y_test, pred), 4),
                "clients": client_metrics,
            }
        )

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": federated_models, "metrics": aggregate_metrics}, args.model_out)
    args.metrics_out.write_text(json.dumps(aggregate_metrics, indent=2), encoding="utf-8")
    print(json.dumps(aggregate_metrics, indent=2))


if __name__ == "__main__":
    main()
