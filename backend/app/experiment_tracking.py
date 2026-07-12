from __future__ import annotations

from pathlib import Path
from typing import Any


def log_mlflow_run(
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    artifact_paths: list[Path] | None = None,
) -> bool:
    """Log to MLflow when mlflow is installed; otherwise stay a no-op.

    This keeps local setup lightweight while making the training scripts ready
    for `pip install mlflow` without changing code.
    """
    try:
        import mlflow
    except ImportError:
        return False

    project_root = Path(__file__).resolve().parents[2]
    mlflow.set_tracking_uri((project_root / "mlruns").as_uri())
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                mlflow.log_metric(key, float(value))
        for artifact_path in artifact_paths or []:
            if artifact_path.exists():
                mlflow.log_artifact(str(artifact_path))
    return True
