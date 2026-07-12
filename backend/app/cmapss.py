from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


WINDOW_SIZE = 30
RUL_CAP = 125

INDEX_COLUMNS = ["unit", "cycle"]
SETTING_COLUMNS = ["setting1", "setting2", "setting3"]
SENSOR_COLUMNS = [f"s{i}" for i in range(1, 22)]
ALL_COLUMNS = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS

FD001_DROPPED_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
FD001_ACTIVE_SENSORS = [sensor for sensor in SENSOR_COLUMNS if sensor not in FD001_DROPPED_SENSORS]
DATASETS = ["FD001", "FD002", "FD003", "FD004"]
MULTI_CONDITION_DATASETS = {"FD002", "FD004"}


def read_cmapss_file(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=ALL_COLUMNS)


def add_train_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    output = df.copy()
    max_cycle = output.groupby("unit")["cycle"].transform("max")
    output["rul"] = (max_cycle - output["cycle"]).clip(upper=cap)
    return output


def add_test_rul(df: pd.DataFrame, rul_path: Path, cap: int = RUL_CAP) -> pd.DataFrame:
    output = df.copy()
    final_rul = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["final_rul"])
    max_cycle = output.groupby("unit")["cycle"].transform("max")
    final_rul_by_unit = final_rul["final_rul"].to_dict()
    output["final_rul"] = output["unit"].map(lambda unit: final_rul_by_unit[int(unit) - 1])
    output["rul"] = (output["final_rul"] + max_cycle - output["cycle"]).clip(upper=cap)
    return output.drop(columns=["final_rul"])


def make_window(values: np.ndarray, end_index: int, window_size: int = WINDOW_SIZE) -> np.ndarray:
    start_index = max(0, end_index - window_size + 1)
    window = values[start_index : end_index + 1]
    if len(window) < window_size:
        padding = np.zeros((window_size - len(window), values.shape[1]), dtype=np.float32)
        window = np.vstack([padding, window])
    return window.astype(np.float32)


def make_train_windows(df: pd.DataFrame, feature_columns: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    windows: list[np.ndarray] = []
    labels: list[float] = []
    units: list[int] = []

    for unit, engine_df in df.groupby("unit", sort=True):
        features = engine_df[feature_columns].to_numpy(dtype=np.float32)
        ruls = engine_df["rul"].to_numpy(dtype=np.float32)
        for end_index in range(len(engine_df)):
            windows.append(make_window(features, end_index))
            labels.append(float(ruls[end_index]))
            units.append(int(unit))

    return np.stack(windows), np.asarray(labels, dtype=np.float32), np.asarray(units, dtype=np.int32)


def make_test_windows(df: pd.DataFrame, feature_columns: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    windows: list[np.ndarray] = []
    labels: list[float] = []
    units: list[int] = []

    for unit, engine_df in df.groupby("unit", sort=True):
        features = engine_df[feature_columns].to_numpy(dtype=np.float32)
        windows.append(make_window(features, len(engine_df) - 1))
        labels.append(float(engine_df["rul"].iloc[-1]))
        units.append(int(unit))

    return np.stack(windows), np.asarray(labels, dtype=np.float32), np.asarray(units, dtype=np.int32)


def detect_near_constant_sensors(train_df: pd.DataFrame, threshold: float = 1e-8) -> list[str]:
    variances = train_df[SENSOR_COLUMNS].var(axis=0)
    return [sensor for sensor, variance in variances.items() if float(variance) <= threshold]


def feature_columns_for_dataset(dataset: str, train_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    dataset = dataset.upper()
    dropped_sensors = FD001_DROPPED_SENSORS if dataset == "FD001" else detect_near_constant_sensors(train_df)
    active_sensors = [sensor for sensor in SENSOR_COLUMNS if sensor not in dropped_sensors]
    feature_columns = active_sensors.copy()

    # Multi-condition subsets need operating settings so one scaler/model can
    # distinguish the operating regime before learning degradation behavior.
    if dataset in MULTI_CONDITION_DATASETS:
        feature_columns = SETTING_COLUMNS + feature_columns

    return feature_columns, dropped_sensors


def output_prefix(dataset: str) -> str:
    return dataset.lower()


def preprocess_dataset(raw_dir: Path, processed_dir: Path, dataset: str) -> dict:
    dataset = dataset.upper()
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported dataset {dataset}. Expected one of: {', '.join(DATASETS)}")

    train_path = raw_dir / f"train_{dataset}.txt"
    test_path = raw_dir / f"test_{dataset}.txt"
    rul_path = raw_dir / f"RUL_{dataset}.txt"

    missing = [path for path in [train_path, test_path, rul_path] if not path.exists()]
    if missing:
        missing_names = ", ".join(path.name for path in missing)
        raise FileNotFoundError(f"Missing C-MAPSS {dataset} files: {missing_names}")

    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df = add_train_rul(read_cmapss_file(train_path))
    test_df = add_test_rul(read_cmapss_file(test_path), rul_path)
    feature_columns, dropped_sensors = feature_columns_for_dataset(dataset, train_df)
    active_sensors = [column for column in feature_columns if column in SENSOR_COLUMNS]

    scaler = MinMaxScaler()
    train_df[feature_columns] = scaler.fit_transform(train_df[feature_columns])
    test_df[feature_columns] = scaler.transform(test_df[feature_columns])

    x_train, y_train, train_units = make_train_windows(train_df, feature_columns)
    x_test, y_test, test_units = make_test_windows(test_df, feature_columns)

    prefix = output_prefix(dataset)
    output_path = processed_dir / f"{prefix}_windows.npz"
    np.savez_compressed(
        output_path,
        X_train=x_train,
        y_train=y_train,
        train_units=train_units,
        X_test=x_test,
        y_test=y_test,
        test_units=test_units,
        sensor_names=np.asarray(active_sensors),
        feature_names=np.asarray(feature_columns),
    )

    scaler_path = processed_dir / f"{prefix}_minmax_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    metadata = {
        "dataset": dataset,
        "window_size": WINDOW_SIZE,
        "rul_cap": RUL_CAP,
        "multi_condition": dataset in MULTI_CONDITION_DATASETS,
        "dropped_sensors": dropped_sensors,
        "active_sensors": active_sensors,
        "feature_columns": feature_columns,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_units": int(train_df["unit"].nunique()),
        "test_units": int(test_df["unit"].nunique()),
        "train_windows": int(len(x_train)),
        "test_windows": int(len(x_test)),
        "window_shape": list(x_train.shape[1:]),
        "output": str(output_path),
        "scaler": str(scaler_path),
    }
    metadata_path = processed_dir / f"{prefix}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def preprocess_fd001(raw_dir: Path, processed_dir: Path) -> dict:
    return preprocess_dataset(raw_dir, processed_dir, "FD001")


def preprocess_all(raw_dir: Path, processed_dir: Path, datasets: list[str] | None = None) -> list[dict]:
    selected = datasets or DATASETS
    return [preprocess_dataset(raw_dir, processed_dir, dataset) for dataset in selected]
