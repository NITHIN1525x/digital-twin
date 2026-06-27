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


def preprocess_fd001(raw_dir: Path, processed_dir: Path) -> dict:
    train_path = raw_dir / "train_FD001.txt"
    test_path = raw_dir / "test_FD001.txt"
    rul_path = raw_dir / "RUL_FD001.txt"

    missing = [path for path in [train_path, test_path, rul_path] if not path.exists()]
    if missing:
        missing_names = ", ".join(path.name for path in missing)
        raise FileNotFoundError(f"Missing C-MAPSS FD001 files: {missing_names}")

    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df = add_train_rul(read_cmapss_file(train_path))
    test_df = add_test_rul(read_cmapss_file(test_path), rul_path)

    scaler = MinMaxScaler()
    train_df[FD001_ACTIVE_SENSORS] = scaler.fit_transform(train_df[FD001_ACTIVE_SENSORS])
    test_df[FD001_ACTIVE_SENSORS] = scaler.transform(test_df[FD001_ACTIVE_SENSORS])

    x_train, y_train, train_units = make_train_windows(train_df, FD001_ACTIVE_SENSORS)
    x_test, y_test, test_units = make_test_windows(test_df, FD001_ACTIVE_SENSORS)

    output_path = processed_dir / "fd001_windows.npz"
    np.savez_compressed(
        output_path,
        X_train=x_train,
        y_train=y_train,
        train_units=train_units,
        X_test=x_test,
        y_test=y_test,
        test_units=test_units,
        sensor_names=np.asarray(FD001_ACTIVE_SENSORS),
    )

    scaler_path = processed_dir / "fd001_minmax_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    metadata = {
        "dataset": "FD001",
        "window_size": WINDOW_SIZE,
        "rul_cap": RUL_CAP,
        "dropped_sensors": FD001_DROPPED_SENSORS,
        "active_sensors": FD001_ACTIVE_SENSORS,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_windows": int(len(x_train)),
        "test_windows": int(len(x_test)),
        "output": str(output_path),
        "scaler": str(scaler_path),
    }
    metadata_path = processed_dir / "fd001_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
