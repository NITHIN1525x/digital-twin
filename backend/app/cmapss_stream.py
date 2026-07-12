from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from .cmapss import DATASETS, SENSOR_COLUMNS, add_test_rul, read_cmapss_file
from .simulation import engine_reading as fallback_engine_reading
from .simulation import initial_reading as fallback_initial_reading


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def raw_dir() -> Path:
    return project_root() / "data" / "raw" / "CMaps"


def normalize_dataset(dataset: str) -> str:
    dataset = dataset.upper()
    return dataset if dataset in DATASETS else "FD001"


@lru_cache(maxsize=4)
def load_test_dataset(dataset: str = "FD001") -> pd.DataFrame | None:
    dataset = normalize_dataset(dataset)
    test_path = raw_dir() / f"test_{dataset}.txt"
    rul_path = raw_dir() / f"RUL_{dataset}.txt"
    if not test_path.exists() or not rul_path.exists():
        return None
    return add_test_rul(read_cmapss_file(test_path), rul_path)


def available_units(dataset: str = "FD001") -> list[int]:
    df = load_test_dataset(dataset)
    if df is None:
        return [1, 2, 3, 4, 5]
    return [int(unit) for unit in sorted(df["unit"].unique())]


def engine_to_unit(engine_id: int, dataset: str = "FD001") -> int:
    units = available_units(dataset)
    return units[engine_id % len(units)]


def engine_max_cycles(engine_id: int, dataset: str = "FD001") -> int:
    dataset = normalize_dataset(dataset)
    df = load_test_dataset(dataset)
    if df is None:
        return int(fallback_engine_reading(engine_id, 1)["max_cycles"])
    unit = engine_to_unit(engine_id, dataset)
    return int(df.loc[df["unit"] == unit, "cycle"].max())


def engine_reading(engine_id: int, cycle: int, dataset: str = "FD001") -> dict:
    dataset = normalize_dataset(dataset)
    df = load_test_dataset(dataset)
    if df is None:
        return fallback_engine_reading(engine_id, cycle)

    unit = engine_to_unit(engine_id, dataset)
    engine_df = df[df["unit"] == unit].sort_values("cycle")
    max_cycles = int(engine_df["cycle"].max())
    cycle = max(1, min(int(cycle), max_cycles))
    row = engine_df.iloc[cycle - 1]
    sensors = {sensor: round(float(row[sensor]), 5) for sensor in SENSOR_COLUMNS}

    return {
        "engine_id": int(engine_id),
        "unit": int(unit),
        "cycle": int(row["cycle"]),
        "max_cycles": max_cycles,
        "true_rul": round(float(row["rul"]), 2),
        "sensors": sensors,
        "settings": {
            "setting1": round(float(row["setting1"]), 5),
            "setting2": round(float(row["setting2"]), 5),
            "setting3": round(float(row["setting3"]), 5),
        },
        "dataset": dataset,
        "source": f"NASA C-MAPSS {dataset}",
    }


def initial_reading(engine_id: int, dataset: str = "FD001") -> dict:
    if load_test_dataset(dataset) is None:
        return fallback_initial_reading(engine_id)
    return engine_reading(engine_id, 1, dataset)
