from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from .cmapss import FD001_ACTIVE_SENSORS, add_test_rul, read_cmapss_file
from .simulation import engine_reading as fallback_engine_reading
from .simulation import initial_reading as fallback_initial_reading


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def raw_dir() -> Path:
    return project_root() / "data" / "raw" / "CMaps"


@lru_cache(maxsize=1)
def load_fd001_test() -> pd.DataFrame | None:
    test_path = raw_dir() / "test_FD001.txt"
    rul_path = raw_dir() / "RUL_FD001.txt"
    if not test_path.exists() or not rul_path.exists():
        return None
    return add_test_rul(read_cmapss_file(test_path), rul_path)


def available_units() -> list[int]:
    df = load_fd001_test()
    if df is None:
        return [1, 2, 3, 4, 5]
    return [int(unit) for unit in sorted(df["unit"].unique())]


def engine_to_unit(engine_id: int) -> int:
    units = available_units()
    return units[engine_id % len(units)]


def engine_max_cycles(engine_id: int) -> int:
    df = load_fd001_test()
    if df is None:
        return int(fallback_engine_reading(engine_id, 1)["max_cycles"])
    unit = engine_to_unit(engine_id)
    return int(df.loc[df["unit"] == unit, "cycle"].max())


def engine_reading(engine_id: int, cycle: int) -> dict:
    df = load_fd001_test()
    if df is None:
        return fallback_engine_reading(engine_id, cycle)

    unit = engine_to_unit(engine_id)
    engine_df = df[df["unit"] == unit].sort_values("cycle")
    max_cycles = int(engine_df["cycle"].max())
    cycle = max(1, min(int(cycle), max_cycles))
    row = engine_df.iloc[cycle - 1]
    sensors = {sensor: round(float(row[sensor]), 5) for sensor in FD001_ACTIVE_SENSORS}

    return {
        "engine_id": int(engine_id),
        "unit": int(unit),
        "cycle": int(row["cycle"]),
        "max_cycles": max_cycles,
        "true_rul": round(float(row["rul"]), 2),
        "sensors": sensors,
        "source": "NASA C-MAPSS FD001",
    }


def initial_reading(engine_id: int) -> dict:
    if load_fd001_test() is None:
        return fallback_initial_reading(engine_id)
    return engine_reading(engine_id, 1)
