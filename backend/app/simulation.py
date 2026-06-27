from __future__ import annotations

import math
import random


SENSOR_NAMES = [
    "s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"
]

SENSOR_RANGES: dict[str, tuple[float, float]] = {
    "s2": (641.21, 644.53),
    "s3": (1583.18, 1596.28),
    "s4": (1406.92, 1421.97),
    "s7": (554.57, 558.33),
    "s8": (2387.91, 2388.13),
    "s9": (9052.54, 9055.94),
    "s11": (47.23, 47.50),
    "s12": (521.27, 522.90),
    "s13": (2387.88, 2388.10),
    "s14": (8132.16, 8140.44),
    "s15": (8.3192, 8.4952),
    "s17": (399.01, 403.09),
    "s20": (23.3736, 23.4633),
    "s21": (100.00, 100.00),
}

COMPONENT_SENSORS: dict[str, list[str]] = {
    "fan": ["s2", "s3"],
    "lpc": ["s4", "s7"],
    "hpc": ["s8", "s9"],
    "combustor": ["s11", "s12"],
    "hpt": ["s13", "s14"],
    "lpt": ["s15", "s17"],
    "exhaust": ["s20", "s21"],
}

ENGINE_MAX_CYCLES = [215, 198, 231, 184, 220]


def nominal_sensor_value(sensor: str) -> float:
    low, high = SENSOR_RANGES[sensor]
    return (low + high) / 2


def clamp_sensor(sensor: str, value: float) -> float:
    low, high = SENSOR_RANGES[sensor]
    span = max(high - low, 1.0)
    return max(low - span * 0.35, min(high + span * 0.35, value))


def engine_reading(engine_id: int, cycle: int) -> dict:
    max_cycles = ENGINE_MAX_CYCLES[engine_id % len(ENGINE_MAX_CYCLES)]
    cycle = max(1, min(cycle, max_cycles))
    progress = cycle / max_cycles
    rng = random.Random(engine_id * 10_000 + cycle)
    sensors: dict[str, float] = {}

    for index, sensor in enumerate(SENSOR_NAMES):
        low, high = SENSOR_RANGES[sensor]
        span = max(high - low, 1.0)
        center = nominal_sensor_value(sensor)
        wave = math.sin(cycle / 9 + index * 0.55) * span * 0.025
        noise = rng.uniform(-span * 0.018, span * 0.018)
        degradation = span * (progress ** 2.2) * 0.22

        if sensor in {"s13", "s14", "s15", "s17"}:
            degradation *= 1.65
        if sensor in {"s20", "s21"}:
            degradation *= -0.75

        sensors[sensor] = round(clamp_sensor(sensor, center + wave + noise + degradation), 5)

    return {"engine_id": engine_id, "cycle": cycle, "max_cycles": max_cycles, "sensors": sensors}


def initial_reading(engine_id: int) -> dict:
    return engine_reading(engine_id, 1)
