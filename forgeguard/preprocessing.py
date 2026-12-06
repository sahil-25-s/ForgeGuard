"""Feature building shared by batch training and live scoring.

Temporal features use only current and previous samples (diff and trailing
windows). The same function runs on the synthetic CSV and on a short MQTT buffer.
"""

from __future__ import annotations

import pandas as pd

from forgeguard.schema import (
    CATEGORICAL_FEATURES,
    INPUT_COLUMNS,
    NUMERIC_MODEL_FEATURES,
    TEMPORAL_FEATURES,
    validate_inputs,
)

_D1_SOURCES: tuple[str, ...] = (
    "motor_speed_rpm",
    "motor_current_a",
    "motor_temperature_c",
    "vibration_g",
    "feeder_speed_mpm",
    "glue_temperature_c",
    "glue_pressure_bar",
    "production_rate",
)

_D15_SOURCES: tuple[str, ...] = (
    "motor_temperature_c",
    "machine_temperature_c",
    "vibration_g",
    "motor_current_a",
    "feeder_speed_mpm",
    "glue_temperature_c",
)

_ROLL_STD: tuple[str, ...] = ("vibration_g", "motor_current_a")
_ROLL_MEAN: tuple[str, ...] = ("motor_temperature_c", "vibration_g")


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add trailing temporal features. Requires the input schema columns."""
    base = validate_inputs(frame)
    # Keep caller index so a training join back to labels stays aligned.
    base.index = frame.index
    ordered = base.sort_values(["machine_id", "timestamp"])
    features = ordered.copy()
    grouped = features.groupby("machine_id", sort=False)

    for column in _D1_SOURCES:
        features[f"{column}_d1"] = grouped[column].diff().fillna(0.0)
    for column in _D15_SOURCES:
        features[f"{column}_d15"] = grouped[column].diff(15).fillna(0.0)
    for column in _ROLL_STD:
        features[f"{column}_rs10"] = (
            grouped[column]
            .transform(lambda series: series.rolling(10, min_periods=1).std())
            .fillna(0.0)
        )
    for column in _ROLL_MEAN:
        features[f"{column}_rm10"] = (
            grouped[column]
            .transform(lambda series: series.rolling(10, min_periods=1).mean())
            .fillna(0.0)
        )

    missing = [column for column in TEMPORAL_FEATURES if column not in features.columns]
    if missing:
        raise RuntimeError(f"Feature builder did not create {missing}")

    model_columns = list(NUMERIC_MODEL_FEATURES) + list(CATEGORICAL_FEATURES)
    return features.loc[:, model_columns]


class LiveFeatureBuffer:
    """Per-machine history so a one-row MQTT message can use the same features.

    delta-15s and 10-sample windows need recent rows. Push records in time
    order for each machine_id. score_latest() uses the last buffered row.
    """

    def __init__(self, history: int = 20) -> None:
        if history < 16:
            raise ValueError("history must be at least 16 samples to cover 15-second deltas")
        self.history = history
        self._rows: dict[str, list[dict]] = {}

    def push(self, record: dict) -> pd.DataFrame:
        missing = [column for column in INPUT_COLUMNS if column not in record]
        if missing:
            raise ValueError(f"Live record is missing input columns: {missing}")
        machine_id = str(record["machine_id"])
        bucket = self._rows.setdefault(machine_id, [])
        bucket.append({column: record[column] for column in INPUT_COLUMNS})
        if len(bucket) > self.history:
            del bucket[: len(bucket) - self.history]
        return pd.DataFrame(bucket)
