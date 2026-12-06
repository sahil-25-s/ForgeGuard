"""Canonical folder-gluer record schema.

Both the synthetic CSV and a future PLC → gateway → MQTT payload use these
field names. Training labels are optional because a live machine will not
emit anomaly_type.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd

# Physical and operational fields a gateway can forward.
INPUT_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "machine_id",
    "machine_state",
    "motor_speed_rpm",
    "motor_current_a",
    "motor_temperature_c",
    "machine_temperature_c",
    "vibration_g",
    "feeder_speed_mpm",
    "belt_speed_mpm",
    "glue_temperature_c",
    "glue_pressure_bar",
    "glue_flow_ml_min",
    "glue_level_percent",
    "box_feed_rate",
    "production_rate",
    "jam_detected",
    "sensor_status",
    "alarm_code",
    "downtime_seconds",
)

# Present on the labeled development CSV only.
LABEL_COLUMNS: tuple[str, ...] = (
    "fault_type",
    "anomaly",
    "anomaly_type",
)

RAW_COLUMNS: tuple[str, ...] = INPUT_COLUMNS + LABEL_COLUMNS

MACHINE_STATES: frozenset[str] = frozenset(
    {"STARTING", "RUNNING", "IDLE", "STOPPED", "FAULT"}
)
SENSOR_STATUSES: frozenset[str] = frozenset({"OK", "WARN", "FAULT"})

FAULT_TYPES: tuple[str, ...] = (
    "NORMAL",
    "MOTOR_OVERLOAD",
    "HIGH_VIBRATION",
    "OVERHEATING",
    "JAM",
    "GLUE_SYSTEM",
)

ANOMALY_TYPES: tuple[str, ...] = (
    "NONE",
    "MOTOR_OVERLOAD",
    "HIGH_VIBRATION",
    "OVERHEATING",
    "JAM",
    "GLUE_ABNORMALITY",
)

# alarm_code 0 means no active alarm. Other codes are simulator conventions.
ALARM_NONE = 0
ALARM_CODES: dict[int, str] = {
    0: "no active alarm",
    101: "motor overload alarm",
    202: "high vibration alarm",
    303: "overtemperature alarm",
    404: "jam alarm",
    505: "glue system alarm",
}

# Inputs withheld from the classifier.
# timestamp would let a model memorize the synthetic schedule.
# jam_detected, alarm_code, and downtime_seconds are downstream signals that
# often restate the condition. They stay in the ingest schema for the
# dashboard and for later rule logic.
MODEL_EXCLUDED_INPUTS: frozenset[str] = frozenset(
    {
        "timestamp",
        "jam_detected",
        "alarm_code",
        "downtime_seconds",
        # Tank level falls smoothly on every healthy and faulty second in this
        # simulator, so it marks where a scenario sat in the shift.
        "glue_level_percent",
    }
)

NUMERIC_RAW_FEATURES: tuple[str, ...] = tuple(
    column
    for column in INPUT_COLUMNS
    if column not in MODEL_EXCLUDED_INPUTS
    and column not in {"machine_id", "machine_state", "sensor_status"}
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "machine_id",
    "machine_state",
    "sensor_status",
)

TEMPORAL_FEATURES: tuple[str, ...] = (
    "motor_speed_rpm_d1",
    "motor_current_a_d1",
    "motor_temperature_c_d1",
    "vibration_g_d1",
    "feeder_speed_mpm_d1",
    "glue_temperature_c_d1",
    "glue_pressure_bar_d1",
    "production_rate_d1",
    "motor_temperature_c_d15",
    "machine_temperature_c_d15",
    "vibration_g_d15",
    "motor_current_a_d15",
    "feeder_speed_mpm_d15",
    "glue_temperature_c_d15",
    "vibration_g_rs10",
    "motor_current_a_rs10",
    "motor_temperature_c_rm10",
    "vibration_g_rm10",
)

NUMERIC_MODEL_FEATURES: tuple[str, ...] = NUMERIC_RAW_FEATURES + TEMPORAL_FEATURES

CLASS_ORDER: tuple[str, ...] = ANOMALY_TYPES


def validate_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a frame that satisfies the live ingest contract."""
    missing = [column for column in INPUT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Record is missing input columns: {missing}")
    out = frame.loc[:, list(INPUT_COLUMNS)].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    _check_categories(out)
    return out


def validate_training_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a labeled development frame with columns in schema order."""
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Training frame is missing columns: {missing}")
    out = frame.loc[:, list(RAW_COLUMNS)].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out["jam_detected"] = out["jam_detected"].astype(int)
    out["alarm_code"] = out["alarm_code"].astype(int)
    out["downtime_seconds"] = out["downtime_seconds"].astype(int)
    out["anomaly"] = out["anomaly"].astype(int)
    _check_categories(out)
    unknown_fault = sorted(set(out["fault_type"]) - set(FAULT_TYPES))
    unknown_anomaly = sorted(set(out["anomaly_type"]) - set(ANOMALY_TYPES))
    if unknown_fault or unknown_anomaly:
        raise ValueError(
            f"Unknown labels fault_type={unknown_fault} anomaly_type={unknown_anomaly}"
        )
    normal = out["anomaly_type"].eq("NONE")
    if not out.loc[normal, "anomaly"].eq(0).all():
        raise ValueError("anomaly must be 0 when anomaly_type is NONE")
    if not out.loc[~normal, "anomaly"].eq(1).all():
        raise ValueError("anomaly must be 1 when anomaly_type is not NONE")
    if not out.loc[normal, "fault_type"].eq("NORMAL").all():
        raise ValueError("fault_type must be NORMAL when anomaly_type is NONE")
    return out


def _check_categories(frame: pd.DataFrame) -> None:
    states = set(frame["machine_state"].astype(str).unique())
    sensors = set(frame["sensor_status"].astype(str).unique())
    bad_states = states - MACHINE_STATES
    bad_sensors = sensors - SENSOR_STATUSES
    if bad_states or bad_sensors:
        raise ValueError(
            f"Unknown categories machine_state={sorted(bad_states)} "
            f"sensor_status={sorted(bad_sensors)}"
        )


def record_from_mapping(payload: dict) -> dict:
    """Normalize one MQTT or simulator payload onto INPUT_COLUMNS."""
    missing = [column for column in INPUT_COLUMNS if column not in payload]
    if missing:
        raise ValueError(f"Payload is missing input columns: {missing}")
    frame = validate_inputs(pd.DataFrame([payload]))
    record = frame.iloc[0].to_dict()
    record["timestamp"] = pd.Timestamp(record["timestamp"]).isoformat(sep=" ")
    record["jam_detected"] = int(record["jam_detected"])
    record["alarm_code"] = int(record["alarm_code"])
    record["downtime_seconds"] = int(record["downtime_seconds"])
    return record


def assert_columns(columns: Iterable[str]) -> None:
    if tuple(columns) != RAW_COLUMNS:
        raise ValueError("Column order does not match the ForgeGuard schema")
