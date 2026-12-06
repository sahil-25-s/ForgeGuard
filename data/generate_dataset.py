"""Synthetic development dataset for a folder-gluer ML pipeline.

This file simulates timestamped machine records. It does not read factory
archives and it does not describe a real folder-gluer at Care Pack, Chengyuan,
or any other site.

Run from the repository root:

    python data/generate_dataset.py
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forgeguard.schema import (  # noqa: E402
    ALARM_CODES,
    ANOMALY_TYPES,
    FAULT_TYPES,
    RAW_COLUMNS,
    assert_columns,
)

DATA_DIR = ROOT / "data"
FIGURE_DIR = DATA_DIR / "figures"
DEFAULT_ROWS = 24_000
DEFAULT_SEED = 42
SAMPLE_PERIOD = timedelta(seconds=1)
START = datetime(2026, 3, 2, 8, 0, 0)

CLASS_FRACTIONS = {
    "NORMAL": 0.775,
    "MOTOR_OVERLOAD": 0.05,
    "HIGH_VIBRATION": 0.045,
    "OVERHEATING": 0.045,
    "JAM": 0.045,
    "GLUE_SYSTEM": 0.04,
}

ANOMALY_TYPE_OF = {
    "NORMAL": "NONE",
    "MOTOR_OVERLOAD": "MOTOR_OVERLOAD",
    "HIGH_VIBRATION": "HIGH_VIBRATION",
    "OVERHEATING": "OVERHEATING",
    "JAM": "JAM",
    "GLUE_SYSTEM": "GLUE_ABNORMALITY",
}

MACHINES = ("SIM-FG-01", "SIM-FG-02")

SPAN_COLORS = {
    "MOTOR_OVERLOAD": "#d97706",
    "HIGH_VIBRATION": "#7c3aed",
    "OVERHEATING": "#dc2626",
    "JAM": "#0284c7",
    "GLUE_ABNORMALITY": "#059669",
}


def _clip(value: float, low: float, high: float) -> float:
    return float(min(high, max(low, value)))


def _smoothstep(progress: float) -> float:
    progress = _clip(progress, 0.0, 1.0)
    return progress * progress * (3.0 - 2.0 * progress)


def _class_targets(n_rows: int) -> dict[str, int]:
    counts = {name: int(round(n_rows * fraction)) for name, fraction in CLASS_FRACTIONS.items()}
    counts["NORMAL"] += n_rows - sum(counts.values())
    if counts["NORMAL"] <= 0:
        raise ValueError("n_rows is too small for the requested class mix")
    return counts


def _chunks(total: int, rng: np.random.Generator, min_len: int = 70, max_len: int = 130) -> list[int]:
    if total <= max_len:
        return [int(total)]
    parts: list[int] = []
    left = int(total)
    while left > 0:
        if left <= max_len:
            parts.append(left)
            break
        upper = min(max_len, left - min_len)
        if upper < min_len:
            parts.append(left)
            break
        size = int(rng.integers(min_len, upper + 1))
        parts.append(size)
        left -= size
    return parts


def _spread(chunks: list[tuple[str, int]], rng: np.random.Generator) -> list[tuple[str, int]]:
    ordered = list(chunks)
    rng.shuffle(ordered)
    for _ in range(len(ordered) * 2):
        moved = False
        for index in range(1, len(ordered)):
            if ordered[index][0] != ordered[index - 1][0]:
                continue
            for swap_at in range(index + 1, len(ordered)):
                if ordered[swap_at][0] != ordered[index - 1][0]:
                    ordered[index], ordered[swap_at] = ordered[swap_at], ordered[index]
                    moved = True
                    break
        if not moved:
            break
    return ordered


def _interleave(normal_rows: int, faults: list[tuple[str, int]], rng: np.random.Generator) -> list[tuple[str, int]]:
    if not faults:
        return [("NORMAL", normal_rows)]
    gap_count = len(faults) + 1
    weights = rng.random(gap_count) + 0.35
    weights = weights / weights.sum()
    gaps = [int(weight * normal_rows) for weight in weights]
    gaps[-1] += normal_rows - sum(gaps)
    floor = 40
    if normal_rows >= floor * gap_count:
        for index, gap in enumerate(gaps):
            if gap >= floor:
                continue
            donor = int(np.argmax(gaps))
            move = min(floor - gap, gaps[donor] - floor)
            if move > 0 and donor != index:
                gaps[donor] -= move
                gaps[index] += move
    sequence: list[tuple[str, int]] = []
    for index, fault in enumerate(faults):
        if gaps[index] > 0:
            sequence.append(("NORMAL", int(gaps[index])))
        sequence.append(fault)
    if gaps[-1] > 0:
        sequence.append(("NORMAL", int(gaps[-1])))
    return sequence


def _schedule(n_rows: int, rng: np.random.Generator) -> dict[str, list[tuple[str, int]]]:
    targets = _class_targets(n_rows)
    fault_chunks: list[tuple[str, int]] = []
    for label, count in targets.items():
        if label == "NORMAL":
            continue
        for size in _chunks(count, rng):
            fault_chunks.append((label, size))
    buckets: list[list[tuple[str, int]]] = [[] for _ in MACHINES]
    for index, chunk in enumerate(fault_chunks):
        buckets[index % len(MACHINES)].append(chunk)
    schedules: dict[str, list[tuple[str, int]]] = {}
    fault_totals = [sum(size for _, size in bucket) for bucket in buckets]
    normal_weights = np.array(fault_totals, dtype=float)
    if normal_weights.sum() == 0:
        normal_weights[:] = 1.0
    normal_share = [int(weight * targets["NORMAL"]) for weight in normal_weights / normal_weights.sum()]
    normal_share[-1] += targets["NORMAL"] - sum(normal_share)
    for machine, faults, normal_rows in zip(MACHINES, buckets, normal_share):
        schedules[machine] = _interleave(normal_rows, _spread(faults, rng), rng)
    return schedules


class FolderGluerSimulator:
    """One simulated line. State carries across scenarios so temperature and glue recover slowly."""

    def __init__(self, machine_id: str, started_at: datetime, rng: np.random.Generator) -> None:
        self.machine_id = machine_id
        self.time = started_at
        if machine_id.endswith("01"):
            self.temp_bias = 1.2
            self.vib_bias = 0.02
            self.current_bias = -0.15
            self.rpm_to_mpm = 0.102
            self.ambient = 29.0
        else:
            self.temp_bias = -0.8
            self.vib_bias = -0.015
            self.current_bias = 0.25
            self.rpm_to_mpm = 0.112
            self.ambient = 31.0
        self.rpm_cmd = 1400.0
        self.rpm = 0.0
        self.base_load = 1.0
        self.disturbance = 0.0
        self.current = 0.4
        self.motor_temp = self.ambient + 2.0
        self.machine_temp = self.ambient + 1.0
        self.vib_ar = 0.0
        self.vibration = 0.25
        self.feeder = 0.0
        self.belt = 0.0
        self.box_pitch = 0.45
        self.base_eff = 0.96
        self.box_feed = 0.0
        self.production = 0.0
        self.glue_temp = 152.0
        self.glue_pressure = 2.5
        self.glue_flow = 0.0
        self.glue_level = float(rng.uniform(78.0, 94.0))
        self.downtime = 0
        self.protect_stop = False
        self.jam_latch = 0
        self.alarm_latched = 0
        self.nuisance_left = 0
        self.nuisance_code = 0
        self.segment_label = "NORMAL"
        self.segment_len = 1
        self.segment_i = 0
        self.peak = 0.7
        self.glue_kind = 0
        self.changeover: tuple[int, int] | None = None
        self.refilled = False
        self._rng_boot = rng

    def begin_segment(self, label: str, length: int, rng: np.random.Generator) -> None:
        self.segment_label = label
        self.segment_len = max(int(length), 1)
        self.segment_i = 0
        self.peak = float(rng.uniform(0.45, 1.0))
        self.glue_kind = int(rng.integers(0, 4))
        self.protect_stop = False
        self.jam_latch = 0
        self.alarm_latched = 0
        self.refilled = False
        self.changeover = None
        if label == "NORMAL" and rng.random() < 0.55:
            self.rpm_cmd = float(rng.choice([1050, 1200, 1350, 1500, 1620, 1750]))
            self.box_pitch = float(rng.uniform(0.43, 0.49))
            self.base_load = float(rng.uniform(0.84, 1.28))
            self.base_eff = float(rng.uniform(0.95, 0.98))
        if label == "NORMAL" and length > 180 and rng.random() < 0.28:
            duration = int(rng.integers(30, 70))
            start = int(rng.integers(50, length - duration - 20))
            self.changeover = (start, start + duration)

    def step(self, rng: np.random.Generator) -> dict:
        index = self.segment_i
        progress = index / max(self.segment_len - 1, 1)
        severity = _smoothstep(progress) * self.peak
        mode = self.segment_label
        if mode == "NORMAL" and self.changeover and self.changeover[0] <= index < self.changeover[1]:
            mode = "CHANGEOVER"
        self._advance(mode, severity, index, rng)
        if mode == "NORMAL" and index == 8 and self.glue_level < 26.0 and not self.refilled:
            self.glue_level = float(rng.uniform(80.0, 95.0))
            self.refilled = True
        row = self._observe(mode, severity, rng)
        self.segment_i += 1
        self.time += SAMPLE_PERIOD
        return row

    def _advance(self, mode: str, severity: float, index: int, rng: np.random.Generator) -> None:
        command = self.rpm_cmd
        load = self.base_load
        vibration_add = 0.0
        feeder_scale = 1.0
        extra_equilibrium = 0.0
        cooling_scale = 1.0
        efficiency = self.base_eff
        glue_setpoint = 166.0
        pressure_setpoint = 2.75
        flow_gain = 1.0
        self.protect_stop = False

        if mode == "CHANGEOVER":
            command = 0.0
            load = 0.25
            efficiency = 0.0
        elif mode == "MOTOR_OVERLOAD":
            load = load * (1.0 + 0.9 * severity)
            command = command * (1.0 - 0.13 * severity)
            vibration_add = 0.30 * severity
            efficiency = efficiency * (1.0 - 0.10 * severity)
        elif mode == "HIGH_VIBRATION":
            vibration_add = 1.30 * severity
            command = command * (1.0 + 0.03 * severity * math.sin(index / 2.7))
            load = load * (1.0 + 0.16 * severity)
            efficiency = efficiency * (1.0 - 0.05 * severity)
        elif mode == "OVERHEATING":
            extra_equilibrium = 18.0 * severity
            cooling_scale = max(0.25, 1.0 - 0.75 * severity)
            load = load * (1.0 + 0.22 * severity)
            if severity > 0.82 and self.motor_temp > 76.0 and self.peak > 0.72:
                command = 0.0
                self.protect_stop = True
        elif mode == "JAM":
            feeder_scale = max(0.04, 1.0 - 0.90 * severity)
            load = load * (1.0 + 0.6 * severity)
            command = command * (1.0 - 0.18 * severity)
            efficiency = efficiency * (1.0 - 0.8 * severity)
            if severity > 0.86 and self.peak > 0.8:
                command = 0.0
                self.protect_stop = True
                feeder_scale = min(feeder_scale, 0.08)
        elif mode == "GLUE_SYSTEM":
            depth = _smoothstep(index / max(self.segment_len - 1, 1))
            depth *= 0.75 + 0.25 * self.peak
            if self.glue_kind == 0:
                glue_setpoint = 166.0 - 30.0 * depth
            elif self.glue_kind == 1:
                glue_setpoint = 166.0 + 32.0 * depth
            elif self.glue_kind == 2:
                pressure_setpoint = 2.75 - 1.55 * depth
                flow_gain = max(0.35, 1.0 - 0.55 * depth)
            else:
                pressure_setpoint = 2.75 + 2.3 * depth
                flow_gain = max(0.25, 1.0 - 0.72 * depth)

        self.disturbance = 0.99 * self.disturbance + float(rng.normal(0.0, 0.01))
        if mode != "CHANGEOVER":
            load = load + self.disturbance
        load = _clip(load, 0.15, 2.6)

        target_rpm = _clip(self.rpm + 0.16 * (command - self.rpm) + float(rng.normal(0.0, 2.5)), 0.0, 2100.0)
        if mode == "HIGH_VIBRATION":
            target_rpm = _clip(target_rpm + float(rng.normal(0.0, 7.0 * severity)), 0.0, 2100.0)
        self.rpm = target_rpm

        target_current = 1.55 + 0.0067 * self.rpm * load
        if command > 250.0 and self.rpm < 0.82 * command:
            target_current += 8.0 * (1.0 - self.rpm / command)
        target_current += float(rng.normal(0.0, 0.22))
        self.current = _clip(self.current + 0.45 * (target_current - self.current), 0.0, 36.0)

        equilibrium = self.ambient + 1.9 * self.current + extra_equilibrium
        cooling = 0.0032 * cooling_scale
        heat_rise = 0.0
        machine_rise = 0.0
        if mode == "OVERHEATING":
            # Cooling loss adds heat faster than the normal thermal lag can remove it.
            heat_rise = 0.175 * severity
            machine_rise = 0.055 * severity
        self.motor_temp = _clip(
            self.motor_temp
            + cooling * (equilibrium - self.motor_temp)
            + heat_rise
            + float(rng.normal(0.0, 0.015)),
            18.0,
            110.0,
        )
        machine_equilibrium = 0.28 * self.ambient + 0.72 * self.motor_temp
        self.machine_temp = _clip(
            self.machine_temp
            + 0.0028 * (machine_equilibrium - self.machine_temp)
            + machine_rise
            + float(rng.normal(0.0, 0.012)),
            16.0,
            95.0,
        )

        self.vib_ar = 0.95 * self.vib_ar + float(rng.normal(0.0, 0.016))
        target_vibration = 0.10 + 0.00027 * self.rpm + 0.11 * max(load - 1.0, 0.0) + self.vib_ar + vibration_add
        if command > 250.0 and abs(command - self.rpm) > 100.0:
            target_vibration += 0.10
        self.vibration = _clip(self.vibration + 0.4 * (target_vibration - self.vibration), 0.02, 4.5)

        target_feeder = max(0.0, self.rpm * self.rpm_to_mpm + float(rng.normal(0.0, 0.45))) * feeder_scale
        self.feeder = _clip(self.feeder + 0.55 * (target_feeder - self.feeder), 0.0, 400.0)
        slip = 0.992 + float(rng.normal(0.0, 0.006))
        if rng.random() < 0.008:
            slip -= abs(float(rng.normal(0.015, 0.008)))
        self.belt = _clip(self.feeder * slip, 0.0, 400.0)

        if self.rpm < 40.0:
            target_boxes = 0.0
        else:
            target_boxes = self.feeder / self.box_pitch
        self.box_feed = max(0.0, target_boxes + float(rng.normal(0.0, 0.7)))
        produced = self.box_feed * _clip(efficiency, 0.0, 1.0) + float(rng.normal(0.0, 0.5))
        self.production = _clip(produced, 0.0, self.box_feed * 1.03 + 0.4)

        self.glue_temp = _clip(
            self.glue_temp + 0.055 * (glue_setpoint - self.glue_temp) + float(rng.normal(0.0, 0.08)),
            100.0,
            220.0,
        )
        self.glue_pressure = _clip(
            self.glue_pressure + 0.12 * (pressure_setpoint - self.glue_pressure) + float(rng.normal(0.0, 0.035)),
            0.2,
            8.0,
        )
        flow_target = 0.13 * self.production * (self.glue_pressure / 2.75) * flow_gain
        self.glue_flow = _clip(
            self.glue_flow + 0.3 * (flow_target - self.glue_flow) + float(rng.normal(0.0, 0.25)),
            0.0,
            180.0,
        )
        if self.rpm > 180.0 and mode != "CHANGEOVER":
            self.glue_level -= self.glue_flow / 18000.0 * 100.0 / 60.0
        self.glue_level = _clip(self.glue_level + float(rng.normal(0.0, 0.0022)), 0.0, 100.0)
        self.ambient = _clip(self.ambient + float(rng.normal(0.0, 0.0015)), 24.0, 36.0)

    def _observe(self, mode: str, severity: float, rng: np.random.Generator) -> dict:
        rpm = self.rpm
        current = self.current + self.current_bias
        motor_temp = self.motor_temp + self.temp_bias
        machine_temp = self.machine_temp + 0.4 * self.temp_bias
        vibration = self.vibration + self.vib_bias
        feeder = self.feeder
        belt = self.belt
        glue_temp = self.glue_temp
        glue_pressure = self.glue_pressure
        glue_flow = self.glue_flow
        label = self.segment_label

        rpm = _clip(rpm, 0.0, 2200.0)
        current = _clip(current, 0.0, 40.0)
        motor_temp = _clip(motor_temp, 15.0, 120.0)
        machine_temp = _clip(machine_temp, 15.0, 100.0)
        vibration = _clip(vibration, 0.0, 5.0)
        feeder = _clip(feeder, 0.0, 450.0)
        belt = _clip(belt, 0.0, 450.0)
        glue_temp = _clip(glue_temp, 90.0, 230.0)
        glue_pressure = _clip(glue_pressure, 0.0, 8.0)
        glue_flow = _clip(glue_flow, 0.0, 200.0)

        command = 0.0 if mode in {"CHANGEOVER"} or self.protect_stop else self.rpm_cmd
        if self.protect_stop and self.rpm < 90.0:
            state = "FAULT"
        elif mode == "CHANGEOVER" or (self.rpm < 25.0 and command < 1.0):
            state = "STOPPED"
        elif self.rpm_cmd > 100.0 and self.rpm < 0.75 * self.rpm_cmd and not self.protect_stop:
            state = "STARTING"
        elif self.rpm < 80.0:
            state = "IDLE"
        else:
            state = "RUNNING"

        jam = 0
        if label == "JAM":
            if severity > 0.34 and (self.jam_latch or rng.random() < 0.12 + 0.85 * severity):
                self.jam_latch = 1
            jam = self.jam_latch
        elif rng.random() < 0.0012:
            jam = 1

        alarm = 0
        if label == "NORMAL":
            if self.nuisance_left > 0:
                alarm = self.nuisance_code
                self.nuisance_left -= 1
            elif rng.random() < 0.001:
                self.nuisance_code = int(rng.choice([101, 202, 505]))
                self.nuisance_left = int(rng.integers(1, 4))
                alarm = self.nuisance_code
                self.nuisance_left -= 1
        elif label == "MOTOR_OVERLOAD" and severity > 0.6 and (self.alarm_latched == 101 or rng.random() < 0.45):
            alarm = 101
            self.alarm_latched = 101
        elif label == "HIGH_VIBRATION" and severity > 0.55 and (self.alarm_latched == 202 or rng.random() < 0.4):
            alarm = 202
            self.alarm_latched = 202
        elif label == "OVERHEATING" and severity > 0.58 and (self.alarm_latched == 303 or rng.random() < 0.5):
            alarm = 303
            self.alarm_latched = 303
        elif label == "JAM" and jam == 1 and (self.alarm_latched == 404 or rng.random() < 0.5):
            alarm = 404
            self.alarm_latched = 404
        elif label == "GLUE_SYSTEM" and severity > 0.5 and (self.alarm_latched == 505 or rng.random() < 0.35):
            alarm = 505
            self.alarm_latched = 505

        if state in {"STOPPED", "FAULT"} or (jam == 1 and self.feeder < 25.0):
            self.downtime += 1
        elif state in {"RUNNING", "STARTING"} and self.feeder > 45.0:
            self.downtime = 0

        sensor_status = "OK"
        if self.protect_stop and rng.random() < 0.25:
            sensor_status = "FAULT"
        elif label == "OVERHEATING" and severity > 0.72 and rng.random() < 0.35:
            sensor_status = "WARN"
        elif label == "HIGH_VIBRATION" and severity > 0.75 and rng.random() < 0.25:
            sensor_status = "WARN"
        elif rng.random() < 0.0015:
            sensor_status = "WARN"

        anomaly_type = ANOMALY_TYPE_OF[label]
        return {
            "timestamp": self.time,
            "machine_id": self.machine_id,
            "machine_state": state,
            "motor_speed_rpm": round(rpm, 1),
            "motor_current_a": round(current, 2),
            "motor_temperature_c": round(motor_temp, 2),
            "machine_temperature_c": round(machine_temp, 2),
            "vibration_g": round(vibration, 3),
            "feeder_speed_mpm": round(feeder, 2),
            "belt_speed_mpm": round(belt, 2),
            "glue_temperature_c": round(glue_temp, 2),
            "glue_pressure_bar": round(glue_pressure, 3),
            "glue_flow_ml_min": round(glue_flow, 2),
            "glue_level_percent": round(self.glue_level, 3),
            "box_feed_rate": round(self.box_feed, 1),
            "production_rate": round(self.production, 1),
            "jam_detected": int(jam),
            "sensor_status": sensor_status,
            "alarm_code": int(alarm),
            "downtime_seconds": int(self.downtime),
            "fault_type": label,
            "anomaly": 0 if anomaly_type == "NONE" else 1,
            "anomaly_type": anomaly_type,
        }


def generate_dataframe(
    n_rows: int = DEFAULT_ROWS,
    seed: int = DEFAULT_SEED,
    start: datetime | None = None,
) -> pd.DataFrame:
    """Generate n_rows of 1 Hz synthetic folder-gluer records."""
    if n_rows < 500:
        raise ValueError("n_rows must be at least 500")
    rng = np.random.default_rng(seed)
    start = start or START
    schedules = _schedule(n_rows, rng)
    frames: list[pd.DataFrame] = []
    for offset, machine_id in enumerate(MACHINES):
        simulator = FolderGluerSimulator(machine_id, start + timedelta(seconds=offset), rng)
        rows: list[dict] = []
        for label, length in schedules[machine_id]:
            simulator.begin_segment(label, length, rng)
            for _ in range(length):
                rows.append(simulator.step(rng))
        frames.append(pd.DataFrame(rows))
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.sort_values(["timestamp", "machine_id"]).reset_index(drop=True)
    frame = frame.loc[:, list(RAW_COLUMNS)]
    assert_columns(frame.columns)
    if len(frame) != n_rows:
        raise RuntimeError(f"Generated {len(frame)} rows, expected {n_rows}")
    return frame


def plausibility_checks(frame: pd.DataFrame) -> dict[str, float]:
    """Correlations that the simulator is expected to produce. These are not factory measurements."""
    running = frame[(frame["fault_type"] == "NORMAL") & (frame["machine_state"].isin(["RUNNING", "STARTING"]))]
    ordered = frame.sort_values(["machine_id", "timestamp"])
    temp_lag = []
    level_drop = []
    for _, group in ordered.groupby("machine_id"):
        temp_lag.append(float(group["motor_temperature_c"].corr(group["motor_temperature_c"].shift(1))))
        active = group[(group["fault_type"] == "NORMAL") & (group["machine_state"] == "RUNNING")]
        delta = active["glue_level_percent"].diff().dropna()
        if len(delta):
            level_drop.append(float((delta < 0).mean()))
    checks = {
        "normal_running_rows": float(len(running)),
        "corr_current_rpm": float(running["motor_current_a"].corr(running["motor_speed_rpm"])),
        "corr_feeder_belt": float(running["feeder_speed_mpm"].corr(running["belt_speed_mpm"])),
        "corr_feeder_production": float(running["feeder_speed_mpm"].corr(running["production_rate"])),
        "corr_vibration_rpm": float(running["vibration_g"].corr(running["motor_speed_rpm"])),
        "corr_glue_flow_production": float(running["glue_flow_ml_min"].corr(running["production_rate"])),
        "motor_temp_lag1": float(np.mean(temp_lag)),
        "fraction_glue_level_steps_down": float(np.mean(level_drop)),
    }
    expectations = {
        "corr_current_rpm": 0.45,
        "corr_feeder_belt": 0.9,
        "corr_feeder_production": 0.85,
        "corr_vibration_rpm": 0.25,
        "corr_glue_flow_production": 0.7,
        "motor_temp_lag1": 0.98,
        "fraction_glue_level_steps_down": 0.7,
    }
    # Absolute temperature overlaps healthy running because the line is already warm
    # and because heat lingers after the scenario ends. The scenario should still
    # climb during the block.
    rises: list[float] = []
    ordered = frame.sort_values(["machine_id", "timestamp"])
    for _, group in ordered.groupby("machine_id"):
        values = group["motor_temperature_c"].to_numpy()
        labels = group["anomaly_type"].to_numpy()
        index = 0
        while index < len(labels):
            if labels[index] != "OVERHEATING":
                index += 1
                continue
            end = index
            while end + 1 < len(labels) and labels[end + 1] == "OVERHEATING":
                end += 1
            rises.append(float(values[end] - values[index]))
            index = end + 1
    checks["overheat_episode_rise_median_c"] = float(np.median(rises)) if rises else 0.0
    expectations["overheat_episode_rise_median_c"] = 6.0
    glue = frame.loc[frame["anomaly_type"] == "GLUE_ABNORMALITY"]
    healthy = frame.loc[frame["anomaly_type"] == "NONE"]
    checks["glue_temp_std_ratio"] = float(glue["glue_temperature_c"].std() / healthy["glue_temperature_c"].std())
    checks["glue_pressure_std_ratio"] = float(glue["glue_pressure_bar"].std() / healthy["glue_pressure_bar"].std())
    expectations["glue_temp_std_ratio"] = 2.0
    expectations["glue_pressure_std_ratio"] = 2.0
    failed = [name for name, minimum in expectations.items() if checks[name] < minimum]
    if failed:
        detail = ", ".join(f"{name}={checks[name]:.3f}" for name in failed)
        raise RuntimeError(f"Simulator plausibility checks failed: {detail}")
    return checks


def _representative_window(frame: pd.DataFrame, length: int = 1800) -> pd.DataFrame:
    """Pick a post-warmup window that shows several scenarios, including a heat ramp."""
    best_score = -1.0
    best: pd.DataFrame | None = None
    for machine_id, group in frame.groupby("machine_id"):
        group = group.sort_values("timestamp").reset_index(drop=True)
        if len(group) <= length:
            return group
        types = group["anomaly_type"].to_numpy()
        temps = group["motor_temperature_c"].to_numpy()
        earliest = min(900, max(len(group) - length - 1, 0))
        for start in range(earliest, len(group) - length, 30):
            window_types = types[start : start + length]
            names = set(window_types.tolist())
            heat = temps[start : start + length][window_types == "OVERHEATING"]
            rise = float(heat.max() - heat.min()) if len(heat) else 0.0
            score = len(names) * 8.0 + min(rise, 25.0)
            if score > best_score:
                best_score = score
                best = group.iloc[start : start + length].copy()
                best.attrs["machine_id"] = machine_id
    if best is None:
        raise RuntimeError("Could not choose a plotting window")
    return best


def _shade(ax: plt.Axes, window: pd.DataFrame) -> None:
    types = window["anomaly_type"].to_numpy()
    times = pd.to_datetime(window["timestamp"]).to_numpy()
    start = 0
    seen: set[str] = set()
    for index in range(1, len(types) + 1):
        if index != len(types) and types[index] == types[start]:
            continue
        name = str(types[start])
        if name != "NONE":
            ax.axvspan(
                times[start],
                times[index - 1],
                color=SPAN_COLORS[name],
                alpha=0.18,
                label=name if name not in seen else None,
            )
            seen.add(name)
        start = index


def _style_time_axis(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Time")
    ax.legend(loc="upper right", fontsize=8, ncol=2, frameon=False)


def write_figures(frame: pd.DataFrame, figure_dir: Path) -> pd.DataFrame:
    figure_dir.mkdir(parents=True, exist_ok=True)
    window = _representative_window(frame)
    machine_id = str(window["machine_id"].iloc[0])
    stamp = "Synthetic development data — not a factory recording"
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "font.size": 11,
        }
    )

    def save_lines(filename: str, series: list[tuple[str, str, str]], ylabel: str, title: str) -> None:
        fig, ax = plt.subplots(figsize=(12.5, 4.4))
        _shade(ax, window)
        for column, label, color in series:
            ax.plot(window["timestamp"], window[column], label=label, color=color, linewidth=1.15)
        _style_time_axis(ax, title, ylabel)
        fig.text(0.01, 0.01, stamp, fontsize=8, color="#444444")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(figure_dir / filename, dpi=130)
        plt.close(fig)

    save_lines(
        "temperature_over_time.png",
        [
            ("motor_temperature_c", "Motor temperature", "#0f4c81"),
            ("machine_temperature_c", "Machine temperature", "#e07a3d"),
        ],
        "Temperature (°C)",
        f"SYNTHETIC temperature over time ({machine_id})",
    )
    save_lines(
        "vibration_over_time.png",
        [("vibration_g", "Vibration", "#7c3aed")],
        "Vibration (g)",
        f"SYNTHETIC vibration over time ({machine_id})",
    )
    save_lines(
        "motor_current_over_time.png",
        [("motor_current_a", "Motor current", "#b45309")],
        "Current (A)",
        f"SYNTHETIC motor current over time ({machine_id})",
    )
    save_lines(
        "motor_speed_over_time.png",
        [("motor_speed_rpm", "Motor speed", "#0369a1")],
        "Speed (rpm)",
        f"SYNTHETIC motor speed over time ({machine_id})",
    )
    save_lines(
        "production_rate_over_time.png",
        [("production_rate", "Production rate", "#047857")],
        "Production (boxes/min)",
        f"SYNTHETIC production rate over time ({machine_id})",
    )

    fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.2), gridspec_kw={"height_ratios": [1.15, 1.15, 0.85]})
    for ax, machine in zip(axes[:2], MACHINES):
        subset = frame[frame["machine_id"] == machine]
        for name, color in SPAN_COLORS.items():
            points = subset[subset["anomaly_type"] == name]
            if points.empty:
                continue
            ax.scatter(points["timestamp"], [name] * len(points), s=6, color=color, label=name)
        ax.set_title(f"SYNTHETIC anomaly occurrences ({machine})")
        ax.set_ylabel("Anomaly type")
        ax.grid(True, axis="x", alpha=0.3)
    counts = frame["anomaly_type"].value_counts().reindex(list(ANOMALY_TYPES))
    colors = ["#94a3b8" if name == "NONE" else SPAN_COLORS[name] for name in counts.index]
    axes[2].bar(counts.index.astype(str), counts.to_numpy(), color=colors)
    axes[2].set_title("SYNTHETIC class counts")
    axes[2].set_ylabel("Rows")
    axes[2].tick_params(axis="x", rotation=20)
    fig.text(0.01, 0.005, stamp, fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(figure_dir / "anomaly_occurrences.png", dpi=130)
    plt.close(fig)
    return window


def _means_table(frame: pd.DataFrame) -> str:
    columns = [
        "motor_speed_rpm",
        "motor_current_a",
        "motor_temperature_c",
        "vibration_g",
        "feeder_speed_mpm",
        "production_rate",
        "glue_temperature_c",
        "glue_pressure_bar",
        "glue_flow_ml_min",
    ]
    grouped = frame.groupby("anomaly_type")[columns].mean().reindex(list(ANOMALY_TYPES))
    header = "| anomaly_type | " + " | ".join(columns) + " |"
    rule = "| --- | " + " | ".join("---:" for _ in columns) + " |"
    lines = [header, rule]
    for name, row in grouped.iterrows():
        cells = " | ".join(f"{row[column]:.2f}" for column in columns)
        lines.append(f"| {name} | {cells} |")
    return "\n".join(lines)


def write_description(
    frame: pd.DataFrame,
    checks: dict[str, float],
    window: pd.DataFrame,
    path: Path,
    seed: int,
) -> None:
    count = len(frame)
    anomaly_rate = float(frame["anomaly"].mean())
    fault_counts = frame["fault_type"].value_counts()
    anomaly_counts = frame["anomaly_type"].value_counts()
    fault_lines = "\n".join(
        f"| {name} | {int(fault_counts.get(name, 0))} | {100.0 * fault_counts.get(name, 0) / count:.2f}% |"
        for name in FAULT_TYPES
    )
    anomaly_lines = "\n".join(
        f"| {name} | {int(anomaly_counts.get(name, 0))} | {100.0 * anomaly_counts.get(name, 0) / count:.2f}% |"
        for name in ANOMALY_TYPES
    )
    machine_lines = "\n".join(
        f"| {machine} | {int((frame['machine_id'] == machine).sum())} | "
        f"{frame.loc[frame['machine_id'] == machine, 'timestamp'].min()} | "
        f"{frame.loc[frame['machine_id'] == machine, 'timestamp'].max()} |"
        for machine in MACHINES
    )
    alarm_lines = "\n".join(f"| {code} | {meaning} |" for code, meaning in ALARM_CODES.items())
    window_start = pd.Timestamp(window["timestamp"].iloc[0])
    window_end = pd.Timestamp(window["timestamp"].iloc[-1])
    text = f"""# Synthetic folder-gluer development dataset

This is a synthetic development dataset created for the ForgeGuard AI academic prototype. It does not represent measurements obtained from a real industrial folder-gluer machine.

It is not a recording from Care Pack, Chengyuan, or any other factory. No value in `synthetic_folder_gluer_dataset.csv` was measured on a physical folder-gluer. The file exists so the machine-learning pipeline can be built and tested before real machine data is available.

## What was generated

- Records: **{count:,}**
- Sample period: 1 second
- Random seed: {seed}
- Machines: `SIM-FG-01` and `SIM-FG-02` (simulator identities, not plant asset numbers)
- Abnormal rows (`anomaly = 1`): **{int(frame['anomaly'].sum()):,}** ({100.0 * anomaly_rate:.2f}%)
- Normal rows (`anomaly = 0`): **{int((frame['anomaly'] == 0).sum()):,}** ({100.0 * (1.0 - anomaly_rate):.2f}%)

The mix is intentionally unbalanced, about three normal rows for every abnormal row. Abnormal rows are spread across several scenario types rather than one generic fault flag.

### Counts by fault_type

| fault_type | rows | share |
| --- | ---: | ---: |
{fault_lines}

### Counts by anomaly_type

`fault_type` and `anomaly_type` use different names for the glue scenario, matching the project field list.

| anomaly_type | rows | share |
| --- | ---: | ---: |
{anomaly_lines}

### Machines

| machine_id | rows | first timestamp | last timestamp |
| --- | ---: | --- | --- |
{machine_lines}

## How the series was built

Rows are not drawn independently. Each machine has a continuous clock. A scenario runs for a contiguous block of seconds, then the next scenario continues from the same motor temperature, glue level, and speed. Normal production blocks sit between fault blocks.

Within a block the simulator keeps a small internal state:

- Motor speed lags the commanded speed.
- Motor current rises with speed and with a slowly changing load.
- Motor temperature and machine temperature move through a thermal lag, so they rise and fall over minutes.
- Feeder speed tracks motor speed through a fixed simulator gear ratio, and belt speed tracks the feeder with a small slip.
- Box feed rate and production rate follow feeder speed and a job efficiency.
- Glue temperature and glue pressure follow setpoints. Glue flow follows production rate and pressure, except in a clog scenario where pressure rises while flow falls.
- Glue level falls while the line is producing and steps upward on a simulated refill.
- Sensor noise and short normal transients are included: acceleration inrush, brief belt slip, planned stops, and nuisance alarms.

Fault magnitude follows a smooth ramp and a random peak, so the start of a fault block overlaps healthy operation. After a fault block ends, temperature and glue temperature recover during the next normal block. Those recovery rows stay labeled `NORMAL`. A single fixed threshold on temperature or current is therefore a weak rule.

Startup from a standstill, planned changeovers (`machine_state = STOPPED`, `downtime_seconds` increasing, `anomaly = 0`), and heavy-but-healthy jobs are included so a stop or a high current is not automatically an anomaly.

## Scenario notes

These are simulator behaviors used to create labels. They are not a claim about a particular installed machine.

| Scenario | fault_type | anomaly_type | Behavior in the simulator |
| --- | --- | --- | --- |
| Healthy production | NORMAL | NONE | Speed, current, temperature, vibration, glue, and production stay coupled. Downtime is zero while the line is running. `alarm_code` is usually 0. |
| Motor overload | MOTOR_OVERLOAD | MOTOR_OVERLOAD | Load and current rise, speed slips down, vibration rises modestly, production eases down, motor temperature follows the higher current with a lag. |
| Excessive vibration | HIGH_VIBRATION | HIGH_VIBRATION | Vibration climbs and wanders, with smaller current and speed disturbances. |
| Overheating | OVERHEATING | OVERHEATING | Cooling is degraded, so motor and machine temperature climb. A severe block can end in a protective stop. |
| Feeder jam | JAM | JAM | Feeder and belt slow relative to the motor, production drops, current rises, `jam_detected` becomes 1 after a delay, and downtime accumulates. |
| Glue system | GLUE_SYSTEM | GLUE_ABNORMALITY | One of: glue cooling, glue overheating, low pressure, or a clog (pressure up, flow down). The drift is gradual. |

## Fields

| Field | Unit or values | Role |
| --- | --- | --- |
| timestamp | `YYYY-MM-DD HH:MM:SS` | Sample time. The two lines run in parallel. |
| machine_id | `SIM-FG-01`, `SIM-FG-02` | Simulator line id. |
| machine_state | STARTING, RUNNING, IDLE, STOPPED, FAULT | Operating state. `FAULT` is only a protective stop. Most abnormal rows remain `RUNNING`. |
| motor_speed_rpm | rpm | Main-drive speed. |
| motor_current_a | A | Drive current. |
| motor_temperature_c | °C | Motor temperature. |
| machine_temperature_c | °C | Frame / section temperature, slower than the motor. |
| vibration_g | g | Vibration magnitude. |
| feeder_speed_mpm | m/min | Feeder speed. |
| belt_speed_mpm | m/min | Transport belt speed. |
| glue_temperature_c | °C | Glue temperature. |
| glue_pressure_bar | bar | Glue pressure. |
| glue_flow_ml_min | ml/min | Glue flow. |
| glue_level_percent | % | Tank level. |
| box_feed_rate | boxes/min | Feed estimate from feeder speed and carton pitch. |
| production_rate | boxes/min | Output estimate after efficiency. |
| jam_detected | 0 or 1 | Jam flag. It can lag a jam and can chatter during healthy running. |
| sensor_status | OK, WARN, FAULT | Coarse sensor health. Usually OK. |
| alarm_code | integer | 0 means no active alarm. |
| downtime_seconds | s | Seconds accumulated in the current stop or confirmed jam. Resets when production resumes. Planned stops also increase it. |
| fault_type | see table above | Scenario label. |
| anomaly | 0 or 1 | 0 healthy, 1 abnormal scenario. |
| anomaly_type | see table above | Abnormal scenario name, or NONE. |

### alarm_code

| code | meaning in this simulator |
| --- | --- |
{alarm_lines}

Alarms are delayed and incomplete on purpose. Healthy rows can carry a short nuisance alarm.

## Simulator summary statistics

Means by `anomaly_type`. Glue faults mix hot and cold cases, so the glue-temperature mean can stay near the healthy mean while the spread is wider. Overlap with `NONE` is expected.

{_means_table(frame)}

Plausibility checks on healthy running rows (simulator self-check, not a calibration against a plant):

| check | value |
| --- | ---: |
| corr(current, speed) | {checks['corr_current_rpm']:.3f} |
| corr(feeder, belt) | {checks['corr_feeder_belt']:.3f} |
| corr(feeder, production) | {checks['corr_feeder_production']:.3f} |
| corr(vibration, speed) | {checks['corr_vibration_rpm']:.3f} |
| corr(glue flow, production) | {checks['corr_glue_flow_production']:.3f} |
| motor temperature lag-1 autocorrelation | {checks['motor_temp_lag1']:.3f} |
| fraction of healthy running steps with falling glue level | {checks['fraction_glue_level_steps_down']:.3f} |
| median motor-temperature rise during an overheating block (°C) | {checks['overheat_episode_rise_median_c']:.2f} |
| glue-temperature standard deviation, abnormal / healthy | {checks['glue_temp_std_ratio']:.2f} |
| glue-pressure standard deviation, abnormal / healthy | {checks['glue_pressure_std_ratio']:.2f} |

## Figures

Signal plots use one {len(window)}-second window on `{window['machine_id'].iloc[0]}` from {window_start} to {window_end}, chosen because it contains several scenario types. Shaded bands are abnormal scenario rows. The anomaly figure shows both full machine timelines.

- `figures/temperature_over_time.png`
- `figures/vibration_over_time.png`
- `figures/motor_current_over_time.png`
- `figures/motor_speed_over_time.png`
- `figures/production_rate_over_time.png`
- `figures/anomaly_occurrences.png`

## Shared pipeline contract

`forgeguard/schema.py` is the common record contract.

Development mode:

```text
Synthetic dataset
    → DatasetSimulator
    → MQTT-shaped records
    → features
    → ML model
    → (later) digital twin and dashboard
```

Production mode, when a broker exists:

```text
PLC / sensors
    → gateway
    → MQTT
    → FastAPI
    → ML model
    → digital twin
    → dashboard
```

`DatasetSimulator` and `MqttMachineSource` both speak `INPUT_COLUMNS`. Feature building (`forgeguard/preprocessing.py`) and scoring (`forgeguard/inference.py`) do not read the CSV path. Live scoring keeps a short per-machine buffer so 1-second and 15-second changes match the batch features.

The classifier does not receive `fault_type`, `anomaly`, `anomaly_type`, `timestamp`, `jam_detected`, `alarm_code`, `downtime_seconds`, or `glue_level_percent`. The first three are labels. The timestamp would memorize this particular schedule. The jam flag, alarm, and downtime counter often restate the event. Glue level falls on a smooth inventory trend and would mark where a scenario sat in the shift. Those fields remain in the schema for storage, display, and future rules.

## Reproduce

```text
python data/generate_dataset.py
python ml/train_models.py
```

Training writes `models/folder_gluer_anomaly_model.joblib` and `ml/evaluation_report.md`. Metrics in that report are scores on this simulator, including a second draw that was not used to fit or select the model.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    print("Generating synthetic folder-gluer development data.")
    print("This is simulated. It is not a factory recording.")
    frame = generate_dataframe(DEFAULT_ROWS, DEFAULT_SEED, START)
    checks = plausibility_checks(frame)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "synthetic_folder_gluer_dataset.csv"
    frame.to_csv(csv_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    window = write_figures(frame, FIGURE_DIR)
    write_description(frame, checks, window, DATA_DIR / "dataset_description.md", DEFAULT_SEED)
    anomaly_share = 100.0 * float(frame["anomaly"].mean())
    print(f"Wrote {len(frame):,} rows to {csv_path}")
    print(f"Abnormal share: {anomaly_share:.2f}%")
    print(frame["anomaly_type"].value_counts().to_string())
    print("Plausibility checks:")
    for name, value in checks.items():
        print(f"  {name}: {value:.4f}")
    print(f"Figures: {FIGURE_DIR}")
    print(f"Description: {DATA_DIR / 'dataset_description.md'}")


if __name__ == "__main__":
    main()
