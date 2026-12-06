"""Data-source adapters.

Development and production meet at MachineRecord batches. Replacing the
synthetic CSV with a live MQTT subscription should not change preprocessing
or the model.

Development path
    Synthetic dataset → DatasetSimulator → records → features → model

Production path
    PLC / sensors → gateway → MQTT → MqttMachineSource → records → features → model
"""

from __future__ import annotations

import os
from typing import Iterator, Protocol

import pandas as pd

from forgeguard.schema import INPUT_COLUMNS, validate_inputs, validate_training_frame


class MachineDataSource(Protocol):
    """Anything that can supply folder-gluer records in schema order."""

    def load(self) -> pd.DataFrame:
        """Return a batch of records. Labels are included only in development."""


class SyntheticCsvSource:
    """Development source. Reads the labeled synthetic CSV."""

    def __init__(self, path: str) -> None:
        self.path = path

    def load(self) -> pd.DataFrame:
        frame = pd.read_csv(self.path)
        return validate_training_frame(frame)


class DatasetSimulator:
    """Replay a dataset in time order, as a stand-in for a live sample stream.

    Each yielded dict has the same fields a gateway payload will have.
    Labels are included when the frame has them, so offline evaluation can
    compare predictions with the simulator's scenario tags.
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        if {"fault_type", "anomaly", "anomaly_type"}.issubset(frame.columns):
            ordered = validate_training_frame(frame)
        else:
            ordered = validate_inputs(frame)
        self.frame = ordered.sort_values(["timestamp", "machine_id"]).reset_index(drop=True)

    def __iter__(self) -> Iterator[dict]:
        for payload in self.frame.to_dict(orient="records"):
            payload["timestamp"] = pd.Timestamp(payload["timestamp"]).isoformat(sep=" ")
            for column in ("jam_detected", "alarm_code", "downtime_seconds"):
                payload[column] = int(payload[column])
            if "anomaly" in payload:
                payload["anomaly"] = int(payload["anomaly"])
            yield payload

    def __len__(self) -> int:
        return int(len(self.frame))


class MqttMachineSource:
    """Production source. Same records as SyntheticCsvSource.load().

    The broker is intentionally not opened in this academic prototype.
    Wire a client later inside load()/iter_messages(); callers that already
    depend on MachineDataSource and record_from_mapping stay as they are.
    """

    def __init__(self, host: str, port: int, topic: str) -> None:
        self.host = host
        self.port = port
        self.topic = topic

    @classmethod
    def from_env(cls) -> "MqttMachineSource":
        host = os.environ.get("FORGEGUARD_MQTT_HOST", "")
        port = int(os.environ.get("FORGEGUARD_MQTT_PORT", "1883"))
        topic = os.environ.get("FORGEGUARD_MQTT_TOPIC", "forguard/folder-gluer/telemetry")
        if not host:
            raise RuntimeError(
                "MQTT ingest is not configured. Set FORGEGUARD_MQTT_HOST to use "
                "the production path. Development mode uses SyntheticCsvSource."
            )
        return cls(host=host, port=port, topic=topic)

    def load(self) -> pd.DataFrame:
        raise RuntimeError(
            "MQTT batch load is not connected. Subscribe with iter_messages() "
            "once a broker client is added. Payload fields must match "
            f"{list(INPUT_COLUMNS)}."
        )

    def iter_messages(self) -> Iterator[dict]:
        raise RuntimeError(
            f"MQTT subscribe is not implemented yet ({self.host}:{self.port} {self.topic}). "
            "Parse each payload with forgeguard.schema.record_from_mapping so it "
            "matches DatasetSimulator."
        )
