"""Local dashboard for anomaly detection on the synthetic folder-gluer file.

Scores the CSV once at startup with the saved model. There is no MQTT client.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forgeguard.inference import load_model, predict_frame  # noqa: E402

CSV_PATH = ROOT / "data" / "synthetic_folder_gluer_dataset.csv"
MODEL_PATH = ROOT / "models" / "folder_gluer_anomaly_model.joblib"
STATIC_DIR = Path(__file__).resolve().parent / "static"
GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

SERIES_COLUMNS = (
    "motor_temperature_c",
    "machine_temperature_c",
    "vibration_g",
    "motor_current_a",
    "motor_speed_rpm",
    "production_rate",
    "glue_temperature_c",
    "glue_pressure_bar",
)


def _stamp(value) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(ROOT / ".env")


def _dominant(values: pd.Series) -> str:
    """Color a timeline bin only when one label is the majority of its samples."""
    return str(values.value_counts().idxmax())


def _segments(frame: pd.DataFrame, column: str, bridge: int = 4, minimum: int = 8) -> list[dict]:
    """Group model flags into events. Brief healthy gaps inside one type are joined."""
    if frame.empty:
        return []
    labels = frame[column].tolist()
    times = frame["timestamp"].tolist()
    segments: list[dict] = []
    index = 0
    count = len(labels)
    while index < count:
        if labels[index] == "NONE":
            index += 1
            continue
        label = labels[index]
        start = index
        end = index
        cursor = index + 1
        while cursor < count:
            if labels[cursor] == label:
                end = cursor
                cursor += 1
                continue
            if labels[cursor] != "NONE":
                break
            if label in labels[cursor : cursor + bridge + 1]:
                cursor += 1
                continue
            break
        seconds = end - start + 1
        if seconds >= minimum:
            segments.append(
                {
                    "type": label,
                    "start": _stamp(times[start]),
                    "end": _stamp(times[end]),
                    "seconds": seconds,
                }
            )
        index = end + 1
    return segments


def _score_dataset() -> tuple[pd.DataFrame, str]:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing dataset: {CSV_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")
    frame = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    bundle = load_model(MODEL_PATH)
    scores = predict_frame(bundle, frame)
    merged = frame.join(scores.set_index("source_index"))
    merged = merged.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    return merged, str(bundle.get("model_name", "saved model"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Scoring the synthetic dataset with the saved model...")
    app.state.scored, app.state.model_name = _score_dataset()
    print(f"Ready. {len(app.state.scored):,} rows scored with {app.state.model_name}.")
    yield


app = FastAPI(title="ForgeGuard inspection desk", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _scored() -> pd.DataFrame:
    frame = getattr(app.state, "scored", None)
    if frame is None:
        raise HTTPException(status_code=503, detail="The model is still scoring the dataset.")
    return frame


def _machine(frame: pd.DataFrame, machine_id: str) -> pd.DataFrame:
    subset = frame[frame["machine_id"] == machine_id]
    if subset.empty:
        known = sorted(frame["machine_id"].unique())
        raise HTTPException(status_code=404, detail=f"Unknown machine_id. Known values: {known}")
    return subset


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/overview")
def overview() -> dict:
    frame = _scored()
    machines = []
    for machine_id, subset in frame.groupby("machine_id", sort=True):
        if str(machine_id) == "SIM-FG-02":
            continue
        counts = subset["predicted_anomaly_type"].value_counts().to_dict()
        machines.append(
            {
                "id": machine_id,
                "start": _stamp(subset["timestamp"].iloc[0]),
                "end": _stamp(subset["timestamp"].iloc[-1]),
                "rows": int(len(subset)),
                "predicted_counts": {key: int(value) for key, value in counts.items()},
            }
        )
    return {
        "model_name": app.state.model_name,
        "rows": int(len(frame)),
        "machines": machines,
    }


@app.get("/api/timeline")
def timeline(machine_id: str = Query(...)) -> dict:
    subset = _machine(_scored(), machine_id).copy()
    subset["bin"] = subset["timestamp"].dt.floor("20s")
    bins = []
    for stamp, group in subset.groupby("bin", sort=True):
        bins.append(
            {
                "t": _stamp(stamp),
                "predicted": _dominant(group["predicted_anomaly_type"]),
                "simulator": _dominant(group["anomaly_type"]),
            }
        )
    return {
        "machine_id": machine_id,
        "start": _stamp(subset["timestamp"].iloc[0]),
        "end": _stamp(subset["timestamp"].iloc[-1]),
        "bin_seconds": 20,
        "bins": bins,
        "segments": _segments(subset, "predicted_anomaly_type"),
    }


@app.get("/api/window")
def window(
    machine_id: str = Query(...),
    start: str = Query(...),
    minutes: int = Query(30, ge=5, le=120),
) -> dict:
    subset = _machine(_scored(), machine_id)
    start_ts = pd.Timestamp(start)
    end_ts = start_ts + pd.Timedelta(minutes=minutes)
    view = subset[(subset["timestamp"] >= start_ts) & (subset["timestamp"] < end_ts)]
    if view.empty:
        raise HTTPException(status_code=404, detail="That window has no samples.")
    payload = {
        "machine_id": machine_id,
        "start": _stamp(view["timestamp"].iloc[0]),
        "end": _stamp(view["timestamp"].iloc[-1]),
        "minutes": minutes,
        "timestamps": [_stamp(value) for value in view["timestamp"]],
        "predicted_anomaly_type": view["predicted_anomaly_type"].tolist(),
        "simulator_anomaly_type": view["anomaly_type"].tolist(),
    }
    for column in SERIES_COLUMNS:
        payload[column] = [None if pd.isna(value) else round(float(value), 3) for value in view[column]]
    predicted = view["predicted_anomaly_type"]
    simulator = view["anomaly_type"]
    payload["summary"] = {
        "rows": int(len(view)),
        "predicted_anomalies": int(predicted.ne("NONE").sum()),
        "predicted_counts": {key: int(value) for key, value in predicted.value_counts().to_dict().items()},
        "simulator_agreement": float((predicted == simulator).mean()),
    }
    return payload


@app.get("/api/playback")
def playback(machine_id: str = Query(...)) -> dict:
    """One sample per second for the 3D line. Feeder speed is metres per minute."""
    subset = _machine(_scored(), machine_id)
    samples = []
    for row in subset.itertuples(index=False):
        samples.append(
            {
                "t": _stamp(row.timestamp),
                "feeder_speed_mpm": round(float(row.feeder_speed_mpm), 2),
                "belt_speed_mpm": round(float(row.belt_speed_mpm), 2),
                "motor_speed_rpm": round(float(row.motor_speed_rpm), 1),
                "vibration_g": round(float(row.vibration_g), 3),
                "motor_temperature_c": round(float(row.motor_temperature_c), 1),
                "machine_temperature_c": round(float(row.machine_temperature_c), 1),
                "motor_current_a": round(float(row.motor_current_a), 2),
                "production_rate": round(float(row.production_rate), 1),
                "glue_temperature_c": round(float(row.glue_temperature_c), 1),
                "glue_pressure_bar": round(float(row.glue_pressure_bar), 3),
                "glue_flow_ml_min": round(float(row.glue_flow_ml_min), 2),
                "glue_level_percent": round(float(row.glue_level_percent), 1),
                "predicted": row.predicted_anomaly_type,
            }
        )
    return {"machine_id": machine_id, "samples": samples}


class LiveSample(BaseModel):
    feeder_speed_mpm: float = 0
    belt_speed_mpm: float = 0
    motor_speed_rpm: float = 0
    vibration_g: float = 0
    motor_temperature_c: float = 25
    machine_temperature_c: float = 25
    motor_current_a: float = 0
    production_rate: float = 0
    glue_temperature_c: float = 166
    glue_pressure_bar: float = 2.76
    glue_flow_ml_min: float = 39
    glue_level_percent: float = 70
    predicted: str = "NONE"


@app.post("/api/live")
def set_live(body: LiveSample) -> dict:
    """Latest ESP32 reading. The dashboard applies it to the 3D line."""
    sample = body.model_dump()
    sample["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
    sample["predicted"] = sample["predicted"] or "NONE"
    app.state.live = {"sample": sample, "at": time.monotonic()}
    return {"ok": True}


@app.get("/api/live")
def get_live() -> dict:
    live = getattr(app.state, "live", None)
    if not live:
        return {"connected": False}
    age = time.monotonic() - live["at"]
    return {
        "connected": age < 30,
        "age_seconds": round(age, 1),
        "sample": live["sample"],
    }


class IncidentRequest(BaseModel):
    machine_id: str
    start: str
    type: str


def _span(values: pd.Series) -> dict:
    return {
        "start": round(float(values.iloc[0]), 2),
        "end": round(float(values.iloc[-1]), 2),
        "min": round(float(values.min()), 2),
        "max": round(float(values.max()), 2),
    }


def _incident_window(machine_id: str, start: str, fault_type: str) -> pd.DataFrame:
    subset = _machine(_scored(), machine_id).reset_index(drop=True)
    start_ts = pd.Timestamp(start)
    matches = subset.index[subset["timestamp"] == start_ts].tolist()
    if not matches:
        raise HTTPException(status_code=404, detail="That detection is not on this line.")
    origin = int(matches[0])
    begin = max(0, origin - 10)
    end = min(len(subset) - 1, begin + 59)
    window = subset.iloc[begin : end + 1].copy()
    if fault_type not in set(window["predicted_anomaly_type"]):
        raise HTTPException(status_code=404, detail="That detection is not in this 60-second window.")
    return window


def _incident_prompt(machine_id: str, fault_type: str, window: pd.DataFrame) -> str:
    flagged = window[window["predicted_anomaly_type"] == fault_type]
    fields = {
        "feeder_speed_mpm": "feeder speed m/min",
        "production_rate": "production per minute",
        "motor_speed_rpm": "motor speed rpm",
        "motor_current_a": "motor current A",
        "motor_temperature_c": "motor temperature C",
        "vibration_g": "vibration g",
        "glue_temperature_c": "glue temperature C",
    }
    lines = [
        "Explain this synthetic folder-gluer incident for an academic demo.",
        "The readings are simulated. They are not a real factory alarm.",
        f"Line: {machine_id}",
        f"Model call: {fault_type}",
        f"Window: {_stamp(window['timestamp'].iloc[0])} to {_stamp(window['timestamp'].iloc[-1])} ({len(window)} seconds)",
        f"Seconds labeled {fault_type}: {len(flagged)}",
    ]
    for column, name in fields.items():
        span = _span(window[column])
        lines.append(
            f"{name}: start {span['start']}, end {span['end']}, min {span['min']}, max {span['max']}"
        )
    lines.append(
        "Return JSON with explanation and recommendations. "
        "explanation is one detailed paragraph of what changed in this window and why that model call fits these numbers. "
        "recommendations is exactly three short operator checks for this kind of folder-gluer fault. "
        "Use only the numbers above. Do not mention cyberattacks."
    )
    return "\n".join(lines)


def _gemini_explain(prompt: str) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Set GEMINI_API_KEY before asking Gemini for an explanation.",
        )
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "thinkingConfig": {"thinkingLevel": "minimal"},
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "explanation": {"type": "STRING"},
                    "recommendations": {"type": "ARRAY", "items": {"type": "STRING"}},
                },
                "required": ["explanation", "recommendations"],
            },
        },
    }
    request = urllib.request.Request(
        GEMINI_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        if "thinkingLevel" in detail or "thinkingConfig" in detail:
            body["generationConfig"].pop("thinkingConfig", None)
            request = urllib.request.Request(
                GEMINI_URL,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as retry_error:
                retry_error.read()
                raise HTTPException(status_code=502, detail="Gemini could not explain this incident.") from retry_error
        else:
            raise HTTPException(status_code=502, detail="Gemini could not explain this incident.") from error
    except urllib.error.URLError as error:
        raise HTTPException(status_code=502, detail="Gemini could not be reached.") from error

    parts = ((payload.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    texts = [part.get("text", "") for part in parts if part.get("text") and not part.get("thought")]
    if not texts:
        raise HTTPException(status_code=502, detail="Gemini returned no explanation.")
    try:
        parsed = json.loads(texts[-1])
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=502, detail="Gemini returned an unreadable explanation.") from error
    explanation = str(parsed.get("explanation", "")).strip()
    recommendations = [str(item).strip() for item in parsed.get("recommendations", []) if str(item).strip()]
    if not explanation or not recommendations:
        raise HTTPException(status_code=502, detail="Gemini returned an incomplete explanation.")
    return {"explanation": explanation, "recommendations": recommendations[:3]}


@app.post("/api/incident")
def incident(body: IncidentRequest) -> dict:
    cache = getattr(app.state, "explanations", None)
    if cache is None:
        cache = {}
        app.state.explanations = cache
    key = (body.machine_id, body.start, body.type)
    if key in cache:
        return cache[key]
    window = _incident_window(body.machine_id, body.start, body.type)
    result = _gemini_explain(_incident_prompt(body.machine_id, body.type, window))
    result.update(
        {
            "machine_id": body.machine_id,
            "start": _stamp(window["timestamp"].iloc[0]),
            "end": _stamp(window["timestamp"].iloc[-1]),
            "type": body.type,
            "model": GEMINI_MODEL,
        }
    )
    cache[key] = result
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8765)
