"""Single inference entry point for batch frames and live buffers."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from forgeguard.preprocessing import build_features
from forgeguard.schema import CATEGORICAL_FEATURES, NUMERIC_MODEL_FEATURES


def load_model(path: str | Path) -> dict:
    bundle = joblib.load(path)
    if "model" not in bundle:
        raise ValueError(f"Model file does not contain a ForgeGuard bundle: {path}")
    return bundle


def predict_frame(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Score every row. `frame` must include the input schema columns.

    Labels are ignored when they are present. Row order in the result follows
    the time-sorted feature frame, and `source_index` points back at `frame`.
    """
    features = build_features(frame)
    model_columns = list(NUMERIC_MODEL_FEATURES) + list(CATEGORICAL_FEATURES)
    predicted = bundle["model"].predict(features.loc[:, model_columns])
    result = pd.DataFrame(
        {
            "source_index": features.index,
            "predicted_anomaly_type": predicted,
        }
    )
    result["predicted_anomaly"] = (
        result["predicted_anomaly_type"].ne("NONE").astype(int)
    )
    return result.reset_index(drop=True)
