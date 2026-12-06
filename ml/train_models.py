"""Train and compare anomaly-type classifiers on the synthetic development set.

The episode holdout is used only to choose a model. A second simulator draw
is scored after that choice and is not used for fitting or selection.

    python ml/train_models.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "data") not in sys.path:
    sys.path.insert(0, str(ROOT / "data"))

from forgeguard.inference import predict_frame  # noqa: E402
from forgeguard.preprocessing import LiveFeatureBuffer, build_features  # noqa: E402
from forgeguard.schema import (  # noqa: E402
    CATEGORICAL_FEATURES,
    CLASS_ORDER,
    NUMERIC_MODEL_FEATURES,
    validate_training_frame,
)
from forgeguard.sources import DatasetSimulator, SyntheticCsvSource  # noqa: E402
from generate_dataset import generate_dataframe  # noqa: E402

DATA_CSV = ROOT / "data" / "synthetic_folder_gluer_dataset.csv"
MODEL_PATH = ROOT / "models" / "folder_gluer_anomaly_model.joblib"
REPORT_PATH = ROOT / "ml" / "evaluation_report.md"
FIGURE_DIR = ROOT / "ml" / "figures"
METRICS_PATH = ROOT / "models" / "metrics.json"
UNSEEN_SEED = 424242
UNSEEN_ROWS = 6_000
UNSEEN_START = datetime(2026, 4, 6, 8, 0, 0)
HOLDOUT_SEED = 7

DISCLAIMER = (
    "This is a synthetic development dataset created for the ForgeGuard AI "
    "academic prototype. It does not represent measurements obtained from a "
    "real industrial folder-gluer machine. Scores below are simulator scores. "
    "They are not evidence that the model detects real faults."
)


def _episode_ids(frame: pd.DataFrame) -> pd.Series:
    ordered = frame.sort_values(["machine_id", "timestamp"])
    machine_change = ordered["machine_id"].ne(ordered["machine_id"].shift())
    type_change = ordered["anomaly_type"].ne(ordered["anomaly_type"].shift())
    delta = ordered.groupby("machine_id", sort=False)["timestamp"].diff().dt.total_seconds()
    time_gap = delta.isna() | delta.gt(1.5)
    identifiers = (machine_change | type_change | time_gap).cumsum()
    episode = pd.Series(index=frame.index, dtype="int64")
    episode.loc[ordered.index] = identifiers.to_numpy()
    return episode


def _holdout_mask(frame: pd.DataFrame, episode: pd.Series, fraction: float = 0.2) -> pd.Series:
    rng = np.random.default_rng(HOLDOUT_SEED)
    test_ids: list[int] = []
    for label in CLASS_ORDER:
        ids = episode.loc[frame["anomaly_type"].eq(label)].unique()
        ids = np.array(sorted(ids))
        rng.shuffle(ids)
        if len(ids) == 1:
            continue
        take = max(1, int(round(len(ids) * fraction)))
        take = min(take, len(ids) - 1)
        test_ids.extend(int(value) for value in ids[:take])
    return episode.isin(test_ids)


def _preprocessor(scale: bool) -> ColumnTransformer:
    numeric_steps: list[tuple] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), list(NUMERIC_MODEL_FEATURES)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )


def _candidates() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("preprocess", _preprocessor(scale=True)),
                (
                    "model",
                    LogisticRegression(
                        C=0.4,
                        max_iter=900,
                        class_weight="balanced",
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocess", _preprocessor(scale=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=8,
                        min_samples_leaf=30,
                        min_samples_split=60,
                        max_features=0.5,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("preprocess", _preprocessor(scale=False)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_depth=4,
                        learning_rate=0.06,
                        max_iter=250,
                        min_samples_leaf=40,
                        l2_regularization=1.0,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
    }


def _binary_scores(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    actual = y_true.ne("NONE").astype(int)
    predicted = pd.Series(y_pred).ne("NONE").astype(int).to_numpy()
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
    }


def _multiclass_scores(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0, labels=list(CLASS_ORDER))),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0, labels=list(CLASS_ORDER))),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0, labels=list(CLASS_ORDER))),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0, labels=list(CLASS_ORDER))),
    }


def _matrix_table(y_true: pd.Series, y_pred: np.ndarray) -> tuple[np.ndarray, str]:
    matrix = confusion_matrix(y_true, y_pred, labels=list(CLASS_ORDER))
    header = "| true \\ predicted | " + " | ".join(CLASS_ORDER) + " |"
    rule = "| --- | " + " | ".join("---:" for _ in CLASS_ORDER) + " |"
    lines = [header, rule]
    for label, row in zip(CLASS_ORDER, matrix):
        cells = " | ".join(str(int(value)) for value in row)
        lines.append(f"| {label} | {cells} |")
    return matrix, "\n".join(lines)


def _save_confusion_figure(matrix: np.ndarray, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 7.4))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(CLASS_ORDER)), list(CLASS_ORDER), rotation=30, ha="right")
    ax.set_yticks(range(len(CLASS_ORDER)), list(CLASS_ORDER))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    limit = matrix.max() if matrix.size else 1
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            color = "white" if value > limit * 0.55 else "#1f2937"
            ax.text(col_index, row_index, str(int(value)), ha="center", va="center", color=color, fontsize=8)
    fig.text(0.01, 0.01, "Synthetic simulator labels", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _feature_rows(pipeline: Pipeline, limit: int = 12) -> list[tuple[str, float]]:
    preprocessor = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]
    names = list(preprocessor.get_feature_names_out())
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.mean(np.abs(estimator.coef_), axis=0)
    else:
        return []
    order = np.argsort(values)[::-1][:limit]
    return [(names[index], float(values[index])) for index in order]


def _baseline_macro_f1(y_train: pd.Series, y_test: pd.Series) -> float:
    majority = y_train.value_counts().idxmax()
    predicted = np.full(len(y_test), majority)
    return float(f1_score(y_test, predicted, average="macro", zero_division=0, labels=list(CLASS_ORDER)))


def _streaming_matches(bundle: dict, frame: pd.DataFrame) -> str:
    """Score one machine through the live buffer and compare the last row to the batch model."""
    machine_id = frame["machine_id"].iloc[0]
    subset = frame[frame["machine_id"] == machine_id].sort_values("timestamp").head(40)
    batch = predict_frame(bundle, subset)
    last_source = subset.index[-1]
    batch_label = batch.loc[batch["source_index"] == last_source, "predicted_anomaly_type"].iloc[0]
    buffer = LiveFeatureBuffer(history=20)
    stream = DatasetSimulator(subset)
    live_label = None
    for record in stream:
        window = buffer.push(record)
        if len(window) < 20:
            continue
        scored = predict_frame(bundle, window)
        live_label = scored.iloc[-1]["predicted_anomaly_type"]
    if live_label is None:
        return "Streaming check did not accumulate a full window."
    status = "matched" if live_label == batch_label else "differed from"
    return (
        f"Live buffer prediction for the last row of a 40-sample {machine_id} prefix "
        f"{status} the batch prediction (`{live_label}` vs `{batch_label}`)."
    )


def _fit_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features = build_features(frame)
    labels = frame.loc[features.index, "anomaly_type"]
    columns = list(NUMERIC_MODEL_FEATURES) + list(CATEGORICAL_FEATURES)
    return features.loc[:, columns], labels


def main() -> None:
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Missing {DATA_CSV}. Run python data/generate_dataset.py first.")
    source = SyntheticCsvSource(DATA_CSV)
    frame = source.load()
    episode = _episode_ids(frame)
    test_mask = _holdout_mask(frame, episode)
    # Features are built on the intact series so a held-out block does not
    # become a false step between the rows on either side of it.
    x_all, y_all = _fit_features(frame)
    train_mask = ~test_mask.loc[x_all.index]
    holdout_mask = test_mask.loc[x_all.index]
    x_train, y_train = x_all.loc[train_mask], y_all.loc[train_mask]
    x_holdout, y_holdout = x_all.loc[holdout_mask], y_all.loc[holdout_mask]

    results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    for name, pipeline in _candidates().items():
        print(f"Training {name}...")
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_holdout)
        multi = _multiclass_scores(y_holdout, predicted)
        binary = _binary_scores(y_holdout, predicted)
        matrix, table = _matrix_table(y_holdout, predicted)
        report = classification_report(
            y_holdout,
            predicted,
            labels=list(CLASS_ORDER),
            zero_division=0,
            digits=3,
        )
        results[name] = {
            "multiclass": multi,
            "binary": binary,
            "report": report,
            "matrix": matrix,
            "table": table,
        }
        fitted[name] = pipeline
        print(
            f"  holdout macro F1 {multi['f1_macro']:.3f}  "
            f"binary F1 {binary['f1']:.3f}  accuracy {multi['accuracy']:.3f}"
        )

    baseline = _baseline_macro_f1(y_train, y_holdout)
    selected = max(results, key=lambda name: results[name]["multiclass"]["f1_macro"])
    # Prefer the simpler model when macro F1 is effectively tied.
    best_score = results[selected]["multiclass"]["f1_macro"]
    for name in ("logistic_regression", "random_forest", "hist_gradient_boosting"):
        if best_score - results[name]["multiclass"]["f1_macro"] <= 0.005:
            selected = name
            break

    print(f"Selected {selected} on the episode holdout. Scoring unseen synthetic draw...")
    unseen = validate_training_frame(
        generate_dataframe(UNSEEN_ROWS, UNSEEN_SEED, UNSEEN_START)
    )
    x_unseen, y_unseen = _fit_features(unseen)
    unseen_pred = fitted[selected].predict(x_unseen)
    unseen_multi = _multiclass_scores(y_unseen, unseen_pred)
    unseen_binary = _binary_scores(y_unseen, unseen_pred)
    unseen_matrix, unseen_table = _matrix_table(y_unseen, unseen_pred)
    unseen_report = classification_report(
        y_unseen,
        unseen_pred,
        labels=list(CLASS_ORDER),
        zero_division=0,
        digits=3,
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": fitted[selected],
        "model_name": selected,
        "task": "anomaly_type",
        "class_order": list(CLASS_ORDER),
        "numeric_features": list(NUMERIC_MODEL_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "trained_on": "synthetic_development_dataset",
        "disclaimer": DISCLAIMER,
    }
    joblib.dump(bundle, MODEL_PATH)

    _save_confusion_figure(
        results[selected]["matrix"],
        f"Holdout confusion matrix — {selected} (synthetic)",
        FIGURE_DIR / "confusion_matrix_holdout.png",
    )
    _save_confusion_figure(
        unseen_matrix,
        f"Unseen synthetic confusion matrix — {selected}",
        FIGURE_DIR / "confusion_matrix_unseen.png",
    )

    streaming_note = _streaming_matches(bundle, unseen)
    importance_lines = "\n".join(
        f"| `{name}` | {value:.4f} |" for name, value in _feature_rows(fitted[selected])
    )
    comparison_lines = [
        "| model | accuracy | balanced accuracy | precision macro | recall macro | F1 macro | F1 weighted | binary precision | binary recall | binary F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, payload in results.items():
        multi = payload["multiclass"]
        binary = payload["binary"]
        mark = " (selected)" if name == selected else ""
        comparison_lines.append(
            f"| {name}{mark} | {multi['accuracy']:.3f} | {multi['balanced_accuracy']:.3f} | "
            f"{multi['precision_macro']:.3f} | {multi['recall_macro']:.3f} | {multi['f1_macro']:.3f} | "
            f"{multi['f1_weighted']:.3f} | {binary['precision']:.3f} | {binary['recall']:.3f} | {binary['f1']:.3f} |"
        )

    train_counts = y_train.value_counts().to_dict()
    holdout_counts = y_holdout.value_counts().to_dict()
    split_lines = "\n".join(
        f"| {label} | {int(train_counts.get(label, 0))} | {int(holdout_counts.get(label, 0))} |"
        for label in CLASS_ORDER
    )
    metrics_payload = {
        "disclaimer": DISCLAIMER,
        "selected_model": selected,
        "holdout": {name: {"multiclass": payload["multiclass"], "binary": payload["binary"]} for name, payload in results.items()},
        "majority_baseline_macro_f1": baseline,
        "unseen": {"multiclass": unseen_multi, "binary": unseen_binary, "rows": UNSEEN_ROWS, "seed": UNSEEN_SEED},
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    report = f"""# Model evaluation (synthetic development data)

{DISCLAIMER}

## Task

Predict `anomaly_type` from process measurements. `anomaly` is then 1 when the predicted type is not `NONE`.

Features are the sensor and state fields plus trailing 1-second and 15-second changes and short rolling statistics. Labels, `timestamp`, `jam_detected`, `alarm_code`, `downtime_seconds`, and `glue_level_percent` are withheld. Glue level is a smooth inventory trend in this simulator, so it marks when a scenario occurred rather than which fault is present.

Models:

- L2 logistic regression (scaled numeric inputs), a linear baseline
- Random forest
- Histogram gradient boosting

Selection rule: highest macro-averaged F1 on an episode holdout from `data/synthetic_folder_gluer_dataset.csv`. If two models are within 0.005 macro F1, the simpler one is kept (logistic regression, then random forest, then gradient boosting). The unseen draw is scored only after selection.

## Split

Whole scenarios are held out, stratified by `anomaly_type`, so adjacent seconds from the same fault block do not sit on both sides of the split. About 20% of episodes per class are held out. The first row of each machine-class run can remain in training when a class has only one episode.

| anomaly_type | train rows | holdout rows |
| --- | ---: | ---: |
{split_lines}

Majority-class macro F1 on the holdout (always predict the training majority label): **{baseline:.3f}**.

## Holdout comparison

{chr(10).join(comparison_lines)}

Selected model: **{selected}**.

Holdout classification report for the selected model:

```text
{results[selected]['report']}
```

Holdout confusion matrix (rows are true labels):

{results[selected]['table']}

Figure: `ml/figures/confusion_matrix_holdout.png`.

## Unseen synthetic draw

A second simulator run of {UNSEEN_ROWS:,} rows, seed {UNSEEN_SEED}, starting {UNSEEN_START.isoformat(sep=' ')}. It was not used to fit the models or to choose among them. It is still synthetic data from the same generator.

| metric | value |
| --- | ---: |
| accuracy | {unseen_multi['accuracy']:.3f} |
| balanced accuracy | {unseen_multi['balanced_accuracy']:.3f} |
| precision macro | {unseen_multi['precision_macro']:.3f} |
| recall macro | {unseen_multi['recall_macro']:.3f} |
| F1 macro | {unseen_multi['f1_macro']:.3f} |
| F1 weighted | {unseen_multi['f1_weighted']:.3f} |
| binary anomaly precision | {unseen_binary['precision']:.3f} |
| binary anomaly recall | {unseen_binary['recall']:.3f} |
| binary anomaly F1 | {unseen_binary['f1']:.3f} |

```text
{unseen_report}
```

{unseen_table}

Figure: `ml/figures/confusion_matrix_unseen.png`.

## Features the selected model relied on

Importance is impurity importance for the tree models and mean absolute coefficient for logistic regression. It is a training-set diagnostic, not a causal ranking.

| feature | score |
| --- | ---: |
{importance_lines}

## Interface check

{streaming_note}

Batch training and the live buffer call `build_features` and `predict_frame`. A future MQTT payload that matches `INPUT_COLUMNS` can use the same path.

## Limits

Healthy heavy jobs, acceleration inrush, planned stops, and thermal recovery after a fault overlap the fault scenarios. Early seconds of a ramped fault still carry the fault label while the signals are close to healthy operation. That overlap is why accuracy is not a fixed-threshold exercise, and why a perfect score is not the goal.

Do not describe these scores as performance on a real folder-gluer or on real sensor attacks.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Unseen macro F1 {unseen_multi['f1_macro']:.3f}  binary F1 {unseen_binary['f1']:.3f}")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
