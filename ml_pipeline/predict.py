"""Inference: load the trained artifact and explain predictions.

Shared by the FastAPI backend and the command line::

    python -m ml_pipeline.predict data/raw/mesures_capteurs.csv --limit 5
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import EXCLUDED_COLUMNS, MODEL_PATH, PHASE_COLUMN
from .features import RAW_MODEL_INPUTS, build_features

FLAG_Z_THRESHOLD = 4.0  # robust z-score above which an input is reported as anomalous
MAX_FLAGS = 5
RANGE_MARGIN = 0.10  # tolerated extrapolation (fraction of the training range)


class MotorHealthPredictor:
    """Thin wrapper around the joblib artifact produced by ``ml_pipeline.train``."""

    def __init__(self, artifact: Mapping[str, Any]):
        self.artifact = dict(artifact)
        self.estimator = self.artifact["estimator"]
        self.classes: list[str] = list(self.artifact["classes"])
        self.feature_columns: list[str] = list(self.artifact["feature_columns"])

    @classmethod
    def load(cls, path: str | Path = MODEL_PATH) -> "MotorHealthPredictor":
        return cls(joblib.load(Path(path)))

    # ---------------------------------------------------------------- metadata
    @cached_property
    def info(self) -> dict[str, Any]:
        a = self.artifact
        return {
            "model_name": a["model_name"],
            "model_params": a["model_params"],
            "version": a["version"],
            "trained_at": a["trained_at"],
            "classes": self.classes,
            "features": self.feature_columns,
            "raw_inputs": a["raw_inputs"],
            "ignored_inputs": a["excluded_columns"],
            "metrics": a["metrics_summary"],
        }

    # ---------------------------------------------------------------- scoring
    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        matrix = build_features(rows)[self.feature_columns]
        proba = self.estimator.predict_proba(matrix)
        # The estimator is trained on integer codes (index in self.classes); re-order the
        # probability columns to self.classes whatever the estimator's internal order.
        codes = [int(c) for c in self.estimator.classes_]
        order = [codes.index(i) for i in range(len(self.classes))]
        return proba[:, order]

    def explain(self, row: Mapping[str, Any]) -> tuple[list[str], dict[str, float], list[str]]:
        """Return (flagged inputs, robust z-scores vs. healthy motor, warnings) for one reading."""
        phase = str(row.get(PHASE_COLUMN, "regime")).strip().lower()
        baseline = self.artifact["healthy_baseline"].get(phase) or self.artifact["healthy_baseline"]["regime"]
        deviations: dict[str, float] = {}
        for column in RAW_MODEL_INPUTS:
            ref = baseline[column]
            deviations[column] = round((float(row[column]) - ref["median"]) / ref["scale"], 2)
        flagged = sorted(
            (c for c, z in deviations.items() if abs(z) >= FLAG_Z_THRESHOLD),
            key=lambda c: abs(deviations[c]),
            reverse=True,
        )[:MAX_FLAGS]

        warnings: list[str] = []
        if phase == "demarrage":
            warnings.append(
                "Start-up transient: each recording contains a single 1.5 s start-up, so start-up "
                "predictions could not be validated on unseen data. Prefer a steady-state reading."
            )
        ranges = self.artifact["training_ranges"].get(phase, {})
        for column, bounds in ranges.items():
            lo, hi = bounds["min"], bounds["max"]
            margin = RANGE_MARGIN * max(hi - lo, abs(hi) * 0.01, 1e-9)
            value = float(row[column])
            if value < lo - margin or value > hi + margin:
                warnings.append(
                    f"{column}={value:g} is outside the range seen in training "
                    f"[{lo:.4g}, {hi:.4g}]: the prediction is an extrapolation."
                )
        for column, constant in self.artifact["constant_inputs"].items():
            if column in row and row[column] is not None and not np.isclose(float(row[column]), constant):
                warnings.append(
                    f"{column}={float(row[column]):g} but it was constant ({constant:g}) in all training "
                    "recordings: the model cannot account for it."
                )
        return flagged, deviations, warnings

    def predict_one(self, row: Mapping[str, Any]) -> dict[str, Any]:
        frame = pd.DataFrame([dict(row)])
        proba = self.predict_proba(frame)[0]
        best = int(np.argmax(proba))
        flagged, deviations, warnings = self.explain(row)
        return {
            "predicted_class": self.classes[best],
            "confidence": float(proba[best]),
            "probabilities": {c: float(p) for c, p in zip(self.classes, proba)},
            "anomalous_features": flagged,
            "feature_deviations": deviations,
            "warnings": warnings,
            "model_version": self.artifact["version"],
        }

    def predict_many(self, rows: Sequence[Mapping[str, Any]] | pd.DataFrame) -> dict[str, Any]:
        """Score a sequence of readings and aggregate them (mean probability = soft vote)."""
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
        proba = self.predict_proba(frame)
        labels = [self.classes[i] for i in proba.argmax(axis=1)]
        mean = proba.mean(axis=0)
        best = int(np.argmax(mean))
        counts = pd.Series(labels).value_counts()
        return {
            "n_readings": int(len(frame)),
            "predicted_class": self.classes[best],
            "confidence": float(mean[best]),
            "probabilities": {c: float(p) for c, p in zip(self.classes, mean)},
            "class_shares": {c: float(counts.get(c, 0) / len(frame)) for c in self.classes},
            "row_predictions": labels,
            "model_version": self.artifact["version"],
        }


def _main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score sensor readings with the trained motor-health model.")
    parser.add_argument("csv", type=Path, help="CSV with the mesures_capteurs.csv columns")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--limit", type=int, default=None, help="only score the first N rows")
    args = parser.parse_args(argv)

    predictor = MotorHealthPredictor.load(args.model)
    frame = pd.read_csv(args.csv, nrows=args.limit)
    summary = predictor.predict_many(frame)
    summary.pop("row_predictions")
    print(json.dumps(summary, indent=2))
    ignored = [c for c in EXCLUDED_COLUMNS if c in frame.columns]
    if ignored:
        print(f"(ignored columns: {', '.join(ignored)})")


if __name__ == "__main__":
    _main()
