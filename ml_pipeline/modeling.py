"""Candidate models, noise augmentation and the reference statistics stored with the model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import PHASE_COLUMN, PHASES, RANDOM_STATE
from .features import RAW_MODEL_INPUTS, build_features

# Signals that cannot physically be negative (clipped after adding noise).
NON_NEGATIVE_INPUTS = {"courant_A", "puissance_W", "vitesse_encodeur_brute_RPM", "vitesse_encodeur_filtree_RPM", "vibration_rms_g"}

# Gaussian noise added to a copy of the training rows, as a fraction of each raw signal's
# standard deviation. The recordings are simulated and unrealistically clean (e.g. the
# steady-state current is constant to 5 digits); without jitter a flexible model can
# learn razor-thin thresholds that break on the first real sensor.
NOISE_AUGMENTATION_LEVEL = 0.05
NOISE_AUGMENTATION_COPIES = 1


@dataclass(frozen=True)
class Candidate:
    family: str
    params: dict[str, Any]
    build: Callable[[], ClassifierMixin] = field(repr=False, compare=False)
    complexity: int = 0  # lower = simpler, used to break ties

    @property
    def name(self) -> str:
        details = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.family}({details})"


def _logistic(c: float) -> Callable[[], ClassifierMixin]:
    return lambda: Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=c, max_iter=5000, class_weight="balanced")),
        ]
    )


def _forest(min_samples_leaf: int, n_estimators: int) -> Callable[[], ClassifierMixin]:
    return lambda: RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def _boosting(max_leaf_nodes: int, l2: float) -> Callable[[], ClassifierMixin]:
    return lambda: HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=200,
        l2_regularization=l2,
        early_stopping=False,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def make_candidates(quick: bool = False) -> list[Candidate]:
    """Small, regularisation-focused grid for three model families."""
    if quick:
        return [
            Candidate("logistic_regression", {"C": 1.0}, _logistic(1.0), 0),
            Candidate("random_forest", {"min_samples_leaf": 50, "n_estimators": 40}, _forest(50, 40), 1),
        ]
    return [
        *(Candidate("logistic_regression", {"C": c}, _logistic(c), 0) for c in (0.1, 1.0, 10.0)),
        *(
            Candidate("random_forest", {"min_samples_leaf": leaf, "n_estimators": 150}, _forest(leaf, 150), 1)
            for leaf in (10, 50, 200)
        ),
        *(
            Candidate("hist_gradient_boosting", {"max_leaf_nodes": leaves, "l2_regularization": l2}, _boosting(leaves, l2), 2)
            for leaves, l2 in ((7, 5.0), (15, 1.0))
        ),
    ]


def noise_scale(frame: pd.DataFrame) -> pd.Series:
    """Per-signal standard deviation used to size augmentation and robustness noise."""
    return frame[RAW_MODEL_INPUTS].astype(float).std(ddof=0).replace(0.0, 1e-9)


def add_sensor_noise(frame: pd.DataFrame, level: float, scale: pd.Series, seed: int) -> pd.DataFrame:
    """Copy of ``frame`` with Gaussian noise (``level`` x ``scale``) on every raw model input."""
    rng = np.random.default_rng(seed)
    noisy = frame.copy()
    for column in RAW_MODEL_INPUTS:
        values = noisy[column].to_numpy(dtype=float) + rng.normal(0.0, level * float(scale[column]), len(noisy))
        if column in NON_NEGATIVE_INPUTS:
            values = np.clip(values, 0.0, None)
        noisy[column] = values
    return noisy


def augmented_training_set(
    frame: pd.DataFrame,
    y: np.ndarray,
    level: float = NOISE_AUGMENTATION_LEVEL,
    copies: int = NOISE_AUGMENTATION_COPIES,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Original rows plus ``copies`` noisy replicas (noise sized on ``frame`` itself)."""
    parts = [build_features(frame)]
    labels = [y]
    if level > 0 and copies > 0:
        scale = noise_scale(frame)
        for i in range(copies):
            parts.append(build_features(add_sensor_noise(frame, level, scale, seed + i)))
            labels.append(y)
    return pd.concat(parts, ignore_index=True), np.concatenate(labels)


def healthy_baseline(frame: pd.DataFrame, labels: pd.Series) -> dict[str, dict[str, dict[str, float]]]:
    """Robust (median / MAD) reference of the healthy motor, per operating phase.

    Used by the API to explain a prediction: inputs that sit far from the healthy
    reference (robust z-score) are reported as "flagged features".
    The scale has a floor (5 % of the signal's overall spread) because some simulated
    signals are perfectly constant in the healthy recording.
    """
    spread = frame[RAW_MODEL_INPUTS].astype(float).std(ddof=0)
    healthy = frame[labels.to_numpy() == "sain"]
    baseline: dict[str, dict[str, dict[str, float]]] = {}
    for phase in PHASES:
        rows = healthy[healthy[PHASE_COLUMN] == phase]
        if rows.empty:
            continue
        stats: dict[str, dict[str, float]] = {}
        for column in RAW_MODEL_INPUTS:
            values = rows[column].astype(float)
            median = float(values.median())
            mad = float((values - median).abs().median()) * 1.4826
            stats[column] = {"median": median, "scale": max(mad, 0.05 * float(spread[column]), 1e-9)}
        baseline[phase] = stats
    return baseline


def training_ranges(frame: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Min / max of every raw input per phase, to warn about extrapolation at inference."""
    ranges: dict[str, dict[str, dict[str, float]]] = {}
    for phase in PHASES:
        rows = frame[frame[PHASE_COLUMN] == phase]
        if rows.empty:
            continue
        ranges[phase] = {
            column: {"min": float(rows[column].min()), "max": float(rows[column].max())} for column in RAW_MODEL_INPUTS
        }
    return ranges


def constant_inputs(frame: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """Columns that never change in the training data (the model cannot react to them)."""
    return {c: float(frame[c].iloc[0]) for c in columns if c in frame and frame[c].nunique() == 1}
