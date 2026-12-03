"""Metrics, robustness checks, leakage audit and report figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split  # noqa: E402

from .config import CLASSES, PHASE_COLUMN, RANDOM_STATE, TARGET_COLUMN, TIME_COLUMN  # noqa: E402
from .features import build_features  # noqa: E402
from .modeling import add_sensor_noise  # noqa: E402
from .splits import chronological_holdout  # noqa: E402

CLASS_COLORS = {
    "sain": "#2E7D32",
    "usure_roulements": "#6A1B9A",
    "surchauffe": "#C62828",
    "desequilibre": "#1565C0",
    "surcharge": "#EF6C00",
}
CLASS_LABELS_EN = {
    "sain": "healthy",
    "usure_roulements": "bearing wear",
    "surchauffe": "overheating",
    "desequilibre": "unbalance",
    "surcharge": "overload",
}


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None = None) -> dict[str, Any]:
    """Labels are integer codes = index in ``CLASSES`` (so probability columns follow CLASSES)."""
    labels = list(range(len(CLASSES)))
    out: dict[str, Any] = {
        "n_rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
    }
    if proba is not None:
        out["log_loss"] = float(log_loss(y_true, np.clip(proba, 1e-12, 1.0), labels=labels))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=CLASSES, output_dict=True, zero_division=0
    )
    out["per_class"] = {
        c: {k: float(report[c][k]) for k in ("precision", "recall", "f1-score", "support")} for c in CLASSES
    }
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out


def window_vote_accuracy(proba: np.ndarray, frame: pd.DataFrame, y_true: np.ndarray, window: int) -> dict[str, Any]:
    """Average the probabilities of consecutive readings (non-overlapping windows) and score."""
    hits, total = 0, 0
    labels = frame[TARGET_COLUMN].to_numpy()
    for trial in pd.unique(labels):
        idx = np.flatnonzero(labels == trial)
        for start in range(0, len(idx) - window + 1, window):
            block = idx[start : start + window]
            hits += int(proba[block].mean(axis=0).argmax() == y_true[block[0]])
            total += 1
    return {"window_samples": window, "n_windows": total, "accuracy": float(hits / total) if total else float("nan")}


FEATURE_GROUPS = {
    "electrical (current, power, power/speed)": ["courant_A", "puissance_W", "power_per_rpm"],
    "speed (encoder)": ["vitesse_encodeur_brute_RPM", "vitesse_encodeur_filtree_RPM"],
    "thermal (temperatures)": ["temperature_mesuree_C", "temperature_filtree_C"],
    "vibration (accelerometer)": ["vibration_rms_g", "ax_g", "ay_g", "az_dynamique_g", "vib_horizontal_g", "vib_vector_g"],
    "operating phase": ["phase_regime"],
}


def grouped_permutation_importance(
    model: Any, X: pd.DataFrame, y_true: np.ndarray, n_repeats: int = 5
) -> dict[str, dict[str, float]]:
    """Macro-F1 drop when a whole sensor group is shuffled (rows permuted jointly).

    Single-feature permutation under-rates redundant signals (current, power and
    power/speed carry the same information), so importance is reported per group.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    base = f1_score(y_true, model.predict(X), average="macro")
    out: dict[str, dict[str, float]] = {}
    for group, columns in FEATURE_GROUPS.items():
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            shuffled[columns] = X[columns].to_numpy()[order]
            drops.append(base - f1_score(y_true, model.predict(shuffled), average="macro"))
        out[group] = {"mean": float(np.mean(drops)), "std": float(np.std(drops))}
    return out


def noise_robustness(
    model: Any, frame: pd.DataFrame, y_true: np.ndarray, levels: list[float], scale: pd.Series
) -> list[float]:
    """Accuracy on ``frame`` after adding Gaussian sensor noise of increasing strength."""
    scores = []
    for i, level in enumerate(levels):
        noisy = frame if level == 0 else add_sensor_noise(frame, level, scale, seed=1000 + i)
        scores.append(float(accuracy_score(y_true, model.predict(build_features(noisy)))))
    return scores


CLOCK_COLUMNS = [TIME_COLUMN, "counts", "position_deg"]


def _raw_matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    matrix = frame[columns].copy()
    if PHASE_COLUMN in matrix:
        matrix[PHASE_COLUMN] = (matrix[PHASE_COLUMN] == "regime").astype(float)
    return matrix


def _reset_counters(frame: pd.DataFrame) -> pd.DataFrame:
    """Re-base time and encoder counters to 0, as after a controller restart."""
    reset = frame.copy()
    for column in CLOCK_COLUMNS:
        reset[column] = reset[column] - reset.groupby(TARGET_COLUMN)[column].transform("min")
    return reset


def leakage_audit(df: pd.DataFrame, y: np.ndarray, model: Any, raw_columns: list[str]) -> dict[str, Any]:
    """Why ``temps_s`` / ``counts`` / ``position_deg`` are excluded.

    1. On their own, these clock-like columns predict the class far above chance with a
       random row split: they identify *the recording*, not the motor condition.
    2. They reset at every controller restart. A gradient-boosting model trained on all
       17 raw columns (the original approach) is compared with this project's model on
       the test block, with the counters as recorded and re-based to 0.
    """
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    clock = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE)
    clock.fit(df[CLOCK_COLUMNS].iloc[tr], y[tr])
    clock_acc = float(accuracy_score(y[te], clock.predict(df[CLOCK_COLUMNS].iloc[te])))

    dev, test = chronological_holdout(df)
    test_frame, test_reset = df.iloc[test], _reset_counters(df.iloc[test])
    leaky = HistGradientBoostingClassifier(max_iter=300, max_depth=5, learning_rate=0.05, random_state=RANDOM_STATE)
    leaky.fit(_raw_matrix(df.iloc[dev], raw_columns), y[dev])
    rows = [
        {
            "model": "gradient boosting on all 17 raw columns (original approach)",
            "accuracy_as_recorded": float(accuracy_score(y[test], leaky.predict(_raw_matrix(test_frame, raw_columns)))),
            "accuracy_counters_reset": float(accuracy_score(y[test], leaky.predict(_raw_matrix(test_reset, raw_columns)))),
        },
        {
            "model": "this project (sensor physics only)",
            "accuracy_as_recorded": float(accuracy_score(y[test], model.predict(build_features(test_frame)))),
            "accuracy_counters_reset": float(accuracy_score(y[test], model.predict(build_features(test_reset)))),
        },
    ]
    return {
        "majority_class_baseline": float(np.bincount(y).max() / len(y)),
        "clock_and_counters_only_random_split_accuracy": clock_acc,
        "counter_reset_test": rows,
    }


# ------------------------------------------------------------------------- figures
def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_signatures(df: pd.DataFrame, path: Path) -> None:
    signals = [
        ("courant_A", "Current (A)"),
        ("vitesse_encodeur_filtree_RPM", "Filtered speed (RPM)"),
        ("temperature_filtree_C", "Filtered temperature (°C)"),
        ("vibration_rms_g", "Vibration RMS (g)"),
    ]
    fig, axes = plt.subplots(len(signals), 1, figsize=(11, 9), sharex=True)
    for ax, (column, label) in zip(axes, signals):
        for trial in reversed(CLASSES):  # healthy drawn last so it stays visible on overlaps
            rows = df[df[TARGET_COLUMN] == trial]
            ax.plot(rows[TIME_COLUMN], rows[column], lw=0.8, color=CLASS_COLORS[trial], label=f"{trial} ({CLASS_LABELS_EN[trial]})")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0].set_ylim(0, 0.3)
    axes[0].legend(ncol=3, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Time since start of the recording (s)")
    fig.suptitle("Sensor signatures of the five recordings (mesures_capteurs.csv)", fontsize=12)
    _save(fig, path)


SHORT_FAMILY = {"logistic_regression": "LogReg", "random_forest": "RandomForest", "hist_gradient_boosting": "HistGB"}


def _short_name(candidate: dict[str, Any]) -> str:
    params = ", ".join(f"{k}={v}" for k, v in candidate["params"].items() if k != "n_estimators")
    return f"{SHORT_FAMILY.get(candidate['family'], candidate['family'])} ({params})"


def plot_model_comparison(candidates: list[dict[str, Any]], selected: str, path: Path) -> None:
    """Per-fold validation scores (dots), their mean (diamond) and the training score (bar)."""
    y = np.arange(len(candidates))
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(candidates) + 1.8))
    for i, cand in enumerate(candidates):
        color = "#1565C0" if cand["name"] == selected else "#78909C"
        folds = cand["val_macro_f1_per_fold"]
        ax.scatter(folds, [i] * len(folds), color=color, alpha=0.45, s=22, zorder=2,
                   label="validation fold" if i == 0 else None)
        ax.scatter([cand["val_macro_f1_mean"]], [i], color=color, marker="D", s=60, zorder=3,
                   label="validation mean" if i == 0 else None)
        ax.scatter([cand["train_macro_f1_mean"]], [i], color="black", marker="|", s=220, zorder=4,
                   label="training score" if i == 0 else None)
        ax.annotate(f"{cand['val_macro_f1_mean']:.4f}", (cand["val_macro_f1_mean"], i), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7, color=color)
    ax.set_yticks(y, [_short_name(c) + ("  ← selected" if c["name"] == selected else "") for c in candidates], fontsize=8)
    lows = [min(c["val_macro_f1_per_fold"]) for c in candidates]
    ax.set_xlim(max(0.0, min(lows) - 0.03), 1.01)
    ax.set_xlabel("Macro-F1 on steady-state rows (fold 1 = first block of each recording: start of overheating)")
    ax.invert_yaxis()
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Model selection - blocked & purged 5-fold time-series cross-validation")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, path)


def plot_prediction_timeline(
    df: pd.DataFrame, predicted: np.ndarray, test_start: dict[str, float], path: Path
) -> None:
    """One strip per recording, coloured by the predicted class (grey = not scored)."""
    cmap = ListedColormap(["#E0E0E0", *[CLASS_COLORS[c] for c in CLASSES]])
    fig, axes = plt.subplots(len(CLASSES), 1, figsize=(11, 5.5))
    t_max = float(df[TIME_COLUMN].max())
    for ax, trial in zip(axes, CLASSES):
        mask = (df[TARGET_COLUMN] == trial).to_numpy()
        times = df.loc[mask, TIME_COLUMN].to_numpy()
        codes = predicted[mask] + 1  # -1 (not scored) -> 0 (grey)
        ax.imshow(codes[None, :], aspect="auto", cmap=cmap, vmin=0, vmax=len(CLASSES), interpolation="nearest",
                  extent=(times[0], times[-1], 0, 1))
        ax.axvline(test_start[trial], color="black", lw=1.2, ls="--")
        ax.set_xlim(0, t_max)
        ax.set_yticks([])
        ax.set_ylabel(trial, rotation=0, ha="right", va="center", fontsize=9)
        if ax is not axes[-1]:
            ax.set_xticklabels([])
    axes[0].set_title("Predicted class along each recording - left of the dashed line: out-of-fold CV; right: final test")
    axes[-1].set_xlabel("Time since start of the recording (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c in CLASSES]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#E0E0E0"))
    fig.legend(handles, [*CLASSES, "purge gap (not scored)"], ncol=6, fontsize=8, loc="lower center",
               bbox_to_anchor=(0.5, -0.04))
    _save(fig, path)


def plot_confusion(matrix: list[list[int]], path: Path, title: str) -> None:
    cm = np.array(matrix)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    _save(fig, path)


def plot_noise_robustness(levels: list[float], curves: dict[str, list[float]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (label, scores), marker in zip(curves.items(), ("o", "s", "^")):
        ax.plot([100 * lv for lv in levels], scores, marker=marker, label=label)
    ax.set_xlabel("Gaussian noise added to every sensor (% of the signal's std)")
    ax.set_ylabel("Accuracy on the final test block")
    ax.set_title("Robustness to sensor noise")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_feature_importance(
    grouped: dict[str, dict[str, float]], single: dict[str, dict[str, float]], path: Path
) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    for ax, data, title in (
        (left, grouped, "Shuffling a whole sensor group"),
        (right, single, "Shuffling one feature (redundant signals compensate)"),
    ):
        items = sorted(data.items(), key=lambda kv: kv[1]["mean"])
        ax.barh([k for k, _ in items], [v["mean"] for _, v in items], xerr=[v["std"] for _, v in items],
                color="#1565C0", alpha=0.85, capsize=2)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlabel("Drop in macro-F1 on the test block")
    fig.suptitle("Permutation importance of the selected model", fontsize=12)
    fig.tight_layout()
    _save(fig, path)
