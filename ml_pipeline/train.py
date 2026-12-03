"""Train, validate and export the motor-health classifier.

Run from the repository root::

    python -m ml_pipeline.train            # full run (~10 min on a laptop)
    python -m ml_pipeline.train --quick    # smoke run: 2 candidates, 3 folds, no audit

Protocol (all splits are contiguous time blocks inside each recording):

1. The chronologically last 20 % of every recording is locked away as the final test set
   (a 1 s purge gap separates it from the development data).
2. Model selection on the development data with blocked, purged 5-fold time-series CV,
   scored with macro-F1 on steady-state rows. Training folds are augmented with a noisy
   copy of every row (sensor-noise regularisation).
3. The selected configuration is refitted on all development data and evaluated once on
   the test block: row level, 1 s window level (soft vote), under added sensor noise,
   plus permutation importance and a leakage audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

from . import __version__
from .config import (
    ARTIFACT_DIR,
    CLASSES,
    CV_FOLDS,
    DATA_PATH,
    EXCLUDED_COLUMNS,
    PHASE_COLUMN,
    PROJECT_ROOT,
    PURGE_SAMPLES,
    RANDOM_STATE,
    SENSOR_COLUMNS,
    TARGET_COLUMN,
    TEST_FRACTION,
    TIME_COLUMN,
    WINDOW_SAMPLES,
)
from .data import load_measurements, physical_warnings
from .evaluation import (
    classification_metrics,
    grouped_permutation_importance,
    leakage_audit,
    noise_robustness,
    plot_confusion,
    plot_feature_importance,
    plot_model_comparison,
    plot_noise_robustness,
    plot_prediction_timeline,
    plot_sensor_signatures,
    window_vote_accuracy,
)
from .features import ENGINEERED_FEATURES, FEATURE_COLUMNS, RAW_MODEL_INPUTS, build_features
from .modeling import (
    NOISE_AUGMENTATION_COPIES,
    NOISE_AUGMENTATION_LEVEL,
    Candidate,
    augmented_training_set,
    constant_inputs,
    healthy_baseline,
    make_candidates,
    noise_scale,
    training_ranges,
)
from .splits import blocked_purged_kfold, chronological_holdout

NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]


def _log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=list(range(len(CLASSES))), zero_division=0))


def cross_validate(
    candidates: list[Candidate],
    dev: pd.DataFrame,
    y_dev: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Blocked CV for every candidate. Returns summaries and out-of-fold probabilities."""
    X_clean = build_features(dev)
    steady = (dev[PHASE_COLUMN] == "regime").to_numpy()
    summaries: list[dict[str, Any]] = []
    oof: dict[str, np.ndarray] = {}
    for cand in candidates:
        start = time.perf_counter()
        proba_oof = np.zeros((len(dev), len(CLASSES)))
        val_f1, val_acc, train_f1 = [], [], []
        for train_idx, val_idx in folds:
            X_train, y_train = augmented_training_set(dev.iloc[train_idx], y_dev[train_idx])
            model = cand.build()
            model.fit(X_train, y_train)
            proba_oof[val_idx] = model.predict_proba(X_clean.iloc[val_idx])
            v = val_idx[steady[val_idx]]
            t = train_idx[steady[train_idx]]
            pred_v = proba_oof[v].argmax(axis=1)
            val_f1.append(_macro_f1(y_dev[v], pred_v))
            val_acc.append(float((pred_v == y_dev[v]).mean()))
            train_f1.append(_macro_f1(y_dev[t], model.predict(X_clean.iloc[t])))
        summaries.append(
            {
                "name": cand.name,
                "family": cand.family,
                "params": cand.params,
                "complexity": cand.complexity,
                "val_macro_f1_mean": float(np.mean(val_f1)),
                "val_macro_f1_std": float(np.std(val_f1)),
                "val_macro_f1_per_fold": [round(s, 5) for s in val_f1],
                "val_accuracy_mean": float(np.mean(val_acc)),
                "train_macro_f1_mean": float(np.mean(train_f1)),
                "generalization_gap": float(np.mean(train_f1) - np.mean(val_f1)),
                "fit_seconds": round(time.perf_counter() - start, 1),
            }
        )
        oof[cand.name] = proba_oof
        _log(
            f"  {cand.name:<70s} CV macro-F1 {np.mean(val_f1):.4f} +/- {np.std(val_f1):.4f} "
            f"(train {np.mean(train_f1):.4f}) folds={np.round(val_f1, 4).tolist()}"
        )
    return summaries, oof


def select_candidate(summaries: list[dict[str, Any]], tolerance: float = 1e-3) -> dict[str, Any]:
    """Best mean CV macro-F1; within ``tolerance`` prefer the simpler, then the more stable model."""
    best = max(s["val_macro_f1_mean"] for s in summaries)
    shortlist = [s for s in summaries if s["val_macro_f1_mean"] >= best - tolerance]
    return min(shortlist, key=lambda s: (s["complexity"], s["val_macro_f1_std"], -s["val_macro_f1_mean"]))


def _demo_samples(test: pd.DataFrame, n_random: int = 25) -> dict[str, Any]:
    """Real, held-out steady-state readings per class (used by the UI presets and the API)."""
    samples: dict[str, Any] = {}
    key = ["courant_A", "vitesse_encodeur_filtree_RPM", "temperature_filtree_C", "vibration_rms_g"]
    for trial in CLASSES:
        rows = test[(test[TARGET_COLUMN] == trial) & (test[PHASE_COLUMN] == "regime")]
        z = ((rows[key] - rows[key].median()) / rows[key].std(ddof=0).replace(0, 1)).abs().sum(axis=1)
        typical = rows.loc[z.idxmin(), SENSOR_COLUMNS]
        rand = rows.sample(n=min(n_random, len(rows)), random_state=RANDOM_STATE)[SENSOR_COLUMNS]

        def clean(record: dict[str, Any]) -> dict[str, Any]:
            return {
                k: (v if isinstance(v, str) else int(v) if k == "counts" else float(f"{float(v):.6g}"))
                for k, v in record.items()
            }

        samples[trial] = {
            "typical": clean(typical.to_dict()),
            "random": [clean(r) for r in rand.to_dict(orient="records")],
        }
    return samples


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="path to mesures_capteurs.csv")
    parser.add_argument("--out", type=Path, default=ARTIFACT_DIR, help="artifact directory")
    parser.add_argument("--quick", action="store_true", help="fast smoke run (tests / CI)")
    args = parser.parse_args(argv)

    out_dir: Path = args.out.resolve()
    figures = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    # ------------------------------------------------------------------ data
    _log(f"Loading {args.data}")
    df = load_measurements(args.data)
    for warning in physical_warnings(df):
        _log(f"  data warning: {warning}")
    class_index = {c: i for i, c in enumerate(CLASSES)}
    y_all = df[TARGET_COLUMN].map(class_index).to_numpy()

    dev_idx, test_idx = chronological_holdout(df, TEST_FRACTION, PURGE_SAMPLES)
    dev = df.iloc[dev_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    y_dev, y_test = y_all[dev_idx], y_all[test_idx]
    n_folds = 3 if args.quick else CV_FOLDS
    folds = blocked_purged_kfold(dev, n_folds, PURGE_SAMPLES)
    _log(f"Rows: total={len(df)} development={len(dev)} test={len(test)} | CV folds={n_folds}, purge={PURGE_SAMPLES}")

    # ------------------------------------------------------------- selection
    candidates = make_candidates(quick=args.quick)
    _log(f"Cross-validating {len(candidates)} candidate configurations")
    summaries, oof = cross_validate(candidates, dev, y_dev, folds)
    selected = select_candidate(summaries)
    chosen = next(c for c in candidates if c.name == selected["name"])
    _log(f"Selected: {chosen.name}")

    # ------------------------------------------------------------ final model
    X_train, y_train = augmented_training_set(dev, y_dev)
    model = chosen.build()
    model.fit(X_train, y_train)

    X_test = build_features(test)
    proba_test = model.predict_proba(X_test)
    pred_test = proba_test.argmax(axis=1)
    test_metrics = classification_metrics(y_test, pred_test, proba_test)
    test_metrics["window_vote"] = window_vote_accuracy(proba_test, test, y_test, WINDOW_SAMPLES)
    _log(
        f"Test: accuracy={test_metrics['accuracy']:.4f} macro-F1={test_metrics['macro_f1']:.4f} "
        f"1s-window accuracy={test_metrics['window_vote']['accuracy']:.4f}"
    )

    # Out-of-fold view of the selected configuration (where does it fail?).
    pred_oof = oof[chosen.name].argmax(axis=1)
    steady_dev = (dev[PHASE_COLUMN] == "regime").to_numpy()
    oof_metrics = {
        "steady_state": classification_metrics(y_dev[steady_dev], pred_oof[steady_dev], oof[chosen.name][steady_dev]),
        "start_up": classification_metrics(y_dev[~steady_dev], pred_oof[~steady_dev]),
    }

    # --------------------------------------------------------- robustness
    scale = noise_scale(dev)
    _log("Noise robustness")
    with_aug = noise_robustness(model, test, y_test, NOISE_LEVELS, scale)
    plain = chosen.build()
    plain.fit(build_features(dev), y_dev)
    without_aug = noise_robustness(plain, test, y_test, NOISE_LEVELS, scale)
    robustness = {
        "levels_fraction_of_std": NOISE_LEVELS,
        "with_noise_augmentation": with_aug,
        "without_noise_augmentation": without_aug,
    }
    _log(f"  accuracy with augmentation    {np.round(with_aug, 4).tolist()}")
    _log(f"  accuracy without augmentation {np.round(without_aug, 4).tolist()}")

    importance: dict[str, Any] = {}
    audit: dict[str, Any] = {}
    if not args.quick:
        _log("Permutation importance (test block)")
        perm = permutation_importance(
            model, X_test, y_test, scoring="f1_macro", n_repeats=5, random_state=RANDOM_STATE, n_jobs=1
        )
        importance = {
            "by_sensor_group": grouped_permutation_importance(model, X_test, y_test),
            "by_feature": {
                f: {"mean": float(m), "std": float(s)}
                for f, m, s in zip(FEATURE_COLUMNS, perm.importances_mean, perm.importances_std)
            },
        }
        for group, value in importance["by_sensor_group"].items():
            _log(f"  {group:<45s} macro-F1 drop {value['mean']:.4f}")
        _log("Leakage audit")
        audit = leakage_audit(df, y_all, model, SENSOR_COLUMNS)
        _log(
            f"  clock & counters only (random split): {audit['clock_and_counters_only_random_split_accuracy']:.4f} "
            f"vs majority baseline {audit['majority_class_baseline']:.4f}"
        )
        for row in audit["counter_reset_test"]:
            _log(
                f"  {row['model']:<62s} as recorded={row['accuracy_as_recorded']:.4f} "
                f"counters reset={row['accuracy_counters_reset']:.4f}"
            )

    # ------------------------------------------------------------- figures
    _log("Writing figures")
    plot_sensor_signatures(df, figures / "sensor_signatures.png")
    plot_model_comparison(summaries, chosen.name, figures / "model_comparison.png")
    timeline = np.full(len(df), -1)
    timeline[dev_idx] = pred_oof
    timeline[test_idx] = pred_test
    test_start = {
        trial: float(test.loc[test[TARGET_COLUMN] == trial, TIME_COLUMN].min()) for trial in CLASSES
    }
    plot_prediction_timeline(df, timeline, test_start, figures / "prediction_timeline.png")
    plot_confusion(test_metrics["confusion_matrix"], figures / "confusion_matrix_test.png",
                   "Final test block (last 20 % of every recording)")
    plot_noise_robustness(
        NOISE_LEVELS,
        {"with noise augmentation (selected)": with_aug, "same model, no augmentation": without_aug},
        figures / "noise_robustness.png",
    )
    if importance:
        plot_feature_importance(
            importance["by_sensor_group"], importance["by_feature"], figures / "feature_importance.png"
        )

    # ------------------------------------------------------------- artifacts
    try:
        data_file = str(Path(args.data).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        data_file = Path(args.data).name
    summary = {
        "selected_model": chosen.name,
        "cv_macro_f1_mean": selected["val_macro_f1_mean"],
        "cv_macro_f1_std": selected["val_macro_f1_std"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_window_1s_accuracy": test_metrics["window_vote"]["accuracy"],
        "test_accuracy_with_10pct_noise": with_aug[NOISE_LEVELS.index(0.10)],
    }
    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": __version__,
        "quick_run": bool(args.quick),
        "data": {
            "file": data_file,
            "sha256": _sha256(Path(args.data)),
            "rows": int(len(df)),
            "rows_per_class": df[TARGET_COLUMN].value_counts().reindex(CLASSES).astype(int).to_dict(),
            "rows_per_phase": df[PHASE_COLUMN].value_counts().astype(int).to_dict(),
            "duration_s_per_class": df.groupby(TARGET_COLUMN)[TIME_COLUMN].max().reindex(CLASSES).round(2).to_dict(),
        },
        "protocol": {
            "test_fraction": TEST_FRACTION,
            "cv_folds": n_folds,
            "purge_samples": PURGE_SAMPLES,
            "cv_scoring": "macro-F1 on steady-state (regime) rows of each validation block",
            "noise_augmentation": {
                "level_fraction_of_std": NOISE_AUGMENTATION_LEVEL,
                "noisy_copies": NOISE_AUGMENTATION_COPIES,
            },
            "features": FEATURE_COLUMNS,
            "engineered_features": ENGINEERED_FEATURES,
            "excluded_columns": EXCLUDED_COLUMNS,
        },
        "cross_validation": {"candidates": summaries, "selected": selected},
        "out_of_fold_selected": oof_metrics,
        "test": test_metrics,
        "noise_robustness": robustness,
        "permutation_importance": importance,
        "leakage_audit": audit,
        "summary": summary,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "demo_samples.json").write_text(json.dumps(_demo_samples(test), indent=2), encoding="utf-8")

    artifact = {
        "estimator": model,
        "model_name": chosen.family,
        "model_params": chosen.params,
        "label_encoding": "integer code = index in `classes`",
        "classes": CLASSES,
        "feature_columns": FEATURE_COLUMNS,
        "raw_inputs": RAW_MODEL_INPUTS,
        "excluded_columns": EXCLUDED_COLUMNS,
        "healthy_baseline": healthy_baseline(dev, dev[TARGET_COLUMN]),
        "training_ranges": training_ranges(dev),
        "constant_inputs": constant_inputs(dev, ["couple_charge_Nm", "tension_V"]),
        "noise_scale": scale.to_dict(),
        "metrics_summary": summary,
        "version": __version__,
        "trained_at": metrics["generated_at"],
        "sklearn_version": sklearn.__version__,
        "data_sha256": metrics["data"]["sha256"],
    }
    joblib.dump(artifact, out_dir / "motor_health_model.joblib", compress=3)
    size_mb = (out_dir / "motor_health_model.joblib").stat().st_size / 1e6
    _log(f"Saved model ({size_mb:.1f} MB), metrics and figures to {out_dir} in {time.perf_counter() - started:.0f}s")
    return metrics


if __name__ == "__main__":
    main()
