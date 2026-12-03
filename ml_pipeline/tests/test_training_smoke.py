"""End-to-end smoke test of ``python -m ml_pipeline.train --quick`` on synthetic data."""

import json

import pytest

from ml_pipeline.config import CLASSES
from ml_pipeline.predict import MotorHealthPredictor
from ml_pipeline.train import main as train_main


@pytest.fixture(scope="module")
def trained(synthetic_csv, tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    metrics = train_main(["--quick", "--data", str(synthetic_csv), "--out", str(out)])
    return out, metrics


def test_artifacts_are_written(trained):
    out, metrics = trained
    for name in ("motor_health_model.joblib", "metrics.json", "demo_samples.json"):
        assert (out / name).exists(), name
    for figure in ("sensor_signatures", "model_comparison", "prediction_timeline", "confusion_matrix_test", "noise_robustness"):
        assert (out / "figures" / f"{figure}.png").exists(), figure
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert saved["summary"] == json.loads(json.dumps(metrics["summary"]))
    assert "temps_s" in saved["protocol"]["excluded_columns"]


def test_model_learns_the_synthetic_signatures(trained):
    _, metrics = trained
    assert metrics["test"]["accuracy"] > 0.95
    assert metrics["cross_validation"]["selected"]["val_macro_f1_mean"] > 0.8


def test_predictor_round_trip(trained):
    out, _ = trained
    predictor = MotorHealthPredictor.load(out / "motor_health_model.joblib")
    samples = json.loads((out / "demo_samples.json").read_text(encoding="utf-8"))
    for label in CLASSES:
        result = predictor.predict_one(samples[label]["typical"])
        assert set(result["probabilities"]) == set(CLASSES)
        assert abs(sum(result["probabilities"].values()) - 1) < 1e-6
        assert result["predicted_class"] == label
    batch = predictor.predict_many(samples["surcharge"]["random"])
    assert batch["predicted_class"] == "surcharge"
    assert batch["n_readings"] == len(samples["surcharge"]["random"])
