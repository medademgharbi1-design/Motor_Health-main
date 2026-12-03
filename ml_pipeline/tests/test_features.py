import numpy as np
import pandas as pd
import pytest

from ml_pipeline.config import EXCLUDED_COLUMNS, SENSOR_COLUMNS
from ml_pipeline.data import DataValidationError, load_measurements, validate_measurements
from ml_pipeline.features import FEATURE_COLUMNS, build_features

from .conftest import make_recordings


def test_leaky_and_constant_columns_never_reach_the_model():
    for column in ("temps_s", "counts", "position_deg", "couple_charge_Nm", "tension_V"):
        assert column in EXCLUDED_COLUMNS
        assert column not in FEATURE_COLUMNS
        assert not any(column in feature for feature in FEATURE_COLUMNS)


def test_features_do_not_depend_on_time_or_counters():
    rows = make_recordings(rows_per_class=300).head(50)
    shifted = rows.copy()
    shifted["temps_s"] += 1000.0
    shifted["counts"] += 123456
    shifted["position_deg"] += 9999.0
    pd.testing.assert_frame_equal(build_features(rows), build_features(shifted))


def test_single_reading_is_enough():
    row = make_recordings(rows_per_class=300).iloc[[250]]
    features = build_features(row)
    assert list(features.columns) == FEATURE_COLUMNS
    assert features.shape == (1, len(FEATURE_COLUMNS))
    assert features["phase_regime"].iloc[0] == 1.0
    ax, ay = row["ax_g"].iloc[0], row["ay_g"].iloc[0]
    assert features["vib_horizontal_g"].iloc[0] == pytest.approx(np.hypot(ax, ay))


def test_power_per_rpm_is_finite_at_standstill():
    row = make_recordings(rows_per_class=300).iloc[[0]].copy()
    row["vitesse_encodeur_filtree_RPM"] = 0.0
    assert np.isfinite(build_features(row)["power_per_rpm"]).all()


def test_non_numeric_values_are_rejected():
    row = make_recordings(rows_per_class=300).iloc[[0]].copy()
    row["courant_A"] = "abc"
    with pytest.raises(ValueError):
        build_features(row)


def test_validation_detects_schema_problems(tmp_path):
    df = make_recordings(rows_per_class=300)
    assert validate_measurements(df) == []
    assert validate_measurements(df.drop(columns=["courant_A"]))
    bad = df.copy()
    bad.loc[0, "id_essai"] = "unknown_fault"
    assert any("unknown class" in p for p in validate_measurements(bad))

    path = tmp_path / "broken.csv"
    df.drop(columns=["vibration_rms_g"]).to_csv(path, index=False)
    with pytest.raises(DataValidationError):
        load_measurements(path)


def test_loader_sorts_each_trial_chronologically(tmp_path):
    df = make_recordings(rows_per_class=300).sample(frac=1.0, random_state=1)
    path = tmp_path / "shuffled.csv"
    df.to_csv(path, index=False)
    loaded = load_measurements(path)
    assert list(loaded.columns) == ["id_essai", *SENSOR_COLUMNS]
    for _, group in loaded.groupby("id_essai"):
        assert group["temps_s"].is_monotonic_increasing
