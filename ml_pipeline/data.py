"""Loading and validation of the sensor measurements (``mesures_capteurs.csv``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CLASSES,
    DATA_PATH,
    PHASE_COLUMN,
    PHASES,
    SAMPLING_PERIOD_S,
    SENSOR_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
)


class DataValidationError(ValueError):
    """Raised when the measurement file does not match the expected schema."""


def validate_measurements(df: pd.DataFrame) -> list[str]:
    """Return a list of blocking problems (empty list = file is usable)."""
    problems: list[str] = []
    missing = [c for c in [TARGET_COLUMN, *SENSOR_COLUMNS] if c not in df.columns]
    if missing:
        return [f"missing column(s): {', '.join(missing)}"]

    if df[SENSOR_COLUMNS + [TARGET_COLUMN]].isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        problems.append(f"missing values in: {', '.join(bad)}")

    unknown_classes = sorted(set(df[TARGET_COLUMN].astype(str)) - set(CLASSES))
    if unknown_classes:
        problems.append(f"unknown class label(s): {unknown_classes}")

    unknown_phases = sorted(set(df[PHASE_COLUMN].astype(str)) - set(PHASES))
    if unknown_phases:
        problems.append(f"unknown phase value(s): {unknown_phases}")

    numeric = [c for c in SENSOR_COLUMNS if c != PHASE_COLUMN]
    non_numeric = [c for c in numeric if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        problems.append(f"non-numeric sensor column(s): {non_numeric}")
    elif not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
        problems.append("infinite values in sensor columns")

    return problems


def physical_warnings(df: pd.DataFrame) -> list[str]:
    """Non-blocking sanity checks on physical plausibility and sampling regularity."""
    warnings: list[str] = []
    non_negative = ["courant_A", "puissance_W", "vitesse_encodeur_brute_RPM", "vibration_rms_g", "counts"]
    for column in non_negative:
        if (df[column] < 0).any():
            warnings.append(f"{column} has negative values")

    for trial, group in df.groupby(TARGET_COLUMN, sort=False):
        times = group[TIME_COLUMN].to_numpy()
        if not np.all(np.diff(times) > 0):
            warnings.append(f"{trial}: timestamps are not strictly increasing")
            continue
        dt = np.diff(times)
        if dt.size and not np.allclose(dt, SAMPLING_PERIOD_S, atol=1e-6):
            warnings.append(f"{trial}: irregular sampling (dt in [{dt.min():.6f}, {dt.max():.6f}] s)")
    return warnings


def load_measurements(path: str | Path | None = None) -> pd.DataFrame:
    """Load, validate and sort the sensor measurements (by trial, then time)."""
    csv_path = Path(path) if path is not None else DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Sensor measurements not found: {csv_path}")

    df = pd.read_csv(csv_path)
    problems = validate_measurements(df)
    if problems:
        raise DataValidationError(f"{csv_path.name}: " + "; ".join(problems))

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str)
    df[PHASE_COLUMN] = df[PHASE_COLUMN].astype(str).str.strip().str.lower()
    # Keep each trial contiguous and chronological; the splitters rely on it.
    df = df.sort_values([TARGET_COLUMN, TIME_COLUMN], kind="stable").reset_index(drop=True)
    return df
