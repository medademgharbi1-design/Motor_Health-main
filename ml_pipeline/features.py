"""Feature engineering shared by training and the API.

Every feature is computed from a *single* sensor reading (row-wise, stateless).
That keeps training and inference identical: the API can score one telemetry
snapshot exactly like the model saw rows during training, and no information
can flow between neighbouring rows of the recording.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PHASE_COLUMN

# Raw sensor columns used by the model (see config.EXCLUDED_COLUMNS for the rest).
RAW_MODEL_INPUTS = [
    "courant_A",
    "puissance_W",
    "vitesse_encodeur_brute_RPM",
    "vitesse_encodeur_filtree_RPM",
    "temperature_mesuree_C",
    "temperature_filtree_C",
    "ax_g",
    "ay_g",
    "az_dynamique_g",
    "vibration_rms_g",
]

# Physically-motivated features derived from one reading.
ENGINEERED_FEATURES = {
    "phase_regime": "1 in steady state (regime), 0 during start-up (demarrage)",
    "vib_horizontal_g": "radial vibration magnitude sqrt(ax^2 + ay^2): ax and ay are in quadrature, "
    "so this is the instantaneous amplitude of the rotating vibration vector",
    "vib_vector_g": "total dynamic vibration magnitude sqrt(ax^2 + ay^2 + az_dyn^2)",
    "power_per_rpm": "electrical power / filtered speed: a load-torque proxy (P = T.w)",
}

FEATURE_COLUMNS = [
    "phase_regime",
    *RAW_MODEL_INPUTS,
    "vib_horizontal_g",
    "vib_vector_g",
    "power_per_rpm",
]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the model matrix (columns = ``FEATURE_COLUMNS``) for raw sensor rows."""
    missing = [c for c in [PHASE_COLUMN, *RAW_MODEL_INPUTS] if c not in frame.columns]
    if missing:
        raise KeyError(f"missing sensor column(s): {', '.join(missing)}")

    raw = frame[RAW_MODEL_INPUTS].apply(pd.to_numeric, errors="coerce").astype(float)
    out = pd.DataFrame(index=frame.index)
    out["phase_regime"] = (frame[PHASE_COLUMN].astype(str).str.strip().str.lower() == "regime").astype(float)
    for column in RAW_MODEL_INPUTS:
        out[column] = raw[column]

    out["vib_horizontal_g"] = np.sqrt(raw["ax_g"] ** 2 + raw["ay_g"] ** 2)
    out["vib_vector_g"] = np.sqrt(raw["ax_g"] ** 2 + raw["ay_g"] ** 2 + raw["az_dynamique_g"] ** 2)
    # Clip the speed at 1 RPM so the ratio stays finite when the shaft is at rest (start-up).
    out["power_per_rpm"] = raw["puissance_W"] / raw["vitesse_encodeur_filtree_RPM"].clip(lower=1.0)

    out = out.replace([np.inf, -np.inf], np.nan)
    if out.isna().any().any():
        bad = out.columns[out.isna().any()].tolist()
        raise ValueError(f"non-numeric or non-finite sensor values in: {', '.join(bad)}")
    return out[FEATURE_COLUMNS]
