from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_pipeline.config import CLASSES, SAMPLING_PERIOD_S, SENSOR_COLUMNS

# Steady-state signatures loosely inspired by the real recordings.
SIGNATURES = {
    "sain": dict(courant_A=0.046, rpm=126.0, temp=25.0, slope=0.0, vib=0.025),
    "usure_roulements": dict(courant_A=0.086, rpm=120.7, temp=25.1, slope=0.005, vib=0.045),
    "surchauffe": dict(courant_A=0.046, rpm=126.0, temp=25.0, slope=0.08, vib=0.025),
    "desequilibre": dict(courant_A=0.046, rpm=126.0, temp=25.0, slope=0.0, vib=0.105),
    "surcharge": dict(courant_A=0.233, rpm=101.3, temp=25.0, slope=0.03, vib=0.025),
}


def make_recordings(rows_per_class: int = 4000, startup_rows: int = 100, seed: int = 0) -> pd.DataFrame:
    """Small synthetic dataset with the exact schema of mesures_capteurs.csv."""
    rng = np.random.default_rng(seed)
    frames = []
    for trial in CLASSES:
        s = SIGNATURES[trial]
        n = rows_per_class
        t = np.arange(1, n + 1) * SAMPLING_PERIOD_S
        phase = np.where(np.arange(n) < startup_rows, "demarrage", "regime")
        ramp = np.clip(np.arange(n) / startup_rows, 0, 1)
        current = s["courant_A"] + (1 - ramp) * 0.9 + rng.normal(0, 0.002, n)
        rpm = s["rpm"] * ramp + rng.normal(0, 0.2, n)
        temp = s["temp"] + s["slope"] * t + rng.normal(0, 0.05, n)
        omega = 2 * np.pi * 70 * t
        amp = s["vib"] * np.sqrt(2)
        ax, ay = amp * np.cos(omega), amp * np.sin(omega)
        az_dyn = amp * np.cos(omega) * 0.8
        frames.append(
            pd.DataFrame(
                {
                    "id_essai": trial,
                    "temps_s": t,
                    "phase": phase,
                    "couple_charge_Nm": 0.0,
                    "tension_V": 12.0,
                    "courant_A": np.abs(current),
                    "puissance_W": 12.0 * np.abs(current),
                    "vitesse_encodeur_brute_RPM": np.abs(rpm),
                    "vitesse_encodeur_filtree_RPM": rpm,
                    "counts": np.cumsum(np.abs(rpm)).astype(int),
                    "position_deg": np.cumsum(np.abs(rpm)) * 0.1,
                    "temperature_mesuree_C": temp + rng.normal(0, 0.2, n),
                    "temperature_filtree_C": temp,
                    "ax_g": ax,
                    "ay_g": ay,
                    "az_g": 1 + az_dyn,
                    "az_dynamique_g": az_dyn,
                    "vibration_rms_g": np.full(n, s["vib"]) + rng.normal(0, 0.0005, n),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    return df[["id_essai", *SENSOR_COLUMNS]]


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory: pytest.TempPathFactory):
    path = tmp_path_factory.mktemp("data") / "mesures_capteurs.csv"
    make_recordings().to_csv(path, index=False)
    return path
