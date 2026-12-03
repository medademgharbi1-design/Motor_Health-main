"""Central configuration shared by training, evaluation and the FastAPI backend.

The pipeline uses a single data source: ``data/raw/mesures_capteurs.csv``
(the sensor measurements). No simulator ground-truth signal is used.
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "mesures_capteurs.csv"
ARTIFACT_DIR = PACKAGE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "motor_health_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
DEMO_SAMPLES_PATH = ARTIFACT_DIR / "demo_samples.json"
FIGURES_DIR = ARTIFACT_DIR / "figures"

RANDOM_STATE = 42

# --- Dataset schema -----------------------------------------------------------------
TARGET_COLUMN = "id_essai"  # one recording (trial) per motor condition
TIME_COLUMN = "temps_s"
PHASE_COLUMN = "phase"

CLASSES = ["sain", "usure_roulements", "surchauffe", "desequilibre", "surcharge"]
PHASES = ["demarrage", "regime"]
SAMPLING_PERIOD_S = 0.002  # 500 Hz

# Every column of mesures_capteurs.csv except the label, in file order.
SENSOR_COLUMNS = [
    "temps_s",
    "phase",
    "couple_charge_Nm",
    "tension_V",
    "courant_A",
    "puissance_W",
    "vitesse_encodeur_brute_RPM",
    "vitesse_encodeur_filtree_RPM",
    "counts",
    "position_deg",
    "temperature_mesuree_C",
    "temperature_filtree_C",
    "ax_g",
    "ay_g",
    "az_g",
    "az_dynamique_g",
    "vibration_rms_g",
]

# Columns that exist in the file but are deliberately NOT given to the model.
# Using them would let a model recognise *which recording* a row comes from
# instead of *what the sensors say* about the motor, i.e. data leakage.
EXCLUDED_COLUMNS: dict[str, str] = {
    "temps_s": "elapsed time since the start of the recording: it locates the row inside a trial, "
    "it says nothing about the motor condition (leakage)",
    "counts": "cumulative encoder counter: it grows with time, so it encodes the recording length (leakage)",
    "position_deg": "cumulative shaft angle: it grows with time (leakage)",
    "couple_charge_Nm": "constant (0 N.m) in every recording: no information to learn from",
    "tension_V": "constant (12 V) in every recording: no information to learn from",
    "az_g": "redundant: az_g = az_dynamique_g + 1 g",
}

# --- Evaluation protocol ------------------------------------------------------------
TEST_FRACTION = 0.20  # final, untouched, chronologically-last 20 % of every recording
CV_FOLDS = 5  # blocked (contiguous) time-series cross-validation folds
PURGE_SAMPLES = 500  # 1 s gap removed around every evaluation block (filters / RMS have memory)
WINDOW_SAMPLES = 500  # 1 s windows for window-level (soft-vote) evaluation
