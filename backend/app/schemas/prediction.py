from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Phase = Literal["demarrage", "regime"]
FaultClass = Literal["sain", "usure_roulements", "surchauffe", "desequilibre", "surcharge"]


class TelemetryInput(BaseModel):
    """One sensor reading, with the column names of ``mesures_capteurs.csv``.

    Inputs marked *ignored* are accepted so a raw CSV row can be posted as-is, but the
    model does not use them (time / cumulative counters = leakage, constants, redundant).
    """

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "phase": "regime",
                "temps_s": 20.5,
                "couple_charge_Nm": 0.0,
                "tension_V": 12.0,
                "courant_A": 0.2329,
                "puissance_W": 2.7952,
                "vitesse_encodeur_brute_RPM": 101.47,
                "vitesse_encodeur_filtree_RPM": 101.38,
                "counts": 20123,
                "position_deg": 17755.6,
                "temperature_mesuree_C": 25.8125,
                "temperature_filtree_C": 25.86,
                "ax_g": 0.0143,
                "ay_g": -0.0121,
                "az_g": 1.0118,
                "az_dynamique_g": 0.0118,
                "vibration_rms_g": 0.0251,
            }
        },
    )

    phase: Phase = Field(description="Operating phase: demarrage (start-up) or regime (steady state)")
    courant_A: float = Field(ge=0, description="Motor current (A)")
    puissance_W: float = Field(ge=0, description="Electrical power (W)")
    vitesse_encodeur_brute_RPM: float = Field(ge=0, description="Raw encoder speed (RPM)")
    vitesse_encodeur_filtree_RPM: float = Field(description="Filtered encoder speed (RPM)")
    temperature_mesuree_C: float = Field(description="Measured temperature (deg C)")
    temperature_filtree_C: float = Field(description="Filtered temperature (deg C)")
    ax_g: float = Field(description="X-axis acceleration (g)")
    ay_g: float = Field(description="Y-axis acceleration (g)")
    az_dynamique_g: float = Field(description="Dynamic Z-axis acceleration, gravity removed (g)")
    vibration_rms_g: float = Field(ge=0, description="RMS vibration (g)")

    # Accepted but ignored by the model (see GET /api/model -> ignored_inputs).
    temps_s: float | None = Field(default=None, description="ignored: elapsed time (leakage)")
    counts: int | None = Field(default=None, ge=0, description="ignored: cumulative encoder counter (leakage)")
    position_deg: float | None = Field(default=None, description="ignored: cumulative shaft angle (leakage)")
    couple_charge_Nm: float | None = Field(default=None, ge=0, description="ignored: constant in training data")
    tension_V: float | None = Field(default=None, gt=0, description="ignored: constant in training data")
    az_g: float | None = Field(default=None, description="ignored: redundant with az_dynamique_g")


class PredictionResponse(BaseModel):
    predicted_class: FaultClass
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    anomalous_features: list[str] = Field(
        description="Inputs far from the healthy reference (robust z-score >= 4), most deviant first"
    )
    feature_deviations: dict[str, float] = Field(
        default_factory=dict, description="Robust z-score of every model input vs. the healthy motor"
    )
    warnings: list[str] = Field(default_factory=list)
    model_version: str | None = None


class BatchPredictionRequest(BaseModel):
    readings: list[TelemetryInput] = Field(min_length=1, max_length=20_000)


class BatchPredictionResponse(BaseModel):
    n_readings: int
    predicted_class: FaultClass
    confidence: float = Field(ge=0, le=1, description="Mean probability of the predicted class")
    probabilities: dict[str, float] = Field(description="Mean class probabilities (soft vote)")
    class_shares: dict[str, float] = Field(description="Share of readings predicted as each class")
    row_predictions: list[FaultClass]
    model_version: str


class ModelInfo(BaseModel):
    model_name: str
    model_params: dict[str, Any]
    version: str
    trained_at: str
    classes: list[str]
    features: list[str]
    raw_inputs: list[str]
    ignored_inputs: dict[str, str]
    metrics: dict[str, Any]


class SampleReading(BaseModel):
    label: FaultClass
    reading: dict[str, Any]
