"""Model serving: wraps ``ml_pipeline.predict.MotorHealthPredictor`` for the API."""

from __future__ import annotations

import json
import logging
import os
import random
import threading
from pathlib import Path
from typing import Any

import sklearn

from ml_pipeline.config import DEMO_SAMPLES_PATH, MODEL_PATH
from ml_pipeline.predict import MotorHealthPredictor

from ..schemas.prediction import (
    BatchPredictionResponse,
    ModelInfo,
    PredictionResponse,
    SampleReading,
    TelemetryInput,
)

logger = logging.getLogger(__name__)
BACKEND_DIR = Path(__file__).resolve().parents[2]


class ModelUnavailableError(RuntimeError):
    """The trained artifact is missing or cannot be loaded."""


def _resolve(configured: str | None, default: Path) -> Path:
    if not configured:
        return default
    path = Path(configured)
    return path if path.is_absolute() else (BACKEND_DIR / path).resolve()


class MLService:
    def __init__(self, model_path: Path | None = None, samples_path: Path | None = None) -> None:
        self.model_path = model_path or _resolve(os.getenv("MODEL_ARTIFACT_PATH"), MODEL_PATH)
        self.samples_path = samples_path or _resolve(os.getenv("DEMO_SAMPLES_PATH"), DEMO_SAMPLES_PATH)
        self._predictor: MotorHealthPredictor | None = None
        self._samples: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self.load_error: str | None = None

    # ----------------------------------------------------------------- loading
    def load(self) -> bool:
        with self._lock:
            if self._predictor is not None:
                return True
            if not self.model_path.exists():
                self.load_error = (
                    f"Model artifact not found at {self.model_path}. "
                    "Train it from the repository root with: python -m ml_pipeline.train"
                )
                logger.warning(self.load_error)
                return False
            try:
                predictor = MotorHealthPredictor.load(self.model_path)
            except Exception as exc:  # pragma: no cover - corrupted / incompatible artifact
                self.load_error = f"Could not load {self.model_path.name}: {exc}"
                logger.exception(self.load_error)
                return False
            trained_with = predictor.artifact.get("sklearn_version")
            if trained_with and trained_with != sklearn.__version__:
                logger.warning(
                    "Model trained with scikit-learn %s, running %s: retrain if predictions look off.",
                    trained_with,
                    sklearn.__version__,
                )
            self._predictor = predictor
            self.load_error = None
            logger.info("Loaded %s (version %s)", self.model_path.name, predictor.artifact.get("version"))
            return True

    @property
    def ready(self) -> bool:
        return self._predictor is not None

    @property
    def model_version(self) -> str | None:
        return self._predictor.artifact.get("version") if self._predictor else None

    def predictor(self) -> MotorHealthPredictor:
        if self._predictor is None and not self.load():
            raise ModelUnavailableError(self.load_error or "model unavailable")
        assert self._predictor is not None
        return self._predictor

    # ----------------------------------------------------------------- inference
    def predict(self, telemetry: TelemetryInput) -> PredictionResponse:
        result = self.predictor().predict_one(telemetry.model_dump())
        return PredictionResponse(**result)

    def predict_batch(self, readings: list[TelemetryInput]) -> BatchPredictionResponse:
        result = self.predictor().predict_many([r.model_dump() for r in readings])
        return BatchPredictionResponse(**result)

    def info(self) -> ModelInfo:
        return ModelInfo(**self.predictor().info)

    # ----------------------------------------------------------------- held-out samples
    def _load_samples(self) -> dict[str, Any]:
        if self._samples is None:
            if not self.samples_path.exists():
                raise ModelUnavailableError(
                    f"Demo samples not found at {self.samples_path}: run python -m ml_pipeline.train"
                )
            self._samples = json.loads(self.samples_path.read_text(encoding="utf-8"))
        return self._samples

    def typical_samples(self) -> list[SampleReading]:
        return [SampleReading(label=label, reading=s["typical"]) for label, s in self._load_samples().items()]

    def random_sample(self, label: str | None = None) -> SampleReading:
        samples = self._load_samples()
        chosen = label or random.choice(list(samples))
        if chosen not in samples:
            raise KeyError(chosen)
        return SampleReading(label=chosen, reading=random.choice(samples[chosen]["random"]))
