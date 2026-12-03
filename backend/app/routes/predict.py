from fastapi import APIRouter, HTTPException, Query

from ..schemas.prediction import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    FaultClass,
    ModelInfo,
    PredictionResponse,
    SampleReading,
    TelemetryInput,
)
from ..services.ml_service import MLService, ModelUnavailableError

router = APIRouter(prefix="/api", tags=["prediction"])
ml_service = MLService()


def _unavailable(exc: ModelUnavailableError) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc))


@router.post("/predict", response_model=PredictionResponse)
def predict(telemetry: TelemetryInput) -> PredictionResponse:
    """Diagnose the motor from one sensor reading."""
    try:
        return ml_service.predict(telemetry)
    except ModelUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Diagnose a sequence of readings (e.g. a CSV extract): per-row labels + soft-vote verdict."""
    try:
        return ml_service.predict_batch(request.readings)
    except ModelUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.get("/model", response_model=ModelInfo)
def model_info() -> ModelInfo:
    """Model card: algorithm, inputs used / ignored and validation metrics."""
    try:
        return ml_service.info()
    except ModelUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.get("/samples", response_model=list[SampleReading])
def typical_samples() -> list[SampleReading]:
    """One typical held-out (test-block) reading per class."""
    try:
        return ml_service.typical_samples()
    except ModelUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.get("/samples/random", response_model=SampleReading)
def random_sample(label: FaultClass | None = Query(default=None)) -> SampleReading:
    """A random held-out reading (never seen in training), optionally of a given class."""
    try:
        return ml_service.random_sample(label)
    except ModelUnavailableError as exc:
        raise _unavailable(exc) from exc
