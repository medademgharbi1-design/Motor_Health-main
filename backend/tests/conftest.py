import json

import pytest
from fastapi.testclient import TestClient

from ml_pipeline.config import DEMO_SAMPLES_PATH, MODEL_PATH

if not MODEL_PATH.exists():  # pragma: no cover
    pytest.skip("trained model missing: run `python -m ml_pipeline.train` first", allow_module_level=True)


@pytest.fixture(scope="session")
def client():
    from app.main import app

    with TestClient(app) as test_client:  # runs the lifespan (model loading)
        yield test_client


@pytest.fixture(scope="session")
def samples():
    return json.loads(DEMO_SAMPLES_PATH.read_text(encoding="utf-8"))
