import pytest

from ml_pipeline.config import CLASSES


def test_health_reports_the_loaded_model(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


@pytest.mark.parametrize("label", CLASSES)
def test_typical_held_out_reading_is_diagnosed_correctly(client, samples, label):
    response = client.post("/api/predict", json=samples[label]["typical"])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["predicted_class"] == label
    assert set(body["probabilities"]) == set(CLASSES)
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)
    assert body["confidence"] == pytest.approx(max(body["probabilities"].values()))
    if label == "sain":
        assert body["anomalous_features"] == []
    else:
        assert body["anomalous_features"], "a fault should come with flagged inputs"


def test_random_held_out_readings_are_mostly_correct(client, samples):
    hits = total = 0
    for label in CLASSES:
        for reading in samples[label]["random"]:
            hits += client.post("/api/predict", json=reading).json()["predicted_class"] == label
            total += 1
    assert hits / total >= 0.95


def test_ignored_inputs_are_optional_and_do_not_change_the_result(client, samples):
    full = dict(samples["surcharge"]["typical"])
    minimal = {k: v for k, v in full.items() if k not in {"temps_s", "counts", "position_deg", "couple_charge_Nm", "tension_V", "az_g"}}
    a = client.post("/api/predict", json=full).json()
    b = client.post("/api/predict", json={**full, "temps_s": 999.0, "counts": 10, "position_deg": 1.0}).json()
    c = client.post("/api/predict", json=minimal).json()
    assert a["probabilities"] == b["probabilities"] == c["probabilities"]


def test_validation_errors(client, samples):
    reading = dict(samples["sain"]["typical"])
    missing = {k: v for k, v in reading.items() if k != "courant_A"}
    assert client.post("/api/predict", json=missing).status_code == 422
    assert client.post("/api/predict", json={**reading, "unknown_sensor": 1}).status_code == 422
    assert client.post("/api/predict", json={**reading, "courant_A": -1}).status_code == 422
    assert client.post("/api/predict", json={**reading, "phase": "idle"}).status_code == 422
    assert client.post("/api/predict", json={**reading, "counts": 12.5}).status_code == 422


def test_warnings_for_start_up_extrapolation_and_constant_inputs(client, samples):
    reading = dict(samples["sain"]["typical"])
    body = client.post("/api/predict", json={**reading, "phase": "demarrage"}).json()
    assert any("Start-up" in w for w in body["warnings"])

    body = client.post("/api/predict", json={**reading, "temperature_filtree_C": 90.0, "temperature_mesuree_C": 90.0}).json()
    assert any("temperature_filtree_C" in w and "extrapolation" in w for w in body["warnings"])
    assert "temperature_filtree_C" in body["anomalous_features"]

    body = client.post("/api/predict", json={**reading, "tension_V": 24.0}).json()
    assert any("tension_V" in w for w in body["warnings"])

    body = client.post("/api/predict", json=reading).json()
    assert body["warnings"] == []


def test_batch_prediction_soft_vote(client, samples):
    readings = samples["desequilibre"]["random"]
    response = client.post("/api/predict/batch", json={"readings": readings})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["n_readings"] == len(readings)
    assert body["predicted_class"] == "desequilibre"
    assert len(body["row_predictions"]) == len(readings)
    assert sum(body["class_shares"].values()) == pytest.approx(1.0)
    assert client.post("/api/predict/batch", json={"readings": []}).status_code == 422


def test_model_card(client):
    body = client.get("/api/model").json()
    assert body["classes"] == CLASSES
    for leaky in ("temps_s", "counts", "position_deg"):
        assert leaky in body["ignored_inputs"]
        assert leaky not in body["features"]
    assert 0 < body["metrics"]["cv_macro_f1_mean"] <= 1
    assert body["metrics"]["test_accuracy"] > 0.95


def test_held_out_samples(client):
    typical = client.get("/api/samples").json()
    assert sorted(s["label"] for s in typical) == sorted(CLASSES)
    one = client.get("/api/samples/random", params={"label": "surchauffe"}).json()
    assert one["label"] == "surchauffe"
    assert one["reading"]["phase"] == "regime"
    assert client.get("/api/samples/random", params={"label": "nope"}).status_code == 422


def test_cors_allows_the_local_frontend(client):
    response = client.options(
        "/api/predict",
        headers={"Origin": "http://localhost:8080", "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:8080"
