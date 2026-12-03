import pytest

from app.routes.rag_chat import rag_service
from app.schemas.prediction import PredictionResponse
from app.schemas.rag import RagRequest
from app.services.rag_service import RagService


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(rag_service, "api_key", None)


def test_offline_answer_uses_the_fault_guide(client):
    body = client.post(
        "/api/rag/query",
        json={"question": "What are the early signs of bearing wear?", "language": "en", "history": [], "active_prediction": None},
    ).json()
    assert "Offline mode" in body["answer"]
    assert body["sources"], "the default guide should match this question"
    assert body["sources"][0]["document"] == "motor_fault_guide.md"
    assert "Bearing" in body["sources"][0]["section"]
    assert all(s["document"] != "README.txt" for s in body["sources"])


def test_french_question_retrieves_french_sections(client):
    body = client.post(
        "/api/rag/query",
        json={"question": "Comment analyser une température moteur élevée ?", "language": "fr", "history": [], "active_prediction": None},
    ).json()
    assert "Mode hors ligne" in body["answer"]
    assert body["sources"][0]["section"] == "Surchauffe"


def test_nested_documentation_is_indexed_once(tmp_path):
    content = "# Bearing lubrication\n\nInspect the grease condition and bearing temperature."
    (tmp_path / "manual.md").write_text(content, encoding="utf-8")
    nested = tmp_path / "duplicate"
    nested.mkdir()
    (nested / "manual-copy.md").write_text(content, encoding="utf-8")

    service = RagService(docs_dir=tmp_path)
    chunks = service.chunks()

    assert len(chunks) == 1
    assert chunks[0].section == "Bearing lubrication"
    assert chunks[0].document == "manual.md"


def test_documentation_pdfs_are_indexed_with_page_numbers():
    chunks = rag_service.chunks()

    assert any(
        chunk.document == "Bearing_installation_and_maintennace_guide_pdf_preview_medium.pdf"
        and chunk.section.startswith("Page ")
        for chunk in chunks
    )
    assert RagService().chunks() == chunks


def test_prediction_context_steers_retrieval(tmp_path):
    (tmp_path / "general.md").write_text(
        "# General maintenance\n\nCheck fasteners first before inspecting the motor.",
        encoding="utf-8",
    )
    (tmp_path / "overload.md").write_text(
        "# Overload\n\nFor high current caused by overload, inspect the mechanical load and current draw. "
        "Check the load first.",
        encoding="utf-8",
    )
    service = RagService(docs_dir=tmp_path)
    prediction = PredictionResponse(
        predicted_class="surcharge",
        confidence=1.0,
        probabilities={},
        anomalous_features=[],
    )

    sources = service.retrieve(
        RagRequest(question="What should I check first?", language="en", active_prediction=prediction)
    )

    assert sources[0].section == "Overload"


def test_explicit_question_topic_beats_the_attached_prediction(client, samples):
    prediction = client.post("/api/predict", json=samples["sain"]["typical"]).json()
    assert prediction["predicted_class"] == "sain"
    body = client.post(
        "/api/rag/query",
        json={"question": "What are the early signs of bearing wear?", "language": "en", "history": [], "active_prediction": prediction},
    ).json()
    assert "Bearing" in body["sources"][0]["section"]


def test_llm_failure_falls_back_to_offline(client, monkeypatch):
    monkeypatch.setattr(rag_service, "api_key", "invalid-key-for-test")

    class Boom:
        def __init__(self, *args, **kwargs):
            raise ConnectionError("network down")

    import groq

    monkeypatch.setattr(groq, "Groq", Boom)
    response = client.post(
        "/api/rag/query",
        json={"question": "Recommend a preventive maintenance checklist.", "language": "en", "history": [], "active_prediction": None},
    )
    assert response.status_code == 200
    assert "ConnectionError" in response.json()["answer"]
