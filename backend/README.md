# Motor Health — backend (FastAPI)

REST API serving the motor-fault model trained by `ml_pipeline` and the maintenance assistant.
See the [main README](../README.md) for the full documentation.

## Run

From the repository root, with the virtual environment activated (`pip install -r requirements-dev.txt`):

```powershell
cd backend
Copy-Item .env.example .env      # optional: GROQ_API_KEY for LLM answers
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive docs: <http://127.0.0.1:8000/docs>

## Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | status + model loaded |
| `POST` | `/api/predict` | diagnose one sensor reading |
| `POST` | `/api/predict/batch` | diagnose many readings (soft vote) |
| `GET` | `/api/model` | model card and validation metrics |
| `GET` | `/api/samples`, `/api/samples/random` | real held-out readings |
| `POST` | `/api/rag/query` | maintenance assistant |

## Layout

```
app/
├── main.py              # app, CORS, lifespan (model loading), /api/health
├── routes/              # predict.py, rag_chat.py
├── schemas/             # pydantic request / response models
└── services/
    ├── ml_service.py    # loads ml_pipeline/artifacts/motor_health_model.joblib
    └── rag_service.py   # retrieval over documentation/ and data/docs + optional Groq LLM
```

The backend imports `ml_pipeline` (repository root) so features are computed by exactly the same
code as during training. Deploy the `backend/`, `ml_pipeline/`, `data/docs/` and `documentation/`
folders together.

The maintenance assistant recursively indexes Markdown, text and PDF documents from both
`documentation/` and `data/docs/`, including encrypted PDFs that do not require a password.
PDF citations include page numbers. Indexing happens locally on the first query and refreshes
when the files change; the extracted index is cached in the ignored `.rag-index.json` file.
No model training step is required.

## Configuration (`backend/.env`)

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | empty | enables LLM answers (offline mode otherwise) |
| `MODEL_NAME` | `openai/gpt-oss-20b` | Groq model |
| `CORS_ORIGINS` | localhost ports | extra allowed browser origins (localhost is always allowed) |
| `MODEL_ARTIFACT_PATH` | `../ml_pipeline/artifacts/motor_health_model.joblib` | trained model |

## Tests

```powershell
python -m pytest backend/tests     # from the repository root
```
