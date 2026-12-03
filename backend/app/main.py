import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

backend_dir = Path(__file__).resolve().parents[1]
load_dotenv(backend_dir.parent / ".env")
load_dotenv(backend_dir / ".env")

from .routes.predict import ml_service  # noqa: E402
from .routes.predict import router as predict_router  # noqa: E402
from .routes.rag_chat import router as rag_router  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000,http://localhost:8080").split(",")
    if origin.strip()
]


@asynccontextmanager
async def lifespan(_: FastAPI):
    ml_service.load()  # fail soft: endpoints answer 503 with a clear message if missing
    yield


app = FastAPI(
    title="Motor Health API",
    version="2.0.0",
    description="Motor fault diagnosis from sensor measurements + maintenance assistant (RAG).",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(predict_router)
app.include_router(rag_router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/api/health", tags=["health"])
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model_loaded": ml_service.ready,
        "model_version": ml_service.model_version,
        "model_error": ml_service.load_error,
    }
