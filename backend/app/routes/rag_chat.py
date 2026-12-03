from fastapi import APIRouter

from ..schemas.rag import RagRequest, RagResponse
from ..services.rag_service import RagService

router = APIRouter(prefix="/api", tags=["assistant"])
rag_service = RagService()


@router.post("/rag/query", response_model=RagResponse)
def rag_query(request: RagRequest) -> RagResponse:
    """Maintenance question answered from data/docs (+ Groq LLM when GROQ_API_KEY is set)."""
    return rag_service.query(request)
