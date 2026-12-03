from typing import Literal

from pydantic import BaseModel, Field

from .prediction import PredictionResponse


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class RagSource(BaseModel):
    document: str
    section: str
    excerpt: str
    score: float | None = None


class RagRequest(BaseModel):
    question: str = Field(min_length=1)
    language: Literal["en", "fr"] = "en"
    history: list[ChatMessage] = Field(default_factory=list)
    active_prediction: PredictionResponse | None = None


class RagResponse(BaseModel):
    answer: str
    sources: list[RagSource]

