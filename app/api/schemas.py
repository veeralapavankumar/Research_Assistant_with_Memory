"""Shared Pydantic schemas for API request/response payloads."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response of ``GET /health``."""

    status: str
    app_name: str
    version: str
    dependencies: dict[str, Any]
    config: dict[str, Any]


class ErrorDetail(BaseModel):
    """Machine-readable error body."""

    code: str
    message: str
    details: Optional[Any] = None


class ErrorResponse(BaseModel):
    """Consistent error envelope used by every endpoint."""

    error: ErrorDetail


# --------------------------------------------------------------------------
# Phase 5: ingestion / knowledge base / QA / sessions
# --------------------------------------------------------------------------
from pydantic import Field  # noqa: E402

from app.services.qa_service import QAResult  # noqa: E402


class IngestRequest(BaseModel):
    """Body of ``POST /api/v1/ingestion/urls``."""

    urls: list[str] = Field(min_length=1, max_length=50)
    force: bool = False


class DocumentSummary(BaseModel):
    document_id: str
    source_url: str
    source_title: str
    chunk_count: int
    ingested_at: str


class KnowledgeBaseStatus(BaseModel):
    """Body of ``GET /api/v1/documents``."""

    document_count: int
    chunk_count: int
    embedding_model: str
    documents: list[DocumentSummary]


class AskRequest(BaseModel):
    """Body of ``POST /api/v1/qa/ask``. Without ``session_id`` nothing is saved."""

    question: str = Field(min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None, max_length=64)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    source_urls: Optional[list[str]] = Field(default=None, max_length=50)


class AskResponse(QAResult):
    session_id: Optional[str] = None


class CreateSessionRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)
