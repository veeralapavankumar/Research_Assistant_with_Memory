"""Ingestion and knowledge-base endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.dependencies import Container, get_container
from app.api.errors import InvalidRequestError
from app.api.schemas import DocumentSummary, IngestRequest, KnowledgeBaseStatus
from app.ingestion.models import BatchIngestionResult

router = APIRouter(prefix="/api/v1", tags=["knowledge-base"])


@router.post("/ingestion/urls", response_model=BatchIngestionResult)
def ingest_urls(body: IngestRequest, c: Container = Depends(get_container)) -> BatchIngestionResult:
    """Ingest URLs; per-URL failures are reported in ``results`` (HTTP 200)."""
    try:
        return c.indexer.index_urls(body.urls, force=body.force)
    except ValueError as exc:
        raise InvalidRequestError(str(exc)) from None


@router.get("/documents", response_model=KnowledgeBaseStatus)
def list_documents(c: Container = Depends(get_container)) -> KnowledgeBaseStatus:
    """Everything currently in the knowledge base."""
    docs = c.store.list_documents()
    return KnowledgeBaseStatus(
        document_count=len(docs),
        chunk_count=c.store.count(),
        embedding_model=c.settings.embedding_model,
        documents=[DocumentSummary(document_id=d.document_id, source_url=d.source_url, source_title=d.source_title,
                                   chunk_count=d.chunk_count, ingested_at=d.ingested_at) for d in docs],
    )
