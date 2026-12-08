"""Structured ingestion data models (shared with later phases)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

IngestionStatus = Literal["new", "updated", "unchanged", "skipped_duplicate", "failed"]


class ChunkRecord(BaseModel):
    """One embeddable chunk with full source metadata."""

    chunk_id: str
    document_id: str
    source_url: str
    source_title: str
    chunk_index: int
    content: str
    ingested_at: str  # ISO-8601 UTC
    content_hash: str  # SHA-256 of the whole cleaned document text


class IngestionResult(BaseModel):
    """Outcome for one URL. ``chunks`` is in-process only (not serialised)."""

    status: IngestionStatus
    requested_url: str
    source_url: Optional[str] = None
    document_id: Optional[str] = None
    source_title: Optional[str] = None
    content_hash: Optional[str] = None
    chunk_count: int = 0
    ingested_at: Optional[str] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    chunks: list[ChunkRecord] = Field(default_factory=list, exclude=True)


class BatchIngestionResult(BaseModel):
    """Outcome for a batch of URLs."""

    status: Literal["completed", "partial", "failed"]
    total_urls: int
    successful: int  # new + updated + unchanged
    failed: int
    skipped: int  # duplicates inside the request
    results: list[IngestionResult]
