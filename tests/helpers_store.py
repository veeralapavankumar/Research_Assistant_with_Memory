"""Helpers to build chunk records + vectors for vector-store tests."""
from __future__ import annotations

import hashlib
from typing import Sequence

from app.ingestion.ingestion_service import make_chunk_id, make_document_id
from app.ingestion.models import ChunkRecord
from app.ingestion.url_loader import normalize_url
from tests.fakes import fake_embed

MODEL = "test-embed"


def make_doc(url: str, texts: Sequence[str], title: str = "Title", version: str = "v1"):
    source = normalize_url(url)
    doc_id = make_document_id(source)
    content_hash = hashlib.sha256(("|".join(texts) + version).encode()).hexdigest()
    chunks = [
        ChunkRecord(
            chunk_id=make_chunk_id(doc_id, i), document_id=doc_id, source_url=source, source_title=title,
            chunk_index=i, content=t, ingested_at="2026-11-27T00:00:00+00:00", content_hash=content_hash,
        )
        for i, t in enumerate(texts)
    ]
    return doc_id, chunks, [fake_embed(t) for t in texts]
