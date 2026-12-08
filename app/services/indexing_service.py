"""Glue: ingest URLs, embed new/changed documents, store them in Chroma.

* Duplicate detection comes from the store itself (it is the registry), so
  unchanged pages are neither re-embedded nor re-written.
* Each document is indexed independently: an embedding or storage failure marks
  that URL as failed and never affects other URLs or previously stored data.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from app.embeddings.embedding_service import EmbeddingError, EmbeddingService
from app.ingestion.ingestion_service import IngestionService, build_batch_result
from app.ingestion.models import BatchIngestionResult, IngestionResult
from app.vectorstore.chroma_client import ChromaStore, VectorStoreError

logger = logging.getLogger(__name__)


class IndexingService:
    """Ingest + embed + store."""

    def __init__(self, ingestion: IngestionService, embedder: EmbeddingService, store: ChromaStore) -> None:
        self._ingestion = ingestion
        self._embedder = embedder
        self._store = store

    @classmethod
    def from_settings(
        cls, settings: Any, *, embedder: Optional[EmbeddingService] = None, store: Optional[ChromaStore] = None
    ) -> "IndexingService":
        store = store or ChromaStore.from_settings(settings)
        embedder = embedder or EmbeddingService.from_settings(settings)
        return cls(IngestionService.from_settings(settings, registry=store), embedder, store)

    def index_url(self, url: str, *, force: bool = False) -> IngestionResult:
        return self._index(self._ingestion.ingest_url(url, force=force))

    def index_urls(self, urls: Sequence[str], *, force: bool = False) -> BatchIngestionResult:
        batch = self._ingestion.ingest_urls(urls, force=force)
        return build_batch_result([self._index(r) for r in batch.results])

    def _index(self, result: IngestionResult) -> IngestionResult:
        if not result.chunks:
            return result
        try:
            vectors = self._embedder.embed_documents([c.content for c in result.chunks])
            assert result.document_id is not None
            self._store.replace_document(result.document_id, result.chunks, vectors)
        except (EmbeddingError, VectorStoreError) as exc:
            logger.warning("Indexing failed (%s) for %s", exc.code, result.document_id)
            return self._failed(result, exc.code, exc.message)
        except Exception:
            logger.exception("Unexpected indexing error for %s", result.document_id)
            return self._failed(result, "unexpected_error", "An unexpected error occurred while indexing this URL.")
        return result.model_copy(update={"chunks": []})

    @staticmethod
    def _failed(result: IngestionResult, code: str, message: str) -> IngestionResult:
        return IngestionResult(
            status="failed", requested_url=result.requested_url, source_url=result.source_url,
            document_id=result.document_id, source_title=result.source_title,
            error_code=code, error_message=message,
        )
