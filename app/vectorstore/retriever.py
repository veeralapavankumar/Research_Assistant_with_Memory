"""Similarity retrieval over the persistent store.

Distance and threshold semantics
--------------------------------
* The collection uses **cosine distance** = ``1 - cosine_similarity``
  (0 identical, 1 orthogonal, 2 opposite). **Lower is better.**
* ``similarity`` on each result is simply ``1 - distance`` (informational).
* ``max_distance`` (``SIMILARITY_THRESHOLD`` in settings) is a *maximum
  distance*: a chunk is kept only if ``distance <= max_distance``. ``None``
  disables the cut-off. The cut-off is applied after the top-k search, so fewer
  than ``top_k`` chunks (or none) may be returned; an empty result means "no
  sufficiently relevant evidence" and drives the not-found answer in Phase 4.
* Distance ranges differ between embedding models: calibrate the threshold on real questions with the
  embedding model you use (Gemini embeddings: see docs/gemini.md) instead of guessing.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Sequence, Union

from pydantic import BaseModel

from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.errors import IngestionError
from app.ingestion.url_loader import normalize_url
from app.vectorstore.chroma_client import ChromaStore

logger = logging.getLogger(__name__)

USE_DEFAULT: Any = object()  # sentinel: "use the configured threshold"


class RetrievedChunk(BaseModel):
    """A retrieved chunk with its source and score."""

    chunk_id: str
    document_id: str
    content: str
    source_url: str
    source_title: str
    chunk_index: int
    distance: float  # cosine distance, lower is better
    similarity: float  # 1 - distance


class Retriever:
    """Embed a question and fetch the most relevant stored chunks."""

    def __init__(
        self,
        embedder: EmbeddingService,
        store: ChromaStore,
        *,
        top_k: int = 5,
        max_distance: Optional[float] = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self._embedder = embedder
        self._store = store
        self._top_k = top_k
        self._max_distance = max_distance

    @classmethod
    def from_settings(cls, settings: Any, embedder: EmbeddingService, store: ChromaStore) -> "Retriever":
        return cls(embedder, store, top_k=settings.top_k, max_distance=settings.similarity_threshold)

    @property
    def max_distance(self) -> Optional[float]:
        return self._max_distance

    def retrieve(
        self,
        question: str,
        *,
        top_k: Optional[int] = None,
        source_urls: Optional[Sequence[str]] = None,
        max_distance: Union[float, None, Any] = USE_DEFAULT,
    ) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks ordered by ascending distance.

        Args:
            question: natural-language query (embedded with the indexing model).
            top_k: override the configured number of chunks.
            source_urls: restrict to these pages (URLs are normalised first).
            max_distance: override the threshold; pass ``None`` to disable it.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty")
        k = top_k if top_k is not None else self._top_k
        if k <= 0:
            raise ValueError("top_k must be positive")
        limit = self._max_distance if max_distance is USE_DEFAULT else max_distance
        urls = self._normalise_filter(source_urls)

        vector = self._embedder.embed_query(question)
        hits = self._store.query(vector, k, source_urls=urls)
        results = [
            RetrievedChunk(
                chunk_id=h.chunk_id,
                document_id=h.metadata.get("document_id", ""),
                content=h.content,
                source_url=h.metadata.get("source_url", ""),
                source_title=h.metadata.get("source_title", ""),
                chunk_index=int(h.metadata.get("chunk_index", 0)),
                distance=h.distance,
                similarity=1.0 - h.distance,
            )
            for h in hits
            if limit is None or h.distance <= limit
        ]
        logger.info("Retrieved %d/%d chunks (threshold=%s)", len(results), len(hits), limit)
        return results

    @staticmethod
    def _normalise_filter(source_urls: Optional[Sequence[str]]) -> Optional[list[str]]:
        if source_urls is None:
            return None
        try:
            return [normalize_url(u) for u in source_urls]
        except IngestionError as exc:
            raise ValueError(f"Invalid source URL filter: {exc.message}") from None
