"""Persistent ChromaDB storage (reusable, never resets itself).

Guarantees
----------
* One persistent collection, opened with ``get_collection`` and only created
  when absent. ``allow_reset`` is disabled; there is no API that drops the
  collection or deletes unrelated documents.
* Distance metric: **cosine** (``hnsw:space=cosine``). Chroma reports
  ``distance = 1 - cosine_similarity`` (0 = identical direction, 1 =
  orthogonal, 2 = opposite); lower is better.
* The embedding model name is stored in collection metadata; opening the
  collection with a different model raises :class:`EmbeddingModelMismatchError`
  because vectors from different models are not comparable.
* ``replace_document`` upserts a document's chunks by stable id, then removes
  only *that document's* stale chunks (e.g. when a page got shorter).
* ``ChromaStore`` implements the ingestion ``DocumentRegistry`` protocol: a
  document is "known" only if all its chunks are present and consistent.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from app.ingestion.ingestion_service import make_chunk_id
from app.ingestion.models import ChunkRecord

logger = logging.getLogger(__name__)

DISTANCE_SPACE = "cosine"


class VectorStoreError(Exception):
    """Vector database failure (safe message)."""

    code = "vector_store_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class EmbeddingModelMismatchError(VectorStoreError):
    code = "embedding_model_mismatch"


class VectorDimensionError(VectorStoreError):
    code = "vector_dimension_error"


@dataclass(frozen=True)
class QueryHit:
    """One nearest-neighbour result (``distance`` is cosine distance)."""

    chunk_id: str
    content: str
    metadata: dict[str, Any]
    distance: float


@dataclass(frozen=True)
class DocumentInfo:
    """Summary of one stored document."""

    document_id: str
    source_url: str
    source_title: str
    chunk_count: int
    ingested_at: str
    content_hash: str


class ChromaStore:
    """Thin, reusable wrapper around one persistent Chroma collection."""

    def __init__(
        self,
        persist_directory: Path | str,
        collection_name: str,
        embedding_model: str,
        *,
        client: Optional[Any] = None,
    ) -> None:
        self._model = embedding_model
        self._name = collection_name
        self._lock = threading.RLock()
        self._dimension: Optional[int] = None
        if client is None:
            path = Path(persist_directory)
            path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(path),
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
            )
        self._client = client
        self._collection = self._open_collection()
        logger.info("Chroma collection '%s' ready (%d chunks)", collection_name, self._collection.count())

    @classmethod
    def from_settings(cls, settings: Any, **kwargs: Any) -> "ChromaStore":
        return cls(
            settings.chroma_persist_directory, settings.chroma_collection_name,
            settings.embedding_model, **kwargs,
        )

    # -- setup -------------------------------------------------------------
    def _open_collection(self) -> Any:
        try:
            collection = self._client.get_collection(self._name, embedding_function=None)
        except NotFoundError:
            try:
                return self._client.create_collection(
                    self._name,
                    metadata={"hnsw:space": DISTANCE_SPACE, "embedding_model": self._model},
                    embedding_function=None,
                )
            except Exception:  # lost a creation race with another process: re-open
                try:
                    collection = self._client.get_collection(self._name, embedding_function=None)
                except Exception:
                    logger.exception("Could not create or open collection")
                    raise VectorStoreError("Could not open the vector database collection.") from None
        except Exception:
            logger.exception("Could not open collection")
            raise VectorStoreError("Could not open the vector database collection.") from None
        meta = collection.metadata or {}
        stored = meta.get("embedding_model")
        if stored and stored != self._model:
            raise EmbeddingModelMismatchError(
                f"Collection was indexed with embedding model '{stored}' but '{self._model}' is configured. "
                "Re-index into a new collection (CHROMA_COLLECTION_NAME) or restore the original model."
            )
        if meta.get("hnsw:space", DISTANCE_SPACE) != DISTANCE_SPACE:
            raise VectorStoreError("Existing collection does not use cosine distance.")
        return collection

    # -- helpers -----------------------------------------------------------
    def _existing_dimension(self) -> Optional[int]:
        if self._dimension is None:
            sample = self._collection.get(limit=1, include=["embeddings"])
            embeddings = sample.get("embeddings")
            if embeddings is not None and len(embeddings) > 0:
                self._dimension = len(embeddings[0])
        return self._dimension

    def _check_dimensions(self, vectors: Sequence[Sequence[float]]) -> int:
        sizes = {len(v) for v in vectors}
        if len(sizes) != 1 or 0 in sizes:
            raise VectorDimensionError("Embeddings must all have the same non-zero size.")
        size = sizes.pop()
        existing = self._existing_dimension()
        if existing is not None and size != existing:
            raise VectorDimensionError(
                f"Embedding size {size} does not match the collection's size {existing}."
            )
        return size

    def _wrap(self, action: str, exc: Exception) -> VectorStoreError:
        logger.exception("Vector store %s failed", action)
        if "dimension" in str(exc).lower():
            return VectorDimensionError("Embedding size does not match the collection.")
        return VectorStoreError(f"Vector database {action} failed.")

    def _batch_size(self) -> int:
        try:
            return max(1, int(self._client.get_max_batch_size()))
        except Exception:
            return 1000

    # -- DocumentRegistry --------------------------------------------------
    def get_content_hash(self, document_id: str) -> Optional[str]:
        """Content hash of a *complete* stored document, else ``None``."""
        try:
            first = self._collection.get(ids=[make_chunk_id(document_id, 0)], include=["metadatas"])
            if not first["ids"]:
                return None
            meta = first["metadatas"][0] or {}
            present = len(self._collection.get(where={"document_id": document_id}, include=[])["ids"])
            if meta.get("chunk_total") != present:
                return None  # interrupted/partial write: treat as not indexed so it is rebuilt
            value = meta.get("content_hash")
            return str(value) if value else None
        except VectorStoreError:
            raise
        except Exception as exc:
            raise self._wrap("lookup", exc) from None

    # -- writes ------------------------------------------------------------
    def replace_document(
        self, document_id: str, chunks: Sequence[ChunkRecord], embeddings: Sequence[Sequence[float]]
    ) -> int:
        """Store all chunks of one document; never touches other documents."""
        if not chunks:
            raise ValueError("chunks must not be empty")
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if any(c.document_id != document_id for c in chunks):
            raise ValueError("all chunks must belong to the given document_id")
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("chunk ids must be unique")
        with self._lock:
            self._check_dimensions(embeddings)
            total = len(chunks)
            # Chunk 0 carries the registry hash, so it is written last: an
            # interrupted run can never look "complete" with the new hash.
            ordered = sorted(zip(chunks, embeddings), key=lambda pair: -pair[0].chunk_index)
            step = self._batch_size()
            try:
                for i in range(0, total, step):
                    part = ordered[i : i + step]
                    self._collection.upsert(
                        ids=[c.chunk_id for c, _ in part],
                        embeddings=[list(e) for _, e in part],
                        documents=[c.content for c, _ in part],
                        metadatas=[self._metadata(c, total) for c, _ in part],
                    )
                self._dimension = len(embeddings[0])
                existing = self._collection.get(where={"document_id": document_id}, include=[])["ids"]
                keep = set(ids)
                stale = [i for i in existing if i not in keep]
                for i in range(0, len(stale), step):
                    self._collection.delete(ids=stale[i : i + step])
            except VectorStoreError:
                raise
            except Exception as exc:
                raise self._wrap("write", exc) from None
        logger.info("Stored document %s (%d chunks)", document_id, total)
        return total

    def _metadata(self, chunk: ChunkRecord, total: int) -> dict[str, Any]:
        return {
            "document_id": chunk.document_id,
            "source_url": chunk.source_url,
            "source_title": chunk.source_title,
            "chunk_index": chunk.chunk_index,
            "chunk_total": total,
            "ingested_at": chunk.ingested_at,
            "content_hash": chunk.content_hash,
            "embedding_model": self._model,
        }

    # -- reads -------------------------------------------------------------
    def count(self) -> int:
        """Number of stored chunks."""
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise self._wrap("count", exc) from None

    def query(
        self,
        embedding: Sequence[float],
        n_results: int,
        *,
        source_urls: Optional[Sequence[str]] = None,
    ) -> list[QueryHit]:
        """Nearest chunks by cosine distance (ascending), optional URL filter."""
        if n_results <= 0:
            raise ValueError("n_results must be positive")
        if source_urls is not None and not source_urls:
            return []
        try:
            total = self._collection.count()
            if total == 0:
                return []
            existing = self._existing_dimension()
            if existing is not None and len(embedding) != existing:
                raise VectorDimensionError(
                    f"Query embedding size {len(embedding)} does not match the collection's size {existing}."
                )
            kwargs: dict[str, Any] = {
                "query_embeddings": [list(embedding)],
                "n_results": min(n_results, total),
                "include": ["documents", "metadatas", "distances"],
            }
            if source_urls:
                urls = list(dict.fromkeys(source_urls))
                kwargs["where"] = {"source_url": urls[0]} if len(urls) == 1 else {"source_url": {"$in": urls}}
            raw = self._collection.query(**kwargs)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise self._wrap("query", exc) from None
        hits = [
            QueryHit(chunk_id=cid, content=doc or "", metadata=dict(meta or {}), distance=max(0.0, float(dist)))
            for cid, doc, meta, dist in zip(
                raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0]
            )
        ]
        return sorted(hits, key=lambda h: h.distance)

    def list_documents(self) -> list[DocumentInfo]:
        """One summary per stored document (ordered by URL)."""
        try:
            raw = self._collection.get(include=["metadatas"])
        except Exception as exc:
            raise self._wrap("listing", exc) from None
        docs: dict[str, dict[str, Any]] = {}
        for meta in raw["metadatas"] or []:
            entry = docs.setdefault(meta["document_id"], {"meta": meta, "count": 0})
            entry["count"] += 1
        return sorted(
            (
                DocumentInfo(
                    document_id=doc_id, source_url=e["meta"]["source_url"],
                    source_title=e["meta"]["source_title"], chunk_count=e["count"],
                    ingested_at=e["meta"]["ingested_at"], content_hash=e["meta"]["content_hash"],
                )
                for doc_id, e in docs.items()
            ),
            key=lambda d: d.source_url,
        )
