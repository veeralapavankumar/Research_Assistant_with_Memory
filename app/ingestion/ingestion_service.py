"""Orchestrates fetch -> extract -> clean -> chunk for one or many URLs.

No embeddings, no storage, no deletion: the service only prepares
:class:`ChunkRecord` objects and reports whether a page is new, updated or
unchanged relative to a :class:`DocumentRegistry`.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import Optional, Protocol, Sequence
from urllib.parse import urlsplit

from app.ingestion.chunker import chunk_text
from app.ingestion.content_extractor import extract_content
from app.ingestion.errors import EmptyContentError, IngestionError
from app.ingestion.models import BatchIngestionResult, ChunkRecord, IngestionResult
from app.ingestion.registry import DocumentRegistry
from app.ingestion.text_cleaner import clean_text
from app.ingestion.url_loader import LoadedPage, UrlLoader, normalize_url, safe_url_for_log

logger = logging.getLogger(__name__)

MIN_CONTENT_CHARS = 20


class PageLoader(Protocol):
    """Anything that can fetch a page (``UrlLoader`` or a test double)."""

    def load(self, url: str) -> LoadedPage: ...


def make_document_id(source_url: str) -> str:
    """Deterministic id from the normalised URL."""
    return "doc_" + hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:16]


def make_chunk_id(document_id: str, chunk_index: int) -> str:
    """Deterministic chunk id (stable across re-ingestion)."""
    return f"{document_id}-{chunk_index:05d}"


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_batch_result(results: Sequence[IngestionResult]) -> BatchIngestionResult:
    """Aggregate per-URL results into a batch summary."""
    failed = sum(r.status == "failed" for r in results)
    skipped = sum(r.status == "skipped_duplicate" for r in results)
    successful = len(results) - failed - skipped
    status = "failed" if successful == 0 and failed else ("partial" if failed else "completed")
    return BatchIngestionResult(
        status=status, total_urls=len(results), successful=successful,
        failed=failed, skipped=skipped, results=list(results),
    )


class IngestionService:
    """Prepare webpages for embedding."""

    def __init__(
        self,
        *,
        loader: PageLoader,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        registry: Optional[DocumentRegistry] = None,
        max_urls_per_request: int = 20,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self._loader = loader
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._registry = registry
        self._max_urls = max_urls_per_request

    @classmethod
    def from_settings(  # type: ignore[no-untyped-def]
        cls, settings, registry: Optional[DocumentRegistry] = None, loader: Optional[PageLoader] = None
    ) -> "IngestionService":
        return cls(
            loader=loader or UrlLoader.from_settings(settings),
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            registry=registry,
            max_urls_per_request=settings.max_urls_per_request,
        )

    # ------------------------------------------------------------------
    def ingest_url(self, url: str, *, force: bool = False) -> IngestionResult:
        """Ingest one URL; never raises for expected per-URL failures."""
        requested = str(url).strip()
        try:
            page = self._loader.load(requested)
            extracted = extract_content(page.content)
            text = clean_text(extracted.text)
            if len(text) < MIN_CONTENT_CHARS:
                raise EmptyContentError(
                    "The page has no readable text (it may be empty or require JavaScript)."
                )
            source_url = normalize_url(page.final_url)
            document_id = make_document_id(source_url)
            content_hash = _hash_text(text)
            title = extracted.title or urlsplit(source_url).hostname or source_url
            previous = self._registry.get_content_hash(document_id) if self._registry else None
            now = datetime.now(timezone.utc).isoformat()

            if previous == content_hash and not force:
                logger.info("Unchanged: %s", safe_url_for_log(source_url))
                return IngestionResult(
                    status="unchanged", requested_url=requested, source_url=source_url,
                    document_id=document_id, source_title=title, content_hash=content_hash,
                    ingested_at=now,
                )

            pieces = chunk_text(text, self._chunk_size, self._chunk_overlap)
            chunks = [
                ChunkRecord(
                    chunk_id=make_chunk_id(document_id, i), document_id=document_id,
                    source_url=source_url, source_title=title, chunk_index=i,
                    content=piece, ingested_at=now, content_hash=content_hash,
                )
                for i, piece in enumerate(pieces)
            ]
            status = "updated" if previous is not None else "new"
            logger.info("%s: %s (%d chunks)", status.capitalize(), safe_url_for_log(source_url), len(chunks))
            return IngestionResult(
                status=status, requested_url=requested, source_url=source_url,
                document_id=document_id, source_title=title, content_hash=content_hash,
                chunk_count=len(chunks), ingested_at=now, chunks=chunks,
            )
        except IngestionError as exc:
            logger.warning("Ingestion failed (%s) for %s", exc.code, safe_url_for_log(requested))
            return IngestionResult(
                status="failed", requested_url=requested, error_code=exc.code, error_message=exc.message
            )
        except Exception:
            logger.exception("Unexpected ingestion error for %s", safe_url_for_log(requested))
            return IngestionResult(
                status="failed", requested_url=requested, error_code="unexpected_error",
                error_message="An unexpected error occurred while ingesting this URL.",
            )

    def ingest_urls(self, urls: Sequence[str], *, force: bool = False) -> BatchIngestionResult:
        """Ingest several URLs; one failure never aborts the batch."""
        if not urls:
            raise ValueError("urls must not be empty")
        if len(urls) > self._max_urls:
            raise ValueError(f"at most {self._max_urls} URLs per request")

        results: list[IngestionResult] = []
        seen_keys: set[str] = set()
        seen_docs: set[str] = set()
        for raw in urls:
            key = self._dedupe_key(raw)
            if key in seen_keys:
                results.append(self._duplicate(raw))
                continue
            seen_keys.add(key)
            result = self.ingest_url(raw, force=force)
            if result.document_id and result.document_id in seen_docs:
                result = self._duplicate(raw, result.source_url, result.document_id)
            elif result.document_id:
                seen_docs.add(result.document_id)
            results.append(result)

        return build_batch_result(results)

    # ------------------------------------------------------------------
    @staticmethod
    def _dedupe_key(raw: str) -> str:
        try:
            return normalize_url(raw)
        except IngestionError:
            return str(raw).strip()

    @staticmethod
    def _duplicate(raw: str, source_url: Optional[str] = None, document_id: Optional[str] = None) -> IngestionResult:
        return IngestionResult(
            status="skipped_duplicate", requested_url=str(raw).strip(), source_url=source_url,
            document_id=document_id, error_message="Duplicate of an earlier URL in this request.",
        )
