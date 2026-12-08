"""Document registry: what is already indexed (used for duplicate detection).

The ingestion service only *reads* the registry. Whoever stores the chunks
(Phase 3 indexer) records the hash **after** a successful write, so a failed
embedding/storage run can never make a document look "unchanged".
"""
from __future__ import annotations

from typing import Optional, Protocol


class DocumentRegistry(Protocol):
    """Lookup of the indexed content hash for a document id."""

    def get_content_hash(self, document_id: str) -> Optional[str]: ...


class InMemoryDocumentRegistry:
    """Simple registry for tests and one-off scripts."""

    def __init__(self) -> None:
        self._hashes: dict[str, str] = {}

    def get_content_hash(self, document_id: str) -> Optional[str]:
        return self._hashes.get(document_id)

    def mark_indexed(self, document_id: str, content_hash: str) -> None:
        self._hashes[document_id] = content_hash
