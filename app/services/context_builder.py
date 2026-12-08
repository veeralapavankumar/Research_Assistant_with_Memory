"""Turn retrieved chunks into numbered, de-duplicated source contexts.

* Sources are numbered **per page** (URL), most relevant page first, so the
  answer's ``[n]`` maps to one page title + URL (and to the chunk ids below it).
* Duplicates are not sent twice: repeated chunk ids and identical text within
  one page are dropped, and adjacent chunks of a page are merged with their
  designed overlap trimmed away.
* A character budget keeps the prompt bounded: chunks are admitted in order of
  relevance (lowest distance first) until the budget is used. The first chunk
  is always admitted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from app.vectorstore.retriever import RetrievedChunk

_MIN_OVERLAP = 20
_MAX_OVERLAP_SCAN = 600
PASSAGE_SEPARATOR = "\n\n[...]\n\n"


@dataclass(frozen=True)
class SourceContext:
    """One numbered source page and the retrieved text sent for it."""

    number: int
    title: str
    url: str
    chunk_ids: tuple[str, ...]
    best_distance: float
    text: str


@dataclass
class ContextBuild:
    """Result of :func:`build_contexts`."""

    sources: list[SourceContext]
    used_chunk_ids: set[str] = field(default_factory=set)
    skipped: dict[str, str] = field(default_factory=dict)  # chunk_id -> reason


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def _overlap(previous: str, current: str) -> int:
    limit = min(len(previous), len(current), _MAX_OVERLAP_SCAN)
    for k in range(limit, _MIN_OVERLAP - 1, -1):
        if previous.endswith(current[:k]):
            return k
    return 0


def _merge_passages(chunks: Sequence[RetrievedChunk]) -> str:
    passages: list[str] = []
    previous_index = None
    for chunk in sorted(chunks, key=lambda c: c.chunk_index):
        if previous_index is not None and chunk.chunk_index == previous_index + 1:
            k = _overlap(passages[-1], chunk.content)
            passages[-1] += chunk.content[k:] if k else " " + chunk.content
        else:
            passages.append(chunk.content)
        previous_index = chunk.chunk_index
    return PASSAGE_SEPARATOR.join(passages)


def build_contexts(chunks: Sequence[RetrievedChunk], max_chars: int) -> ContextBuild:
    """Select, de-duplicate, merge and number retrieved chunks."""
    build = ContextBuild(sources=[])
    seen_ids: set[str] = set()
    seen_text: set[tuple[str, str]] = set()
    accepted: list[RetrievedChunk] = []
    total = 0
    for chunk in sorted(chunks, key=lambda c: c.distance):
        key = (chunk.source_url, _norm(chunk.content))
        if chunk.chunk_id in seen_ids or key in seen_text:
            build.skipped[chunk.chunk_id] = "duplicate"
            continue
        if accepted and total + len(chunk.content) > max_chars:
            build.skipped[chunk.chunk_id] = "context_budget"
            continue
        seen_ids.add(chunk.chunk_id)
        seen_text.add(key)
        accepted.append(chunk)
        total += len(chunk.content)

    by_url: dict[str, list[RetrievedChunk]] = {}
    for chunk in accepted:  # `accepted` is in relevance order, so pages are too
        by_url.setdefault(chunk.source_url, []).append(chunk)
    for number, (url, group) in enumerate(by_url.items(), start=1):
        build.sources.append(
            SourceContext(
                number=number,
                title=" ".join(group[0].source_title.split()) or url,
                url=url,
                chunk_ids=tuple(c.chunk_id for c in sorted(group, key=lambda c: c.chunk_index)),
                best_distance=min(c.distance for c in group),
                text=_merge_passages(group),
            )
        )
        build.used_chunk_ids.update(c.chunk_id for c in group)
    return build
