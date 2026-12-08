"""Question answering over the knowledge base (retrieve -> prompt -> Gemini -> validate).

Outcomes
--------
* Found: ``found=True``, answer with validated ``[n]`` citations, ``sources``.
* Not found: ``found=False`` and answer exactly "Not found in the provided
  sources." Reasons: ``no_relevant_chunks`` (the model is not even called),
  ``model_not_found`` (the model itself said so), ``no_valid_citations``, ``empty_answer``.
* Infrastructure failures are not "not found": they raise typed errors
  (``EmbeddingError``, ``VectorStoreError``, ``LLMError`` ...) with safe
  messages, for the API layer to translate.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Sequence, Union

from pydantic import BaseModel, Field

from app.llm.base import LLMClient
from app.llm.prompt_templates import NOT_FOUND_MESSAGE, SYSTEM_PROMPT, build_user_prompt
from app.services.citation_service import CitationService, SourceCitation
from app.services.context_builder import build_contexts
from app.vectorstore.retriever import USE_DEFAULT, Retriever

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000


class RetrievedChunkInfo(BaseModel):
    """Retrieval transparency: what was found and whether it was sent."""

    chunk_id: str
    source_url: str
    source_title: str
    chunk_index: int
    distance: float
    used: bool
    skipped_reason: Optional[str] = None


class RetrievalInfo(BaseModel):
    top_k: int
    max_distance: Optional[float]
    retrieved_count: int
    used_chunk_count: int
    chunks: list[RetrievedChunkInfo] = Field(default_factory=list)


class QAResult(BaseModel):
    """Answer, citations and retrieval details."""

    question: str
    answer: str
    found: bool
    formatted_answer: str  # answer + "Sources:" block (just the answer if not found)
    sources: list[SourceCitation] = Field(default_factory=list)
    retrieval: RetrievalInfo
    warnings: list[str] = Field(default_factory=list)
    reason: Optional[str] = None
    model: Optional[str] = None
    truncated: bool = False


class QAService:
    """Reusable grounded QA service."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        citations: Optional[CitationService] = None,
        *,
        top_k: int = 5,
        max_context_chars: int = 12000,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._citations = citations or CitationService()
        self._top_k = top_k
        self._max_context_chars = max_context_chars

    @classmethod
    def from_settings(cls, settings: Any, retriever: Retriever, llm: LLMClient) -> "QAService":
        return cls(retriever, llm, top_k=settings.top_k, max_context_chars=settings.max_context_chars)

    def ask(
        self,
        question: str,
        *,
        top_k: Optional[int] = None,
        source_urls: Optional[Sequence[str]] = None,
        max_distance: Union[float, None, Any] = USE_DEFAULT,
    ) -> QAResult:
        """Answer ``question`` from the indexed sources.

        Raises:
            ValueError: blank/oversized question or invalid filters.
            EmbeddingError, VectorStoreError, LLMError: infrastructure failures.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question must be at most {MAX_QUESTION_CHARS} characters")
        k = top_k if top_k is not None else self._top_k
        limit = self._retriever.max_distance if max_distance is USE_DEFAULT else max_distance

        chunks = self._retriever.retrieve(question, top_k=k, source_urls=source_urls, max_distance=max_distance)
        if not chunks:
            logger.info("No relevant chunks; skipping the LLM call")
            return self._result(question, k, limit, [], None, NOT_FOUND_MESSAGE, False, [], "no_relevant_chunks", None, False)

        build = build_contexts(chunks, self._max_context_chars)
        response = self._llm.generate(system=SYSTEM_PROMPT, user=build_user_prompt(question, build.sources))
        processed = self._citations.process(response.text, build.sources)
        warnings = list(processed.warnings)
        if response.truncated:
            warnings.append("The model's answer was cut off by the token limit and may be incomplete.")
        logger.info("Answered: found=%s sources=%d chunks_used=%d", processed.found,
                    len(processed.cited_sources), len(build.used_chunk_ids))
        return self._result(
            question, k, limit, chunks, build, processed.answer, processed.found, processed.cited_sources,
            processed.reason, response.model, response.truncated, warnings, processed.sources_text,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _result(question, k, limit, chunks, build, answer, found, sources, reason, model, truncated,
                warnings=None, sources_text="") -> QAResult:  # type: ignore[no-untyped-def]
        used = build.used_chunk_ids if build else set()
        skipped = build.skipped if build else {}
        infos = [
            RetrievedChunkInfo(
                chunk_id=c.chunk_id, source_url=c.source_url, source_title=c.source_title,
                chunk_index=c.chunk_index, distance=c.distance, used=c.chunk_id in used,
                skipped_reason=skipped.get(c.chunk_id),
            )
            for c in chunks
        ]
        formatted = f"{answer}\n\n{sources_text}" if found and sources_text else answer
        return QAResult(
            question=question, answer=answer, found=found, formatted_answer=formatted, sources=list(sources),
            retrieval=RetrievalInfo(top_k=k, max_distance=limit, retrieved_count=len(chunks),
                                    used_chunk_count=len(used), chunks=infos),
            warnings=warnings or [], reason=reason, model=model, truncated=truncated,
        )
