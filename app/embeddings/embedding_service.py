"""Gemini embeddings with batching, retries and dimension validation.

[EMBEDDING-PROVIDER] Everything provider-specific lives in this file and in ``app/providers/gemini.py``
(client creation, the ``embed_content`` call, exception handling). To switch providers, write another class with
the same ``embed_documents`` / ``embed_query`` methods. Changing provider, model or dimensions changes the vector
space: the Chroma collection must be re-indexed (the store refuses mixed models).

Model: ``gemini-embedding-001`` (free for text, text only). Documents are embedded with task type
``RETRIEVAL_DOCUMENT`` and questions with ``RETRIEVAL_QUERY``: Google's recommended asymmetric pairing, so the
*same model and dimensions* are always used on both sides. Vectors shorter than the default 3072 are not
normalised by the API for this model, so they are L2-normalised here (cosine distance is unaffected by scale, but
normalised vectors are what the documentation prescribes).

``gemini-embedding-2`` is deliberately rejected: it has no task types and merges a list of inputs into ONE vector,
which would break one-vector-per-chunk indexing.
"""
from __future__ import annotations

import logging
import math
import random
import time
from typing import Any, Callable, Optional, Sequence

from app.providers import gemini
from app.providers.gemini import Failure, genai_types

logger = logging.getLogger(__name__)

DEFAULT_DIMENSIONS = 3072
KNOWN_DIMENSIONS = {"gemini-embedding-001": DEFAULT_DIMENSIONS}  # [EMBEDDING-PROVIDER] default vector size
MAX_BATCH = 100  # the batch endpoint accepts at most 100 texts per request
DOCUMENT_TASK, QUERY_TASK = "RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"


class EmbeddingError(Exception):
    """Embedding failed. Messages are safe to show (no keys, no inputs)."""

    code = "embedding_error"

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable


class EmbeddingAuthError(EmbeddingError):
    code = "embedding_auth_error"


class EmbeddingQuotaError(EmbeddingError):
    """The free-tier daily quota is exhausted (retrying will not help until it resets)."""

    code = "embedding_quota_exhausted"


class EmbeddingDimensionError(EmbeddingError):
    code = "embedding_dimension_error"


class EmbeddingService:
    """Generate embeddings for documents and queries."""

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        dimensions: Optional[int] = None,
        batch_size: int = MAX_BATCH,
        max_retries: int = 5,
        base_delay: float = 2.0,
        max_delay: float = 70.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not 0 < batch_size <= MAX_BATCH:
            raise ValueError(f"batch_size must be between 1 and {MAX_BATCH}")
        if model.startswith("gemini-embedding-2"):
            raise ValueError("gemini-embedding-2 is not supported (no task types, merges inputs); use gemini-embedding-001")
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self._expected = dimensions or KNOWN_DIMENSIONS.get(model)
        self._observed: Optional[int] = None
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._max_delay = max_delay
        self._sleep = sleep

    @classmethod
    def from_settings(cls, settings: Any, client: Any = None, **kwargs: Any) -> "EmbeddingService":
        """Build from :class:`Settings`; ``client`` is injectable for tests."""
        if client is None:
            # [EMBEDDING-PROVIDER] Gemini client + API key (GEMINI_API_KEY). Retries are handled by this class.
            client = gemini.make_client(settings.gemini_api_key.get_secret_value())
        return cls(
            client,
            model=settings.embedding_model,  # [EMBEDDING-PROVIDER]
            dimensions=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
            max_retries=settings.embedding_max_retries,
            **kwargs,
        )

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> Optional[int]:
        """Expected size if known, else the size observed so far."""
        return self._expected or self._observed

    # ------------------------------------------------------------------
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunks to be stored (``RETRIEVAL_DOCUMENT``), in batches, preserving order."""
        return self._embed_all(texts, DOCUMENT_TASK)

    def embed_query(self, text: str) -> list[float]:
        """Embed a question (``RETRIEVAL_QUERY``) with the same model/dimensions as the documents."""
        return self._embed_all([text], QUERY_TASK)[0]

    def _embed_all(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        if not texts:
            raise ValueError("texts must not be empty")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("texts must be non-empty strings")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(list(texts[start : start + self._batch_size]), task_type))
        return vectors

    # ------------------------------------------------------------------
    def _embed_batch(self, batch: list[str], task_type: str) -> list[list[float]]:
        config = genai_types.EmbedContentConfig(task_type=task_type, output_dimensionality=self._dimensions)
        attempts = self._max_retries + 1
        for attempt in range(attempts):
            try:
                response = self._client.models.embed_content(  # [EMBEDDING-PROVIDER] the Gemini call
                    model=self._model, contents=batch, config=config)
                return self._parse(response, len(batch))
            except EmbeddingError:
                raise
            except Exception as exc:  # noqa: BLE001 - classified below; never re-raised raw (could hold secrets)
                failure = gemini.classify(exc)
                self._raise_or_wait(failure, exc, attempt, attempts)
        raise EmbeddingError(gemini.MESSAGES[gemini.OTHER])  # pragma: no cover

    def _raise_or_wait(self, failure: Failure, exc: Exception, attempt: int, attempts: int) -> None:
        if failure.kind == gemini.AUTH:
            raise EmbeddingAuthError(failure.message) from None
        if failure.kind == gemini.QUOTA_DAILY:
            raise EmbeddingQuotaError(failure.message) from None
        if not failure.retryable:
            logger.error("Embedding request failed permanently (%s: %s)", failure.kind, type(exc).__name__)
            raise EmbeddingError(failure.message) from None
        if attempt == attempts - 1 or (failure.kind == gemini.NETWORK and attempt >= gemini.NETWORK_ATTEMPTS - 1):
            logger.error("Embedding retries exhausted (%s)", failure.kind)
            raise EmbeddingError(failure.message, retryable=True) from None
        delay = self._delay(attempt, failure)
        logger.warning("Embedding attempt %d/%d failed (%s); retrying in %.1fs", attempt + 1, attempts, failure.kind, delay)
        self._sleep(delay)

    def _delay(self, attempt: int, failure: Failure) -> float:
        backoff = min(self._max_delay, self._base_delay * (2 ** attempt)) + random.uniform(0, 0.5)
        advised = (failure.retry_after or 0.0) + 1.0 if failure.retry_after else 0.0  # +1 s safety margin
        return min(self._max_delay, max(backoff, advised))

    def _parse(self, response: Any, expected_count: int) -> list[list[float]]:
        items = getattr(response, "embeddings", None)
        if not isinstance(items, (list, tuple)) or len(items) != expected_count:
            raise EmbeddingError("Gemini returned an unexpected number of embeddings.")
        vectors = [[float(x) for x in (getattr(item, "values", None) or [])] for item in items]
        sizes = {len(v) for v in vectors}
        if len(sizes) != 1 or 0 in sizes:
            raise EmbeddingDimensionError("Gemini returned embeddings of inconsistent size.")
        size = sizes.pop()
        if self._expected and size != self._expected:
            raise EmbeddingDimensionError(
                f"Embedding size {size} does not match the expected {self._expected} for model '{self._model}'.")
        if self._observed is not None and size != self._observed:
            raise EmbeddingDimensionError("Embedding size changed between requests.")
        self._observed = size
        if size != DEFAULT_DIMENSIONS:  # truncated vectors are not normalised by the API for this model
            vectors = [self._normalise(v) for v in vectors]
        return vectors

    @staticmethod
    def _normalise(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0.0 or not math.isfinite(norm):
            raise EmbeddingError("Gemini returned an unusable (zero) embedding.")
        return [x / norm for x in vector]
