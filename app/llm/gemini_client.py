"""Gemini client (answer generation) with retries and defensive response parsing.

[LLM-PROVIDER] Everything provider-specific lives in this file and in ``app/providers/gemini.py``: the SDK call
(``models.generate_content``), the request configuration and the response/finish-reason handling. Search the
project for ``[LLM-PROVIDER]`` to find every place to change when moving to another provider; the rest of the
application only uses ``app.llm.base.LLMClient``.

Free-tier notes
  * Use a model that is free on your account (default ``gemini-3.1-flash-lite``; see ``docs/gemini.md``).
  * On Gemini 3 models ``max_output_tokens`` is shared with *thinking* tokens, so thinking is pinned low
    (``LLM_THINKING_LEVEL=minimal``; ``LLM_THINKING_BUDGET`` is the equivalent for 2.5 models) to keep the whole
    budget for the answer. Grounded Q&A does not need deep reasoning.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Callable, Optional

from app.llm.base import LLMAuthError, LLMError, LLMQuotaError, LLMResponse, LLMResponseError
from app.providers import gemini
from app.providers.gemini import Failure, genai_types

logger = logging.getLogger(__name__)

_BLOCKED_FINISH = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT"}
_BLOCKED_MESSAGE = "Gemini blocked this response (its safety filters declined to answer). Try rephrasing the question."


class GeminiClient:
    """``LLMClient`` implementation backed by the Gemini API."""

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        max_tokens: int = 2048,
        temperature: Optional[float] = None,
        thinking_level: Optional[str] = "minimal",
        thinking_budget: Optional[int] = None,
        max_retries: int = 3,
        base_delay: float = 2.0,
        max_delay: float = 70.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if thinking_level is not None and thinking_budget is not None:
            raise ValueError("set either thinking_level (Gemini 3) or thinking_budget (Gemini 2.5), not both")
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._thinking_level = thinking_level
        self._thinking_budget = thinking_budget
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._max_delay = max_delay
        self._sleep = sleep

    @classmethod
    def from_settings(cls, settings: Any, client: Any = None, **kwargs: Any) -> "GeminiClient":
        """Build from :class:`Settings`; ``client`` is injectable for tests."""
        if client is None:
            # [LLM-PROVIDER] Gemini client + API key (GEMINI_API_KEY). Retries are handled by this class.
            client = gemini.make_client(settings.gemini_api_key.get_secret_value())
        return cls(
            client,
            model=settings.llm_model,  # [LLM-PROVIDER]
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
            thinking_level=settings.llm_thinking_level,
            thinking_budget=settings.llm_thinking_budget,
            max_retries=settings.llm_max_retries,
            **kwargs,
        )

    @property
    def model_name(self) -> str:
        return self._model

    # ------------------------------------------------------------------
    def _config(self, system: str) -> Any:
        options: dict[str, Any] = {"system_instruction": system, "max_output_tokens": self._max_tokens}
        if self._temperature is not None:
            options["temperature"] = self._temperature
        if self._thinking_level is not None:
            options["thinking_config"] = genai_types.ThinkingConfig(thinking_level=self._thinking_level.upper())
        elif self._thinking_budget is not None:
            options["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=self._thinking_budget)
        return genai_types.GenerateContentConfig(**options)

    def generate(self, *, system: str, user: str) -> LLMResponse:
        """Send one prompt and return the normalised response."""
        config = self._config(system)
        attempts = self._max_retries + 1
        for attempt in range(attempts):
            try:
                response = self._client.models.generate_content(  # [LLM-PROVIDER] the Gemini call
                    model=self._model, contents=user, config=config)
                return self._parse(response)
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 - classified below; never re-raised raw (could hold secrets)
                self._raise_or_wait(gemini.classify(exc), exc, attempt, attempts)
        raise LLMError(gemini.MESSAGES[gemini.OTHER])  # pragma: no cover

    # ------------------------------------------------------------------
    def _raise_or_wait(self, failure: Failure, exc: Exception, attempt: int, attempts: int) -> None:
        if failure.kind == gemini.AUTH:
            raise LLMAuthError(failure.message) from None
        if failure.kind == gemini.QUOTA_DAILY:
            raise LLMQuotaError(failure.message) from None
        if not failure.retryable:
            logger.error("LLM request failed permanently (%s: %s)", failure.kind, type(exc).__name__)
            raise LLMError(failure.message) from None
        if attempt == attempts - 1 or (failure.kind == gemini.NETWORK and attempt >= gemini.NETWORK_ATTEMPTS - 1):
            logger.error("LLM retries exhausted (%s)", failure.kind)
            raise LLMError(failure.message, retryable=True) from None
        backoff = min(self._max_delay, self._base_delay * (2 ** attempt)) + random.uniform(0, 0.5)
        advised = failure.retry_after + 1.0 if failure.retry_after else 0.0
        delay = min(self._max_delay, max(backoff, advised))
        logger.warning("LLM attempt %d/%d failed (%s); retrying in %.1fs", attempt + 1, attempts, failure.kind, delay)
        self._sleep(delay)

    def _parse(self, response: Any) -> LLMResponse:
        feedback = getattr(response, "prompt_feedback", None)
        if getattr(feedback, "block_reason", None):
            raise LLMResponseError(_BLOCKED_MESSAGE)
        candidates = getattr(response, "candidates", None)
        if not isinstance(candidates, (list, tuple)) or not candidates:
            raise LLMResponseError("Gemini returned no answer.")
        candidate = candidates[0]
        finish = getattr(candidate.finish_reason, "name", str(candidate.finish_reason or "")).upper() if getattr(candidate, "finish_reason", None) else ""
        if finish in _BLOCKED_FINISH:
            raise LLMResponseError(_BLOCKED_MESSAGE)
        parts = getattr(getattr(candidate, "content", None), "parts", None) or []
        text = "".join(
            p.text for p in parts
            if isinstance(getattr(p, "text", None), str) and not getattr(p, "thought", None)  # skip thought summaries
        ).strip()
        if not text:
            if finish == "MAX_TOKENS":
                raise LLMResponseError("Gemini ran out of output tokens before answering. Raise LLM_MAX_TOKENS or lower the thinking level.")
            raise LLMResponseError("Gemini returned an empty response.")
        usage = getattr(response, "usage_metadata", None)
        return LLMResponse(
            text=text,
            model=str(getattr(response, "model_version", None) or self._model),
            truncated=(finish == "MAX_TOKENS"),
            input_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
        )
