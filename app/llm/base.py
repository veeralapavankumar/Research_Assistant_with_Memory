"""Provider-neutral LLM interface and errors.

Nothing in this file is provider specific. ``QAService`` depends only on
:class:`LLMClient`; to change provider write another class with the same
``generate`` method (see ``gemini_client.py`` and its ``[LLM-PROVIDER]`` markers).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol


@dataclass(frozen=True)
class LLMResponse:
    """Normalised model output."""

    text: str
    model: str
    truncated: bool = False  # generation stopped because of the token limit
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


class LLMClient(Protocol):
    """Anything that can turn a system + user prompt into text."""

    def generate(self, *, system: str, user: str) -> LLMResponse: ...


class LLMError(Exception):
    """LLM call failed. Messages are safe to show (no keys, no prompts)."""

    code = "llm_error"

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable


class LLMAuthError(LLMError):
    code = "llm_auth_error"


class LLMQuotaError(LLMError):
    """The (free-tier) daily quota is exhausted; retrying will not help until it resets."""

    code = "llm_quota_exhausted"


class LLMResponseError(LLMError):
    """The model returned an empty, refused or otherwise unusable response."""

    code = "llm_malformed_response"
