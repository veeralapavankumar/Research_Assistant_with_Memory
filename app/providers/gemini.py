"""Shared Gemini plumbing: client factory and error classification.

[LLM-PROVIDER] [EMBEDDING-PROVIDER] Both answer generation and embeddings use the Gemini API with one key
(``GEMINI_API_KEY``, created for free in Google AI Studio). This is the only module besides
``app/llm/gemini_client.py`` and ``app/embeddings/embedding_service.py`` that imports the Google SDK.

Free-tier reality this module is built for
  * limits are low and per project (requests/minute, tokens/minute, requests/day): HTTP 429 is normal. A
    per-minute 429 is retried after the delay Google reports; a *daily* quota 429 is not retried (it resets at
    midnight Pacific time) and gets its own clear message.
  * free-tier content may be used by Google to improve its products: do not ingest confidential pages.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from google import genai  # [LLM-PROVIDER] [EMBEDDING-PROVIDER]
from google.genai import errors as genai_errors  # [LLM-PROVIDER] [EMBEDDING-PROVIDER]
from google.genai import types as genai_types  # [LLM-PROVIDER] [EMBEDDING-PROVIDER]

DEFAULT_TIMEOUT_SECONDS = 60.0
NETWORK_ATTEMPTS = 3  # connection problems are retried briefly; rate limits get the full retry budget

# Kinds of failure, from least to most "give up now".
RATE_LIMITED, SERVER, NETWORK = "rate_limited", "server", "network"  # retryable
AUTH, NOT_FOUND, BAD_REQUEST, QUOTA_DAILY, OTHER = "auth", "not_found", "bad_request", "quota_daily", "other"

# Safe, user-facing explanations (never contain keys, prompts or raw provider text).
MESSAGES = {
    AUTH: "Gemini rejected the API key or its permissions. Check GEMINI_API_KEY (create a free key in Google AI Studio).",
    NOT_FOUND: "Gemini does not know the configured model name. Check LLM_MODEL / EMBEDDING_MODEL and pick a model that is free on your account.",
    BAD_REQUEST: "Gemini rejected the request (check the model name, the settings and the input).",
    QUOTA_DAILY: "The Gemini free-tier daily quota is used up. It resets at midnight Pacific time; try again later or switch to another free-tier model.",
    RATE_LIMITED: "Gemini is rate limiting requests (free-tier limits are low). Wait a minute and try again.",
    SERVER: "Gemini is temporarily unavailable. Try again in a moment.",
    NETWORK: "Could not reach the Gemini API (network problem). Check your internet connection.",
    OTHER: "The Gemini request failed.",
}


@dataclass(frozen=True)
class Failure:
    """A classified provider failure."""

    kind: str
    retry_after: Optional[float] = None

    @property
    def retryable(self) -> bool:
        return self.kind in (RATE_LIMITED, SERVER, NETWORK)

    @property
    def message(self) -> str:
        return MESSAGES[self.kind]


def make_client(api_key: str, *, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS, httpx_client: Optional[httpx.Client] = None) -> Any:
    """Create a Gemini SDK client. Retries are done by our services (SDK retries stay off).

    ``httpx_client`` lets tests route the real SDK through a stand-in server.
    """
    options = genai_types.HttpOptions(timeout=int(timeout_seconds * 1000), httpx_client=httpx_client)
    return genai.Client(api_key=api_key, http_options=options)  # [LLM-PROVIDER] [EMBEDDING-PROVIDER] the API key is used here


def _retry_delay(blob: str, message: str) -> Optional[float]:
    for pattern, text in ((r'"retrydelay":\s*"([\d.]+)s"', blob), (r"retry in ([\d.]+)\s*s", message.lower())):
        match = re.search(pattern, text)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
    return None


_HTTP_LIBRARIES = {"httpx", "httpx2", "httpcore"}


def _is_network_error(exc: BaseException) -> bool:
    """True for connect/read/timeout/protocol failures.

    The Google SDK may use ``httpx`` or its own ``httpx2`` fork, whose exceptions are different classes, so
    the exception hierarchy is checked by name instead of with ``isinstance`` against one library.
    """
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    return any(k.__name__ == "TransportError" and k.__module__.split(".")[0] in _HTTP_LIBRARIES for k in type(exc).__mro__)


def classify(exc: BaseException) -> Failure:
    """Map an SDK/network exception to a :class:`Failure` (kind, retry delay)."""
    if _is_network_error(exc):
        return Failure(NETWORK)
    if not isinstance(exc, genai_errors.APIError):
        return Failure(OTHER)
    code = exc.code if isinstance(exc.code, int) else 0
    message = str(exc.message or "")
    text = f"{exc.status or ''} {message}".lower()
    try:
        blob = json.dumps(exc.details, default=str).lower() if exc.details else ""
    except (TypeError, ValueError):
        blob = ""
    if code in (401, 403) or (code == 400 and ("api key" in text or "api_key_invalid" in blob)):
        return Failure(AUTH)
    if code == 404:
        return Failure(NOT_FOUND)
    if code == 429:
        if "perday" in blob or "per day" in text or "daily" in text:
            return Failure(QUOTA_DAILY)
        return Failure(RATE_LIMITED, _retry_delay(blob, message))
    if code == 408 or code >= 500:
        return Failure(SERVER, _retry_delay(blob, message))
    if code in (400, 422):
        return Failure(BAD_REQUEST)
    return Failure(OTHER)
