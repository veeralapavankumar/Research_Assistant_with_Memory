"""Test doubles for the Gemini embeddings API (no network)."""
from __future__ import annotations

import hashlib
import math
import re
from types import SimpleNamespace
from typing import Any, Callable, Optional

import httpx
from google.genai import errors as genai_errors

DIMS = 256


def fake_embed(text: str, dims: int = DIMS) -> list[float]:
    """Bag-of-words hashing embedding: cosine similarity ~ word overlap."""
    vec = [0.0] * dims
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        vec[int(hashlib.sha1(tok.encode()).hexdigest(), 16) % dims] += 1.0
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        vec[0], norm = 1.0, 1.0
    return [x / norm for x in vec]


# ---- Gemini-style errors (real SDK exception classes) ---------------------------------------------------
def _api_error(code: int, status: str, message: str, details: Optional[list] = None) -> Exception:
    body: dict[str, Any] = {"code": code, "message": message, "status": status}
    if details:
        body["details"] = details
    return genai_errors.APIError(code, {"error": body})


def rate_limit(retry_after: Any = None) -> Exception:
    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": f"{retry_after}s"}] if retry_after else None
    return _api_error(429, "RESOURCE_EXHAUSTED", "You exceeded your current quota, please retry later.", details)


def daily_quota() -> Exception:
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]
    return _api_error(429, "RESOURCE_EXHAUSTED", "You exceeded your current quota.", details)


def auth_error() -> Exception:
    return _api_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key. (AIzaSySECRETKEY123)",
                      [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}])


def permission_denied() -> Exception:
    return _api_error(403, "PERMISSION_DENIED", "Your API key was reported as leaked AIzaSySECRETKEY123.")


def server_error() -> Exception:
    return _api_error(500, "INTERNAL", "An internal error has occurred.")


def overloaded() -> Exception:
    return _api_error(503, "UNAVAILABLE", "The model is overloaded. Please try again later.")


def bad_request() -> Exception:
    return _api_error(400, "INVALID_ARGUMENT", "Request contains an invalid argument.")


def not_found() -> Exception:
    return _api_error(404, "NOT_FOUND", "models/not-a-model is not found for API version v1beta.")


try:  # the real SDK raises exceptions from its own HTTP library (httpx2) when it is installed
    import httpx2 as _http
except ImportError:  # pragma: no cover
    _http = httpx


def connection_error() -> Exception:
    return _http.ConnectError("connection refused")


def timeout_error() -> Exception:
    return _http.ReadTimeout("read timed out")


class FakeEmbeddings:
    """Mimics ``client.models.embed_content`` (one embedding per input string, in order)."""

    def __init__(self, dims: int = DIMS, errors: Optional[list] = None,
                 fail_when: Optional[Callable[[list], Optional[Exception]]] = None) -> None:
        self.dims = dims
        self.errors = list(errors or [])
        self.fail_when = fail_when
        self.calls: list[dict] = []
        self.truncate_response = False

    def embed_content(self, *, model, contents, config=None):
        texts = [contents] if isinstance(contents, str) else list(contents)
        dimensions = getattr(config, "output_dimensionality", None)
        self.calls.append({"model": model, "input": texts, "dimensions": dimensions,
                           "task_type": getattr(config, "task_type", None)})
        if self.errors:
            err = self.errors.pop(0)
            if err is not None:
                raise err
        if self.fail_when:
            err = self.fail_when(texts)
            if err is not None:
                raise err
        dims = dimensions or self.dims
        embeddings = [SimpleNamespace(values=fake_embed(t, dims)) for t in texts]
        if self.truncate_response:
            embeddings = embeddings[:-1]
        return SimpleNamespace(embeddings=embeddings)


class FakeGeminiClient:
    """Stands in for ``genai.Client`` (embeddings part)."""

    def __init__(self, **kwargs) -> None:
        self.embeddings = FakeEmbeddings(**kwargs)
        self.models = SimpleNamespace(embed_content=self.embeddings.embed_content)

    @property
    def calls(self) -> list[dict]:
        return self.embeddings.calls

    @property
    def embedded_texts(self) -> int:
        return sum(len(c["input"]) for c in self.embeddings.calls)
