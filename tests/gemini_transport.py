"""A stand-in for the Gemini REST API, so the REAL google-genai SDK can be exercised without network or key.

It speaks the wire format the SDK produces/parses (``batchEmbedContents``, ``generateContent``, Google's error
JSON with ``RetryInfo``/``QuotaFailure`` details) and checks the ``x-goog-api-key`` header like Google does. Embeddings
come from a bag-of-words hash and answers from the extractive grounded stand-in model; both are test doubles,
not the real models. What this proves: our request fields, response parsing and error handling are compatible with
the real SDK. What it cannot prove: real service behaviour, quotas, model names that exist today.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Optional

import httpx

from app.providers.gemini import make_client
from tests.fakes import fake_embed

API_KEY = "AIzaSy-test-0123456789"  # same value as the key in tests/conftest.py


def google_error(code: int, status: str, message: str, details: Optional[list] = None) -> tuple[int, dict]:
    body: dict[str, Any] = {"code": code, "message": message, "status": status}
    if details:
        body["details"] = details
    return code, {"error": body}


RETRY_INFO = lambda seconds: {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": f"{seconds}s"}  # noqa: E731
DAILY_QUOTA = {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
               "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}


class GeminiStandIn:
    """``httpx`` transport handler; records every request and can inject failures first."""

    def __init__(self, reply: Callable[[str, str], str] = lambda system, user: "A short answer [1].", *, finish_reason: str = "STOP",
                 block_reason: Optional[str] = None, thought_text: Optional[str] = None) -> None:
        self.reply, self.finish_reason, self.block_reason, self.thought_text = reply, finish_reason, block_reason, thought_text
        self.requests: list[dict[str, Any]] = []
        self.failures: list[tuple[int, dict]] = []  # consumed one per request, in order
        self.failures_for: dict[str, list[tuple[int, dict]]] = {}  # per endpoint suffix, e.g. ":generateContent"

    # -- helpers for assertions -------------------------------------------------------------------------
    def calls(self, kind: str) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["path"].endswith(kind)]

    # -- transport ----------------------------------------------------------------------------------------
    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        record = {"path": request.url.path, "key": request.headers.get("x-goog-api-key"), "body": body}
        self.requests.append(record)
        if record["key"] != API_KEY:
            return self._error(*google_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.",
                                             [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]))
        path = request.url.path
        for suffix, queue in self.failures_for.items():
            if path.endswith(suffix) and queue:
                return self._error(*queue.pop(0))
        if self.failures:
            return self._error(*self.failures.pop(0))
        if path.endswith(":batchEmbedContents"):
            reqs = body["requests"]
            return httpx.Response(200, json={"embeddings": [
                {"values": fake_embed(r["content"]["parts"][0]["text"], r.get("outputDimensionality") or 3072)} for r in reqs]})
        if path.endswith(":generateContent"):
            return httpx.Response(200, json=self._generation(body))
        return self._error(*google_error(404, "NOT_FOUND", f"unknown method {path}"))

    @staticmethod
    def _error(code: int, body: dict) -> httpx.Response:
        return httpx.Response(code, json=body)

    def _generation(self, body: dict) -> dict:
        if self.block_reason:
            return {"promptFeedback": {"blockReason": self.block_reason}, "usageMetadata": {"promptTokenCount": 5}}
        system = body.get("systemInstruction", {}).get("parts", [{}])[0].get("text", "")
        user = body["contents"][0]["parts"][0]["text"]
        parts = []
        if self.thought_text:
            parts.append({"text": self.thought_text, "thought": True})
        parts.append({"text": self.reply(system, user)})
        return {
            "candidates": [{"content": {"parts": parts, "role": "model"}, "finishReason": self.finish_reason, "index": 0}],
            "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 30, "totalTokenCount": 150},
            "modelVersion": "gemini-3.1-flash-lite",
        }


def standin_client(standin: GeminiStandIn, api_key: str = API_KEY):
    """A real ``genai.Client`` whose HTTP traffic goes to ``standin``."""
    return make_client(api_key, httpx_client=httpx.Client(transport=httpx.MockTransport(standin)))
