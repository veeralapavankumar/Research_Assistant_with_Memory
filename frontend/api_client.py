"""HTTP client for the FastAPI backend (the only way the UI talks to it).

The UI never imports backend modules; every business operation is an API call.
All failures surface as :class:`BackendError` with a user-presentable message.
"""
from __future__ import annotations

from typing import Any, Optional

import httpx


class BackendError(Exception):
    """A backend call failed (network problem or an error response)."""

    def __init__(self, message: str, *, status_code: Optional[int] = None, code: str = "backend_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class BackendClient:
    """Thin typed wrapper over the REST API (``/api/v1``)."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = 30.0,
        ingest_timeout: float = 180.0,
        ask_timeout: float = 120.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._ingest_timeout = ingest_timeout
        self._ask_timeout = ask_timeout
        # trust_env=False: never route calls to the local backend through env proxies.
        self._client = client or httpx.Client(base_url=self._base_url, trust_env=False)

    @property
    def base_url(self) -> str:
        return self._base_url

    # -- plumbing -----------------------------------------------------------
    def _request(self, method: str, path: str, *, json: Any = None, timeout: Optional[float] = None) -> httpx.Response:
        try:
            response = self._client.request(method, path, json=json, timeout=timeout or self._timeout)
        except httpx.ConnectError:
            raise BackendError(
                f"Cannot reach the backend at {self._base_url}. Start it with: "
                "uvicorn app.main:create_app --factory --port 8000", code="backend_unreachable") from None
        except httpx.TimeoutException:
            raise BackendError("The backend took too long to respond. Please try again.", code="timeout") from None
        except httpx.HTTPError:
            raise BackendError("The connection to the backend failed.", code="network_error") from None
        if response.status_code >= 400:
            message, code = f"The backend returned HTTP {response.status_code}.", "http_error"
            try:
                error = response.json()["error"]
                message, code = str(error["message"]), str(error.get("code", code))
            except (ValueError, KeyError, TypeError):
                pass
            raise BackendError(message, status_code=response.status_code, code=code)
        return response

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._request(method, path, **kwargs)
        try:
            return response.json()
        except ValueError:
            raise BackendError("The backend returned an unreadable response.", code="bad_response") from None

    # -- endpoints ----------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return self._json("GET", "/health")

    def knowledge_base(self) -> dict[str, Any]:
        return self._json("GET", "/api/v1/documents")

    def ingest_urls(self, urls: list[str], *, force: bool = False) -> dict[str, Any]:
        return self._json("POST", "/api/v1/ingestion/urls", json={"urls": urls, "force": force}, timeout=self._ingest_timeout)

    def ask(self, question: str, *, session_id: Optional[str] = None, source_urls: Optional[list[str]] = None,
            top_k: Optional[int] = None) -> dict[str, Any]:
        body: dict[str, Any] = {"question": question}
        if session_id:
            body["session_id"] = session_id
        if source_urls:
            body["source_urls"] = source_urls
        if top_k:
            body["top_k"] = top_k
        return self._json("POST", "/api/v1/qa/ask", json=body, timeout=self._ask_timeout)

    def create_session(self, title: Optional[str] = None) -> dict[str, Any]:
        return self._json("POST", "/api/v1/sessions", json={"title": title} if title else {})

    def list_sessions(self) -> list[dict[str, Any]]:
        return self._json("GET", "/api/v1/sessions")

    def get_session(self, session_id: str) -> dict[str, Any]:
        return self._json("GET", f"/api/v1/sessions/{session_id}")

    def export_pdf(self, session_id: str) -> bytes:
        return self._request("GET", f"/api/v1/sessions/{session_id}/export.pdf").content
