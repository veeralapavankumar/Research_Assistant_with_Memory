"""Ingestion error hierarchy.

Deliberately independent of the API layer: each error carries a stable
machine-readable ``code`` and a *safe* message (never internal IPs, stack
traces or secrets). The API layer maps these to responses later.
"""
from __future__ import annotations


class IngestionError(Exception):
    """Base class for expected, per-URL ingestion failures."""

    code: str = "ingestion_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidURLError(IngestionError):
    code = "invalid_url"


class UnsafeURLError(IngestionError):
    """URL targets a non-public/internal destination or a disallowed port."""

    code = "unsafe_url"


class FetchTimeoutError(IngestionError):
    code = "timeout"


class NetworkError(IngestionError):
    """DNS, connection or TLS failure."""

    code = "network_error"


class HTTPStatusError(IngestionError):
    code = "http_error"

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class RedirectError(IngestionError):
    code = "redirect_error"


class ResponseTooLargeError(IngestionError):
    code = "response_too_large"


class UnsupportedContentError(IngestionError):
    code = "unsupported_content"


class EmptyContentError(IngestionError):
    code = "empty_content"


class ParsingError(IngestionError):
    code = "parsing_error"
