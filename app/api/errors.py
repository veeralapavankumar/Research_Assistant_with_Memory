"""Error-handling conventions.

Every error leaves the API as ``{"error": {"code", "message", "details"?}}``.
Domain code raises :class:`AppError` subclasses; unexpected exceptions are
logged server-side and returned as a generic 500 (no internal details leak).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.embeddings.embedding_service import EmbeddingError
from app.llm.base import LLMError
from app.services.session_service import SessionNotFoundError, SessionStoreError
from app.vectorstore.chroma_client import VectorStoreError

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for expected, client-presentable errors."""

    status_code: int = 400
    code: str = "app_error"

    def __init__(self, message: str, details: Optional[Any] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class InvalidRequestError(AppError):
    status_code = 422
    code = "invalid_request"


class ExternalServiceError(AppError):
    """An upstream dependency (Gemini, network) failed."""

    status_code = 502
    code = "external_service_error"


def _body(code: str, message: str, details: Optional[Any] = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return {"error": error}


def register_exception_handlers(app: FastAPI) -> None:
    """Attach the consistent error handlers to ``app``."""

    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(_body(exc.code, exc.message, exc.details), status_code=exc.status_code)

    # Domain errors raised by services (kept free of HTTP concerns) -> HTTP status.
    domain = [
        (EmbeddingError, 502), (LLMError, 502), (VectorStoreError, 503),
        (SessionNotFoundError, 404), (SessionStoreError, 503),
    ]
    for exc_type, status in domain:
        def _make(status: int):  # bind status per handler
            async def handler(_: Request, exc: Exception) -> JSONResponse:
                code = getattr(exc, "code", "error")
                return JSONResponse(_body(code, getattr(exc, "message", "Request failed.")), status_code=status)
            return handler
        app.add_exception_handler(exc_type, _make(status))

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(_body("http_error", str(exc.detail)), status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"loc": list(e.get("loc", [])), "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in exc.errors()
        ]
        return JSONResponse(
            _body("validation_error", "Request validation failed.", details), status_code=422
        )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", type(exc).__name__)
        return JSONResponse(
            _body("internal_error", "An internal error occurred."), status_code=500
        )
