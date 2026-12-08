"""FastAPI application factory.

Run with::

    uvicorn app.main:create_app --factory --reload
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import FastAPI

from app.api.errors import register_exception_handlers
from app.api.routes import chat, health, knowledge
from app.config.logging_config import configure_logging
from app.api.dependencies import Container
from app.config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


def create_app(settings: Optional[Settings] = None, container: Optional[Container] = None) -> FastAPI:
    """Build the FastAPI app. ``settings``/``container`` can be injected (tests).

    The service container (Chroma, SQLite, API clients) is built lazily on the
    first request that needs it, never at import or startup.
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.secret_values())

    app = FastAPI(title=settings.app_name, version=settings.app_version)
    app.state.settings = settings
    app.state.container = container
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(knowledge.router)
    app.include_router(chat.router)

    logger.info("%s v%s initialised", settings.app_name, settings.app_version)
    return app
