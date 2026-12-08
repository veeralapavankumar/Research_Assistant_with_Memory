"""Health-check endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.schemas import HealthResponse
from app.config.settings import Settings
from app.config.status import dependency_status, overall_status

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Liveness probe with local dependency status. Never returns secrets."""
    settings: Settings = request.app.state.settings
    deps = dependency_status(settings)
    return HealthResponse(
        status=overall_status(deps),
        app_name=settings.app_name,
        version=settings.app_version,
        dependencies=deps,
        config=settings.public_summary(),
    )
