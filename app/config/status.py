"""Local dependency/configuration status checks (no network calls, no secrets).

These are deliberately cheap and side-effect free so ``/health`` stays a fast
liveness probe. They report *configuration* readiness; whether Gemini
actually accepts the key is only verified on the first real call.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from app.config.settings import Settings


def _storage_state(path: Path) -> str:
    """Return ``ok``, ``will_be_created`` or ``error`` for a storage directory."""
    if path.is_dir():
        return "ok" if os.access(path, os.W_OK) else "error"
    parent = path.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    return "will_be_created" if parent.is_dir() and os.access(parent, os.W_OK) else "error"


def dependency_status(settings: Settings) -> dict[str, Any]:
    """Booleans/states only; never any secret value."""
    return {
        "gemini_key_configured": bool(settings.gemini_api_key.get_secret_value()),  # [LLM-PROVIDER] [EMBEDDING-PROVIDER]
        "n8n_secret_configured": settings.n8n_webhook_secret is not None,
        "chroma_storage": _storage_state(settings.chroma_persist_directory),
        "sessions_storage": _storage_state(settings.sessions_db_path.parent),
    }


def overall_status(deps: dict[str, Any]) -> str:
    """``ok`` unless a required dependency is unusable (``degraded``)."""
    required_ok = (
        deps["gemini_key_configured"]
        and deps["chroma_storage"] != "error"
        and deps["sessions_storage"] != "error"
    )
    return "ok" if required_ok else "degraded"
