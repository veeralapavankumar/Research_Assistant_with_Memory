"""Shared fixtures. Tests never touch real API keys or a real .env file."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import create_app

FAKE_GEMINI = "AIzaSy-test-0123456789"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key=FAKE_GEMINI,
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings))
