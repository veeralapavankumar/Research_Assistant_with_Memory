"""Builds the backend client. Only ``BACKEND_URL`` is read (never API keys)."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values

from frontend.api_client import BackendClient

DEFAULT_BACKEND_URL = "http://localhost:8000"


def backend_url() -> str:
    """``BACKEND_URL`` from the environment, else from ``.env`` (that one key only), else the default."""
    value = os.environ.get("BACKEND_URL")
    if not value:
        env_file = Path(__file__).resolve().parent.parent / ".env"
        value = dotenv_values(env_file).get("BACKEND_URL") if env_file.is_file() else None
    return (value or DEFAULT_BACKEND_URL).strip()


@st.cache_resource
def get_client() -> BackendClient:
    """One shared client per Streamlit server process."""
    return BackendClient(backend_url())
