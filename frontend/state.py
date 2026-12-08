"""Session-state helpers. All backend reads go through these functions so the
UI always mirrors what the backend has persisted."""
from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.api_client import BackendClient, BackendError

DEFAULTS: dict[str, Any] = {
    "session_id": None,      # id of the open conversation (None = a new, unsaved one)
    "messages": [],          # persisted messages of the open conversation
    "kb": None,              # knowledge-base status from the backend
    "health": None,
    "sessions": None,        # conversation list
    "backend_error": None,   # message shown when the backend cannot be reached
    "ingest_log": [],        # per-URL results of the last ingestion run
    "notice": None,          # one-shot (level, text) shown on the next render
    "pdf_cache": None,
}


def init_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = list(value) if isinstance(value, list) else value


def notify(level: str, text: str) -> None:
    st.session_state.notice = (level, text)


def refresh_kb(client: BackendClient) -> None:
    """Reload health + knowledge-base status."""
    try:
        st.session_state.kb = client.knowledge_base()
        st.session_state.health = client.health()
        st.session_state.backend_error = None
    except BackendError as exc:
        st.session_state.backend_error = exc.message
        st.session_state.health = None


def refresh_sessions(client: BackendClient) -> None:
    try:
        sessions = client.list_sessions()
        st.session_state.sessions = [s for s in sessions if s.get("message_count", 0) > 0]
    except BackendError as exc:
        st.session_state.sessions = st.session_state.sessions or []
        st.session_state.backend_error = exc.message


def ensure_loaded(client: BackendClient) -> None:
    if st.session_state.kb is None and st.session_state.backend_error is None:
        refresh_kb(client)
    if st.session_state.sessions is None:
        refresh_sessions(client)


def new_conversation() -> None:
    st.session_state.session_id = None
    st.session_state.messages = []
    st.session_state.pdf_cache = None


def open_session(client: BackendClient, session_id: str) -> bool:
    """Load a saved conversation. Returns False (and sets a notice) on failure."""
    try:
        detail = client.get_session(session_id)
    except BackendError as exc:
        notify("error", exc.message)
        refresh_sessions(client)
        return False
    st.session_state.session_id = detail["id"]
    st.session_state.messages = detail["messages"]
    st.session_state.pdf_cache = None
    return True


def reload_current(client: BackendClient) -> None:
    """Re-read the open conversation from the backend (the persisted truth)."""
    if st.session_state.session_id:
        open_session(client, st.session_state.session_id)
