"""Header: title, knowledge-base status and the PDF export button."""
from __future__ import annotations

import re

import streamlit as st

from frontend import state
from frontend.api_client import BackendClient, BackendError


def render(client: BackendClient) -> None:
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    with left:
        st.markdown('<p class="app-title">Research Assistant With Memory</p>'
                    '<p class="app-subtitle">Grounded answers from your own sources, with citations.</p>',
                    unsafe_allow_html=True)
    with right:
        _export_button(client)
    _notice()
    _status(client)


def _notice() -> None:
    note = st.session_state.notice
    if note:
        level, text = note
        getattr(st, level, st.info)(text)
        st.session_state.notice = None


def _status(client: BackendClient) -> None:
    error = st.session_state.backend_error
    if error:
        st.error(f"Backend unavailable: {error}")
        if st.button("Retry connection", key="retry_backend"):
            st.session_state.backend_error = None
            state.refresh_kb(client)
            state.refresh_sessions(client)
            st.rerun()
        return
    kb = st.session_state.kb or {}
    health = (st.session_state.health or {}).get("status", "unknown")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Backend", "Online" if health == "ok" else health.capitalize())
    c2.metric("Sources", kb.get("document_count", 0))
    c3.metric("Passages", kb.get("chunk_count", 0))
    c4.metric("Embedding model", kb.get("embedding_model", "\u2014"))
    if health == "degraded":
        st.warning("The backend reports a degraded state (check its storage or API-key configuration).")


def _pdf_bytes(client: BackendClient, session_id: str, n_messages: int):  # type: ignore[no-untyped-def]
    """Fetch (and cache per session + message count) the PDF of the open conversation."""
    cache = st.session_state.pdf_cache
    if cache and cache["key"] == (session_id, n_messages):
        return cache["data"]
    data = client.export_pdf(session_id)
    st.session_state.pdf_cache = {"key": (session_id, n_messages), "data": data}
    return data


def _export_button(client: BackendClient) -> None:
    session_id, messages = st.session_state.session_id, st.session_state.messages
    if not session_id or not messages:
        st.download_button("\u2b07 Export PDF", data=b"", file_name="conversation.pdf", mime="application/pdf",
                           disabled=True, key="export_pdf_disabled", use_container_width=True,
                           help="Ask a question first; then download the whole conversation.")
        return
    try:
        data = _pdf_bytes(client, session_id, len(messages))
    except BackendError as exc:
        st.download_button("\u2b07 Export PDF", data=b"", file_name="conversation.pdf", disabled=True,
                           key="export_pdf_error", use_container_width=True, help=exc.message)
        return
    title = next((s["title"] for s in (st.session_state.sessions or []) if s["id"] == session_id), "conversation")
    slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()[:40] or "conversation"
    st.download_button("\u2b07 Export PDF", data=data, file_name=f"{slug}.pdf", mime="application/pdf",
                       key="export_pdf", use_container_width=True, on_click="ignore",
                       help="Download the complete conversation, including sources.")
