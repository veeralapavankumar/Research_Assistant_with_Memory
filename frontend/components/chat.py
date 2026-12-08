"""Chat panel: history, answers with clickable sources, input and error states."""
from __future__ import annotations

from typing import Any

import streamlit as st

from frontend import state
from frontend.api_client import BackendClient, BackendError
from frontend.rendering import host_of, sanitize_markdown, source_lines, truncate

SPINNER_TEXT = "Searching your sources and drafting a cited answer\u2026"


def render(client: BackendClient) -> None:
    messages = st.session_state.messages
    if not messages:
        _welcome()
    for message in messages:
        _message(message)

    kb = st.session_state.kb
    backend_down = st.session_state.backend_error is not None
    empty_kb = kb is not None and kb.get("document_count", 0) == 0
    placeholder = ("Add a source in the sidebar first" if empty_kb
                   else "Ask a question about your sources\u2026")
    prompt = st.chat_input(placeholder, disabled=empty_kb or backend_down, max_chars=2000)
    if prompt and prompt.strip():
        _ask(client, prompt.strip())


def _welcome() -> None:
    kb = st.session_state.kb or {}
    with st.container(border=True):
        if kb.get("document_count", 0) == 0:
            st.markdown("**Welcome.** Paste one or more web page URLs in the sidebar to build your knowledge base, "
                        "then ask questions here. Everything you add is kept between sessions.")
        else:
            st.markdown("**Ask anything about your sources.** Answers use only what your pages say and cite their "
                        "original URLs. If the sources don't cover a question, you'll be told so.")


def _message(message: dict[str, Any]) -> None:
    role = message["role"]
    with st.chat_message(role):
        if role == "user":
            st.markdown(sanitize_markdown(message["content"]))
            return
        payload = message.get("payload") or {}
        if payload.get("found") is False:
            st.info(f"\U0001f50e {message['content']}")
            _retrieval(payload)
            return
        st.markdown(sanitize_markdown(message["content"]))
        sources = payload.get("sources") or []
        if sources:
            with st.container(border=True):
                st.markdown("**Sources**")
                for line in source_lines(sources):
                    st.markdown(line)
        _notes(payload)
        _retrieval(payload)


def _notes(payload: dict[str, Any]) -> None:
    warnings = payload.get("warnings") or []
    if warnings:
        with st.expander(f"Verification notes ({len(warnings)})"):
            st.caption("Automatic checks flagged these. They are hints to double-check against the sources, not proof of an error.")
            for w in warnings:
                st.text("\u2022 " + str(w))  # plain text: no markdown, no auto-linking of anything quoted from the answer


def _retrieval(payload: dict[str, Any]) -> None:
    info = payload.get("retrieval") or {}
    chunks = info.get("chunks") or []
    if not chunks:
        return
    with st.expander(f"Retrieval details ({info.get('used_chunk_count', 0)} of {info.get('retrieved_count', 0)} passages used)"):
        st.caption("Distance is cosine distance: lower means more similar to the question.")
        rows = [{"Source": truncate(c.get("source_title") or host_of(c["source_url"]), 40),
                 "Passage": c.get("chunk_index", 0) + 1, "Distance": round(float(c["distance"]), 3),
                 "Sent to model": "yes" if c.get("used") else (c.get("skipped_reason") or "no")} for c in chunks]
        st.dataframe(rows, hide_index=True, use_container_width=True)


def _ask(client: BackendClient, question: str) -> None:
    with st.chat_message("user"):
        st.markdown(sanitize_markdown(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner(SPINNER_TEXT):
                session_id = st.session_state.session_id
                if session_id is None:
                    session_id = client.create_session()["id"]
                    st.session_state.session_id = session_id
                client.ask(question, session_id=session_id, source_urls=st.session_state.get("scope") or None)
        except BackendError as exc:
            st.error(f"{exc.message}")
            if exc.code == "session_not_found":
                state.new_conversation()
            return
    state.reload_current(client)
    state.refresh_sessions(client)
    st.rerun()
