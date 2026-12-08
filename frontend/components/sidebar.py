"""Sidebar: app info, URL ingestion, ingestion status, sources, conversations."""
from __future__ import annotations

import streamlit as st

from frontend import state
from frontend.api_client import BackendClient, BackendError
from frontend.rendering import escape_markdown, format_date, host_of, parse_urls, safe_link, status_label, truncate

MAX_URLS_PER_RUN = 20


def render(client: BackendClient) -> None:
    with st.sidebar:
        st.markdown('<div class="sidebar-title">\U0001f4da Research Assistant</div>'
                    '<div class="sidebar-desc">Ask questions across the web pages you add. Answers are grounded '
                    'in your sources and cited with their original URLs.</div>', unsafe_allow_html=True)
        _ingestion_form(client)
        _ingestion_status()
        st.divider()
        _sources()
        st.divider()
        _conversations(client)


# -- ingestion ----------------------------------------------------------------
def _ingestion_form(client: BackendClient) -> None:
    st.subheader("Add sources")
    with st.form("ingest_form", border=False):
        text = st.text_area("Web page URLs", key="url_input", height=110,
                            placeholder="https://example.com/article\nhttps://example.org/docs",
                            help="One URL per line (commas and spaces also work). You can add more at any time.")
        force = st.checkbox("Re-ingest even if unchanged", key="force_reingest")
        submitted = st.form_submit_button("Add to knowledge base", type="primary", use_container_width=True)
    if submitted:
        urls = parse_urls(text)
        if not urls:
            st.warning("Enter at least one URL.")
        elif len(urls) > MAX_URLS_PER_RUN:
            st.warning(f"Please add at most {MAX_URLS_PER_RUN} URLs at a time ({len(urls)} entered).")
        else:
            _run_ingestion(client, urls, force)


def _run_ingestion(client: BackendClient, urls: list[str], force: bool) -> None:
    """Ingest one URL per request so the progress bar reflects real progress."""
    progress = st.progress(0.0, text="Starting\u2026")
    log: list[dict] = []
    for i, url in enumerate(urls):
        progress.progress(i / len(urls), text=f"Ingesting {i + 1} of {len(urls)}: {host_of(url)}")
        try:
            result = client.ingest_urls([url], force=force)["results"][0]
        except BackendError as exc:
            result = {"requested_url": url, "status": "failed", "error_message": exc.message}
        log.append(result)
    progress.progress(1.0, text="Done")
    st.session_state.ingest_log = log
    ok = sum(r["status"] in ("new", "updated", "unchanged") for r in log)
    failed = sum(r["status"] == "failed" for r in log)
    state.notify("success" if not failed else "warning", f"{ok} of {len(log)} URL(s) ready" + (f", {failed} failed." if failed else "."))
    state.refresh_kb(client)
    st.rerun()


def _ingestion_status() -> None:
    log = st.session_state.ingest_log
    if not log:
        return
    with st.expander(f"Ingestion status ({len(log)})", expanded=True):
        for r in log:
            icon, label = status_label(r.get("status", ""))
            title = r.get("source_title") or host_of(r.get("requested_url", ""))
            line = f"{icon} **{safe_link(truncate(title, 60), r.get('source_url') or r.get('requested_url', ''))}** \u2014 {label}"
            if r.get("chunk_count") and r["status"] in ("new", "updated"):
                line += f" ({r['chunk_count']} passages)"
            st.markdown(line)
            if r.get("status") == "failed" and r.get("error_message"):
                st.caption(f"{truncate(r.get('requested_url', ''), 60)}: {r['error_message']}")


# -- sources ------------------------------------------------------------------
def _sources() -> None:
    kb = st.session_state.kb
    docs = (kb or {}).get("documents", [])
    st.subheader(f"Sources ({len(docs)})")
    if not docs:
        st.caption("No sources yet. Add a URL above to build your knowledge base.")
        return
    with st.container(height=min(60 + 62 * len(docs), 320)):
        for d in docs:
            st.markdown(safe_link(truncate(d["source_title"], 60), d["source_url"]))
            st.caption(f"{d['chunk_count']} passages \u00b7 {format_date(d['ingested_at'])} \u00b7 "
                       f"{escape_markdown(host_of(d['source_url']))}")
    st.multiselect("Limit answers to specific sources (optional)", options=[d["source_url"] for d in docs],
                   key="scope", format_func=lambda u: truncate(next((d["source_title"] for d in docs if d["source_url"] == u), u), 45),
                   help="Leave empty to search all sources.")


# -- conversations ------------------------------------------------------------
def _conversations(client: BackendClient) -> None:
    st.subheader("Conversations")
    if st.button("\uff0b New conversation", key="new_conv", use_container_width=True):
        state.new_conversation()
        st.rerun()
    sessions = st.session_state.sessions or []
    if not sessions:
        st.caption("Your saved conversations will appear here.")
    for s in sessions:
        current = s["id"] == st.session_state.session_id
        label = truncate(s["title"], 38)
        if st.button(label, key=f"sess_{s['id']}", use_container_width=True, type="primary" if current else "secondary",
                     help=f"{format_date(s['updated_at'])} \u00b7 {s['message_count'] // 2} question(s)"):
            if not current:
                state.open_session(client, s["id"])
            st.rerun()
