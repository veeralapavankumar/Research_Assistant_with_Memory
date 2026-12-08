"""Research Assistant With Memory: Streamlit UI.

Run (backend must be running first)::

    streamlit run frontend/app.py

The UI is a thin client: every operation is an HTTP call to the FastAPI backend.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `frontend` importable

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Research Assistant With Memory", page_icon="\U0001f4da", layout="wide")

from frontend import state  # noqa: E402
from frontend.client_factory import get_client  # noqa: E402
from frontend.components import chat, header, sidebar, styles  # noqa: E402


def main() -> None:
    styles.inject()
    state.init_state()
    client = get_client()
    state.ensure_loaded(client)
    sidebar.render(client)
    header.render(client)
    chat.render(client)


main()
