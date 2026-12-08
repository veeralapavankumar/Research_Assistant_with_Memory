"""Static CSS only (never interpolates user, model or webpage content)."""
import streamlit as st

_CSS = """
<style>
.block-container { padding-top: 2.2rem; max-width: 1100px; }
.app-title { font-size: 1.7rem; font-weight: 700; margin: 0; letter-spacing: -0.01em; }
.app-subtitle { color: #6b7280; margin: 0 0 0.6rem 0; font-size: 0.95rem; }
section[data-testid="stSidebar"] .sidebar-title { font-size: 1.15rem; font-weight: 700; margin-bottom: 0.1rem; }
section[data-testid="stSidebar"] .sidebar-desc { color: #6b7280; font-size: 0.82rem; margin-bottom: 0.6rem; }
div[data-testid="stChatMessage"] { padding: 0.6rem 0.2rem; }
</style>
"""


def inject() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
