"""Drives the real Streamlit script (headless AppTest) against the real FastAPI backend.
Only embeddings, the LLM and web fetching are faked."""
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import frontend.client_factory as client_factory
from frontend.api_client import BackendClient
from tests.api_env import ApiEnv
from tests.fakes_llm import FakeLLM

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "frontend" / "app.py")
A, B = "https://a.com/eiffel", "https://c.com/bees"
NOT_FOUND = "Not found in the provided sources."


class UI:
    def __init__(self, env: ApiEnv, monkeypatch):
        self.env, self.monkeypatch = env, monkeypatch
        self.backend = BackendClient(client=env.client)
        monkeypatch.setattr(client_factory, "get_client", lambda: self.backend)
        self.at = self.open()

    def open(self) -> AppTest:  # a fresh browser session
        return AppTest.from_file(APP, default_timeout=60).run()

    def add_urls(self, text: str, at=None):
        at = at or self.at
        at.sidebar.text_area(key="url_input").input(text)
        [b for b in at.sidebar.button if b.label == "Add to knowledge base"][0].click().run()
        return at

    def ask(self, question: str, at=None):
        at = at or self.at
        at.chat_input[0].set_value(question).run()
        return at

    @staticmethod
    def texts(at) -> str:
        # element queries on `at` already cover the whole page, sidebar included
        groups = (at.markdown, at.info, at.error, at.warning, at.success, at.caption)
        return "\n".join(e.value for group in groups for e in group)

    def chat(self, at=None):
        return [(m.name, "\n".join(x.value for x in [*m.markdown, *m.info])) for m in (at or self.at).chat_message]


@pytest.fixture
def ui(tmp_path, settings, monkeypatch):
    return UI(ApiEnv(tmp_path, settings), monkeypatch)


# ---- layout & first run ---------------------------------------------------------------
def test_first_run_layout_and_empty_state(ui):
    at = ui.at
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Backend"] == "Online" and labels["Sources"] == "0" and labels["Passages"] == "0"
    assert at.chat_input[0].disabled and "Add a source" in at.chat_input[0].placeholder
    assert any(b.label == "Add to knowledge base" for b in at.sidebar.button)
    assert any(b.label.endswith("New conversation") for b in at.sidebar.button)
    text = ui.texts(at)
    assert "Research Assistant With Memory" in text and "Welcome." in text and "No sources yet" in text
    assert "Your saved conversations will appear here" in text
    export = at.get("download_button")[0].proto
    assert export.disabled and "Export PDF" in export.label


# ---- ingestion ----------------------------------------------------------------------------
def test_ingest_multiple_urls_shows_progress_results_titles_and_failures(ui):
    at = ui.add_urls(f"{A}\n{B}, https://missing.example/x\nftp://files.example/x\n{A}")  # duplicate in input
    assert not at.exception
    text = ui.texts(at)
    assert "\u2705 **[Eiffel Tower](https://a.com/eiffel)** \u2014 Added (3 passages)" in text
    assert "\u2705 **[Bee Facts](https://c.com/bees)** \u2014 Added" in text
    assert text.count("Eiffel Tower](https://a.com/eiffel)** \u2014 Added") == 1  # duplicate collapsed
    assert "\u274c" in text and "Server returned HTTP 404." in text and "Only http and https URLs are supported." in text
    assert "2 of 4 URL(s) ready, 2 failed." in "\n".join(w.value for w in at.warning)
    labels = {m.label: m.value for m in at.metric}
    assert labels["Sources"] == "2" and labels["Passages"] == "6"
    assert not at.chat_input[0].disabled
    assert "Ingestion status (4)" in [e.label for e in at.sidebar.expander]


def test_add_more_urls_later_keeps_earlier_ones_and_flags_unchanged(ui):
    ui.add_urls(A)
    at = ui.add_urls(f"{A}\n{B}")
    text = ui.texts(at)
    assert "Already up to date" in text and "Added (3 passages)" in text
    assert {m.label: m.value for m in at.metric}["Sources"] == "2"
    at.sidebar.checkbox(key="force_reingest").check()
    at.sidebar.text_area(key="url_input").input(A)
    [b for b in at.sidebar.button if b.label == "Add to knowledge base"][0].click().run()
    assert "Updated" in ui.texts(at)


def test_input_validation_messages(ui):
    at = ui.add_urls("   ")
    assert "Enter at least one URL." in [w.value for w in at.warning]
    at = ui.add_urls("\n".join(f"https://site{i}.example/p" for i in range(25)))
    assert any("at most 20 URLs" in w.value for w in at.warning)
    assert {m.label: m.value for m in at.metric}["Sources"] == "0"


# ---- chat ---------------------------------------------------------------------------------------
def test_supported_question_shows_cited_answer_with_clickable_sources(ui):
    ui.add_urls(f"{A}\n{B}")
    at = ui.ask("How tall is the Eiffel Tower?")
    assert not at.exception
    (r1, user), (r2, assistant) = ui.chat(at)
    assert (r1, r2) == ("user", "assistant") and user == "How tall is the Eiffel Tower?"
    assert "330 metres" in assistant and "[1]" in assistant
    page = ui.texts(at)
    assert "**[1]** [Eiffel Tower](https://a.com/eiffel) \u2014 [https://a.com/eiffel](https://a.com/eiffel)" in page
    assert any(e.label.startswith("Retrieval details") for m in at.chat_message for e in m.expander)
    assert ("How tall is the Eiffel Tower?" in [b.label for b in at.sidebar.button])  # conversation saved
    assert not at.get("download_button")[0].proto.disabled
    assert at.session_state["pdf_cache"]["data"].startswith(b"%PDF")


def test_unsupported_question_shows_not_found_without_sources(ui):
    ui.add_urls(A)
    at = ui.ask("quantum chromodynamics lattice gauge theory")
    (_, _), (_, answer) = ui.chat(at)
    assert NOT_FOUND in answer and "**Sources**" not in ui.texts(at)


def test_loading_indicator_is_used_while_waiting(ui):
    src = (ROOT / "frontend" / "components" / "chat.py").read_text()
    assert "st.spinner(SPINNER_TEXT)" in src and "Searching your sources" in src


def test_scope_filter_limits_retrieval_to_selected_source(ui):
    ui.add_urls(f"{A}\n{B}")
    ui.at.sidebar.multiselect(key="scope").select(B).run()
    at = ui.ask("Eiffel Tower honey bees")
    detail = ui.backend.get_session(at.session_state["session_id"])
    chunks = detail["messages"][1]["payload"]["retrieval"]["chunks"]
    assert chunks and {c["source_url"] for c in chunks} == {B}


# ---- sessions -------------------------------------------------------------------------------------
def test_new_conversation_restore_and_history_across_restart(ui):
    ui.add_urls(f"{A}\n{B}")
    ui.ask("How tall is the Eiffel Tower?")
    first_id = ui.at.session_state["session_id"]
    ui.ask("What do honey bees use to communicate?")
    assert len(ui.chat()) == 4

    [b for b in ui.at.sidebar.button if b.label.endswith("New conversation")][0].click().run()
    assert ui.chat() == [] and ui.at.session_state["session_id"] is None
    assert "Welcome" not in ui.texts(ui.at) or "Ask anything" in ui.texts(ui.at)
    ui.ask("Who designed the Eiffel Tower?")
    second_id = ui.at.session_state["session_id"]
    assert second_id != first_id and len(ui.chat()) == 2
    assert {b.key for b in ui.at.sidebar.button if b.key and b.key.startswith("sess_")} == {f"sess_{first_id}", f"sess_{second_id}"}

    ui.at.sidebar.button(key=f"sess_{first_id}").click().run()  # restore the first conversation
    chat = ui.chat()
    assert len(chat) == 4 and chat[0][1] == "How tall is the Eiffel Tower?" and "waggle dance" in chat[3][1]

    ui.env.boot()  # restart the backend over the same files, open a brand-new browser session
    ui.backend = BackendClient(client=ui.env.client)
    fresh = ui.open()
    assert {m.label: m.value for m in fresh.metric}["Sources"] == "2"  # knowledge base persisted
    assert len([b for b in fresh.sidebar.button if b.key and b.key.startswith("sess_")]) == 2  # history persisted
    fresh.sidebar.button(key=f"sess_{first_id}").click().run()
    assert len(ui.chat(fresh)) == 4 and "waggle dance" in ui.chat(fresh)[3][1]


def test_continuing_a_restored_conversation_appends_to_it(ui):
    ui.add_urls(A)
    ui.ask("How tall is the Eiffel Tower?")
    sid = ui.at.session_state["session_id"]
    fresh = ui.open()
    fresh.sidebar.button(key=f"sess_{sid}").click().run()
    ui.ask("Who designed the Eiffel Tower?", at=fresh)
    assert len(ui.backend.get_session(sid)["messages"]) == 4 and len(ui.chat(fresh)) == 4


# ---- errors ---------------------------------------------------------------------------------------------
def test_llm_failure_shows_error_and_saves_nothing(tmp_path, settings, monkeypatch):
    from app.llm.base import LLMError
    ui = UI(ApiEnv(tmp_path, settings, llm=FakeLLM(error=LLMError("The language model is unavailable (rate limit or temporary failure); try again later.", retryable=True))), monkeypatch)
    ui.add_urls(A)
    at = ui.ask("How tall is the Eiffel Tower?")
    assert not at.exception
    assert any("language model is unavailable" in e.value for e in at.error)
    assert ui.backend.list_sessions()[0]["message_count"] == 0  # question not persisted
    assert [b for b in at.sidebar.button if b.key and b.key.startswith("sess_")] == []  # empty chats are not listed


def test_unreachable_backend_shows_clear_error_and_disables_chat(settings, monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused")
    dead = BackendClient("http://localhost:8000", client=httpx.Client(base_url="http://localhost:8000", transport=httpx.MockTransport(refuse)))
    monkeypatch.setattr(client_factory, "get_client", lambda: dead)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Cannot reach the backend at http://localhost:8000" in e.value for e in at.error)
    assert at.chat_input[0].disabled and any(b.label == "Retry connection" for b in at.button)


def test_expired_session_id_recovers(ui):
    ui.add_urls(A)
    ui.at.session_state["session_id"] = "gone"
    at = ui.ask("How tall is the Eiffel Tower?")
    assert any("Conversation not found" in e.value for e in at.error) and at.session_state["session_id"] is None


# ---- security -------------------------------------------------------------------------------------------------
def test_malicious_model_markdown_is_neutralised_in_the_ui(tmp_path, settings, monkeypatch):
    evil = ("![t](https://evil.example/t.png?q=secret) The tower is 330 metres tall [1]. "
            "See [click here](https://evil.example/phish) and https://evil.example/x for $5 more.")
    ui = UI(ApiEnv(tmp_path, settings, llm=FakeLLM(evil)), monkeypatch)
    ui.add_urls(A)
    at = ui.ask("How tall is the Eiffel Tower?")
    (_, _), (_, answer) = ui.chat(at)
    assert "evil.example" not in answer and "![" not in answer
    assert "click here" in answer and "\\$5" in answer
    assert "evil.example" not in ui.texts(at)  # nowhere on the page, including verification notes
    notes = [e.label for m in at.chat_message for e in m.expander if e.label.startswith("Verification notes")]
    assert notes and "evil.example" not in "".join(t.value for t in at.text)


def test_no_secrets_in_ui_and_no_backend_imports():
    ui_files = list((ROOT / "frontend").rglob("*.py"))
    blob = "\n".join(f.read_text() for f in ui_files)
    assert "from app" not in blob and "import app" not in blob
    assert "GEMINI" not in blob and "api_key" not in blob.lower() and "genai" not in blob
    html_users = sorted(f.name for f in ui_files if "unsafe_allow_html" in f.read_text())
    assert html_users == ["header.py", "sidebar.py", "styles.py"]  # static markup only


def test_page_never_shows_secrets(ui):
    ui.add_urls(A)
    ui.ask("How tall is the Eiffel Tower?")
    page = ui.texts(ui.at)
    assert "AIzaSy" not in page and "api_key" not in page.lower()
