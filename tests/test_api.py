import io

import pytest
from pypdf import PdfReader

from app.llm.base import LLMAuthError, LLMError
from app.main import create_app
from app.vectorstore.chroma_client import VectorStoreError
from tests import fakes
from tests.api_env import ApiEnv
from tests.fakes_llm import FakeLLM

A, B = "https://a.com/eiffel", "https://c.com/bees"
NOT_FOUND = "Not found in the provided sources."


@pytest.fixture
def env(tmp_path, settings):
    return ApiEnv(tmp_path, settings)


def ingest(env, urls, **kw):
    return env.client.post("/api/v1/ingestion/urls", json={"urls": urls, **kw})


def test_empty_knowledge_base(env):
    body = env.client.get("/api/v1/documents").json()
    assert body["document_count"] == 0 and body["chunk_count"] == 0 and body["documents"] == []
    assert body["embedding_model"] == env.settings.embedding_model


def test_ingest_multiple_urls_with_partial_failure(env):
    r = ingest(env, [A, B, "https://missing.example/x", "not a url"])
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "partial" and body["successful"] == 2 and body["failed"] == 2
    by_url = {x["requested_url"]: x for x in body["results"]}
    assert by_url[A]["status"] == "new" and by_url[A]["source_title"] == "Eiffel Tower" and by_url[A]["chunk_count"] > 0
    assert by_url["not a url"]["error_code"] == "invalid_url" and by_url["https://missing.example/x"]["error_code"] == "http_error"
    assert "chunks" not in by_url[A]  # internal chunk objects are never serialised
    docs = env.client.get("/api/v1/documents").json()
    assert docs["document_count"] == 2 and {d["source_url"] for d in docs["documents"]} == {A, B}
    assert docs["chunk_count"] == sum(d["chunk_count"] for d in docs["documents"])


def test_reingest_is_unchanged_then_forced_and_new_urls_keep_old(env):
    ingest(env, [A])
    assert ingest(env, [A]).json()["results"][0]["status"] == "unchanged"
    assert ingest(env, [A], force=True).json()["results"][0]["status"] == "updated"
    ingest(env, [B])
    assert env.client.get("/api/v1/documents").json()["document_count"] == 2


def test_ingest_validation(env):
    assert env.client.post("/api/v1/ingestion/urls", json={"urls": []}).status_code == 422
    assert env.client.post("/api/v1/ingestion/urls", json={}).status_code == 422
    too_many = env.client.post("/api/v1/ingestion/urls", json={"urls": [f"https://x{i}.com" for i in range(30)]})
    assert too_many.status_code == 422 and too_many.json()["error"]["code"] == "invalid_request"


def test_ask_supported_and_unsupported_without_session(env):
    ingest(env, [A, B])
    ok = env.client.post("/api/v1/qa/ask", json={"question": "How tall is the Eiffel Tower?"}).json()
    assert ok["found"] and "330 metres" in ok["answer"] and ok["session_id"] is None
    assert ok["sources"][0]["url"] == A and ok["formatted_answer"].endswith(f"[1] Eiffel Tower \u2014 {A}")
    nf = env.client.post("/api/v1/qa/ask", json={"question": "quantum chromodynamics lattice gauge theory"}).json()
    assert nf["found"] is False and nf["answer"] == NOT_FOUND and nf["reason"] == "no_relevant_chunks"
    assert env.client.get("/api/v1/sessions").json() == []  # nothing saved without a session


def test_ask_with_source_filter_and_top_k(env):
    ingest(env, [A, B])
    r = env.client.post("/api/v1/qa/ask", json={"question": "Eiffel Tower honey bees", "source_urls": [B], "top_k": 1}).json()
    assert {c["source_url"] for c in r["retrieval"]["chunks"]} == {B} and r["retrieval"]["top_k"] == 1


def test_session_lifecycle_and_persistence_across_restart(env):
    ingest(env, [A, B])
    s = env.client.post("/api/v1/sessions").json()
    assert s["title"] == "New conversation"
    r1 = env.client.post("/api/v1/qa/ask", json={"question": "How tall is the Eiffel Tower?", "session_id": s["id"]})
    r2 = env.client.post("/api/v1/qa/ask", json={"question": "Who painted the Mona Lisa quantum?", "session_id": s["id"]})
    assert r1.status_code == r2.status_code == 200 and r1.json()["session_id"] == s["id"]
    detail = env.client.get(f"/api/v1/sessions/{s['id']}").json()
    assert detail["title"] == "How tall is the Eiffel Tower?" and detail["message_count"] == 4
    assistant = [m for m in detail["messages"] if m["role"] == "assistant"]
    assert assistant[0]["payload"]["found"] is True and assistant[0]["payload"]["sources"][0]["url"] == A
    assert assistant[1]["content"] == NOT_FOUND and assistant[1]["payload"]["found"] is False

    env.boot()  # application restart over the same files
    again = env.client.get(f"/api/v1/sessions/{s['id']}").json()
    assert again["messages"] == detail["messages"]
    assert env.client.get("/api/v1/sessions").json()[0]["id"] == s["id"]
    assert env.client.get("/api/v1/documents").json()["document_count"] == 2  # knowledge base untouched


def test_knowledge_base_is_independent_of_sessions(env):
    ingest(env, [A])
    before = env.client.get("/api/v1/documents").json()
    for _ in range(3):
        env.client.post("/api/v1/sessions")
    assert env.client.get("/api/v1/documents").json() == before


def test_unknown_session_fails_before_any_paid_call(env):
    ingest(env, [A])
    calls = len(env.gemini.calls)
    r = env.client.post("/api/v1/qa/ask", json={"question": "How tall?", "session_id": "does-not-exist"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "session_not_found"
    assert env.llm.calls == [] and len(env.gemini.calls) == calls
    assert env.client.get("/api/v1/sessions/nope").status_code == 404
    assert env.client.get("/api/v1/sessions/nope/export.pdf").status_code == 404


def test_pdf_export_contains_whole_conversation(env):
    ingest(env, [A])
    s = env.client.post("/api/v1/sessions").json()
    env.client.post("/api/v1/qa/ask", json={"question": "How tall is the Eiffel Tower?", "session_id": s["id"]})
    env.client.post("/api/v1/qa/ask", json={"question": "Who designed the Eiffel Tower?", "session_id": s["id"]})
    r = env.client.get(f"/api/v1/sessions/{s['id']}/export.pdf")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"] == 'attachment; filename="how-tall-is-the-eiffel-tower.pdf"'
    text = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(r.content)).pages)
    for needle in ["How tall is the Eiffel Tower?", "Who designed the Eiffel Tower?", "330 metres", "Gustave Eiffel", A]:
        assert needle in text, needle


def test_request_validation_errors(env):
    for body in [{"question": ""}, {"question": "x" * 2001}, {}, {"question": "q", "top_k": 0}, {"question": "q", "top_k": 99}]:
        r = env.client.post("/api/v1/qa/ask", json=body)
        assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error", body
    bad_filter = env.client.post("/api/v1/qa/ask", json={"question": "q", "source_urls": ["ftp://x.com"]})
    assert bad_filter.status_code == 422 and bad_filter.json()["error"]["code"] == "invalid_request"


@pytest.mark.parametrize("error,status,code", [
    (LLMAuthError("The language model provider rejected the API key or its permissions."), 502, "llm_auth_error"),
    (LLMError("The language model is unavailable (rate limit or temporary failure); try again later.", retryable=True), 502, "llm_error"),
])
def test_llm_failures_become_clean_502s_and_nothing_is_saved(tmp_path, settings, error, status, code):
    env = ApiEnv(tmp_path, settings, llm=FakeLLM(error=error))
    ingest(env, [A])
    s = env.client.post("/api/v1/sessions").json()
    r = env.client.post("/api/v1/qa/ask", json={"question": "How tall is the Eiffel Tower?", "session_id": s["id"]})
    assert r.status_code == status and r.json()["error"]["code"] == code
    assert env.client.get(f"/api/v1/sessions/{s['id']}").json()["messages"] == []


def test_embedding_and_store_failures(env, monkeypatch):
    ingest(env, [A])
    env.gemini.embeddings.errors = [fakes.auth_error()]
    r = env.client.post("/api/v1/qa/ask", json={"question": "How tall is the Eiffel Tower?"})
    assert r.status_code == 502 and r.json()["error"]["code"] == "embedding_auth_error" and "SECRETKEY" not in r.text

    def boom(*a, **k):
        raise VectorStoreError("Vector database query failed.")
    monkeypatch.setattr(env.container.store, "query", boom)
    r = env.client.post("/api/v1/qa/ask", json={"question": "How tall is the Eiffel Tower?"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "vector_store_error"


def test_container_is_lazy_and_health_never_touches_storage(tmp_path, settings, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.chdir(tmp_path)  # default relative storage paths would land here
    client = TestClient(create_app(settings))
    assert client.get("/health").status_code == 200
    assert list(tmp_path.iterdir()) == []


def test_responses_never_contain_secrets(env):
    ingest(env, [A])
    s = env.client.post("/api/v1/sessions").json()
    env.client.post("/api/v1/qa/ask", json={"question": "How tall is the Eiffel Tower?", "session_id": s["id"]})
    blob = "".join(env.client.get(u).text for u in ["/health", "/api/v1/documents", "/api/v1/sessions", f"/api/v1/sessions/{s['id']}"])
    assert "AIzaSy" not in blob
