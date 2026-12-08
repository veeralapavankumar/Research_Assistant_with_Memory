"""The whole application, with the REAL Gemini SDK (embeddings AND answers) talking to a stand-in server.

Real here: FastAPI app, ingestion, ChromaDB, retrieval, prompts, citation validation, sessions, google-genai SDK.
Stand-in: the Gemini servers (bag-of-words embeddings, an extractive grounded 'model'), the web pages.
"""
import pytest
from pydantic import SecretStr

from app.llm.prompt_templates import NOT_FOUND_MESSAGE, SYSTEM_PROMPT
from tests.api_env import ApiEnv
from tests.fakes_llm import extractive_reply
from tests.gemini_transport import DAILY_QUOTA, GeminiStandIn, google_error

A, B = "https://a.com/eiffel", "https://c.com/bees"


@pytest.fixture
def stack(tmp_path, settings):
    standin = GeminiStandIn(reply=extractive_reply)
    env = ApiEnv(tmp_path, settings, sdk_standin=standin)
    assert env.client.post("/api/v1/ingestion/urls", json={"urls": [A, B]}).json()["successful"] == 2
    return env, standin


def ask(env, question, **extra):
    return env.client.post("/api/v1/qa/ask", json={"question": question, **extra})


def test_case_1_supported_question_is_answered_with_a_validated_citation(stack):
    env, standin = stack
    r = ask(env, "How tall is the Eiffel Tower?").json()
    assert r["found"] and "330 metres" in r["answer"] and r["sources"][0]["url"] == A
    assert r["formatted_answer"].endswith(f"[1] Eiffel Tower \u2014 {A}") and r["model"] == "gemini-3.1-flash-lite"
    (gen,) = standin.calls(":generateContent")
    assert gen["body"]["systemInstruction"]["parts"][0]["text"] == SYSTEM_PROMPT
    prompt = gen["body"]["contents"][0]["parts"][0]["text"]
    assert f'url="{A}"' in prompt and "How tall is the Eiffel Tower?" in prompt
    embeds = [rq["taskType"] for c in standin.calls(":batchEmbedContents") for rq in c["body"]["requests"]]
    assert embeds.count("RETRIEVAL_DOCUMENT") >= 2 and embeds[-1] == "RETRIEVAL_QUERY"  # chunks, then the question


def test_case_2_unsupported_question_is_not_found_and_the_model_is_never_called(stack):
    env, standin = stack
    before = len(standin.calls(":generateContent"))
    r = ask(env, "quantum chromodynamics lattice gauge theory").json()
    assert r["answer"] == NOT_FOUND_MESSAGE and not r["found"] and r["sources"] == [] and r["reason"] == "no_relevant_chunks"
    assert len(standin.calls(":generateContent")) == before == 0
    assert standin.calls(":batchEmbedContents")[-1]["body"]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"


def test_case_3_model_that_ignores_the_rules_cannot_smuggle_in_uncited_or_invented_content(tmp_path, settings):
    standin = GeminiStandIn(reply=lambda s, u: "The tower is 500 metres tall, see https://made-up.example/x [9].")
    env = ApiEnv(tmp_path, settings, sdk_standin=standin)
    env.client.post("/api/v1/ingestion/urls", json={"urls": [A]})
    r = ask(env, "How tall is the Eiffel Tower?").json()
    assert r["answer"] == NOT_FOUND_MESSAGE and r["reason"] == "no_valid_citations" and r["sources"] == []


def test_a_wrong_key_fails_ingestion_per_url_with_a_clear_code_and_no_key_in_responses(tmp_path, settings):
    standin = GeminiStandIn(reply=extractive_reply)
    wrong = settings.model_copy(update={"gemini_api_key": SecretStr("AIzaSy-WRONG-KEY-9999")})
    env = ApiEnv(tmp_path, wrong, sdk_standin=standin)
    body = env.client.post("/api/v1/ingestion/urls", json={"urls": [A]}).json()
    assert body["status"] == "failed" and body["results"][0]["error_code"] == "embedding_auth_error"
    assert "GEMINI_API_KEY" in body["results"][0]["error_message"] and "WRONG-KEY" not in str(body)
    assert env.client.get("/api/v1/documents").json()["document_count"] == 0


def test_daily_quota_during_a_question_is_a_clean_502_and_nothing_is_saved(stack):
    env, standin = stack
    s = env.client.post("/api/v1/sessions").json()
    standin.failures_for[":generateContent"] = [google_error(429, "RESOURCE_EXHAUSTED", "You exceeded your current quota.", [DAILY_QUOTA])]
    r = ask(env, "How tall is the Eiffel Tower?", session_id=s["id"])  # the query embedding works, the answer call hits the limit
    assert r.status_code == 502 and r.json()["error"]["code"] == "llm_quota_exhausted"
    assert "midnight Pacific" in r.json()["error"]["message"]
    assert env.client.get(f"/api/v1/sessions/{s['id']}").json()["messages"] == []
    assert len(standin.calls(":generateContent")) == 1  # a daily quota is never retried


def test_conversation_survives_restart_with_the_gemini_stack(stack):
    env, _ = stack
    s = env.client.post("/api/v1/sessions").json()
    assert ask(env, "How tall is the Eiffel Tower?", session_id=s["id"]).json()["found"]
    env.boot()
    detail = env.client.get(f"/api/v1/sessions/{s['id']}").json()
    assert len(detail["messages"]) == 2 and detail["messages"][1]["payload"]["sources"][0]["url"] == A
    assert env.client.get("/api/v1/documents").json()["document_count"] == 2
