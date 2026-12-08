"""The REAL google-genai SDK talking to a stand-in Gemini server (see tests/gemini_transport.py)."""
import logging

import pytest

from app.embeddings.embedding_service import EmbeddingAuthError, EmbeddingError, EmbeddingQuotaError, EmbeddingService
from app.llm.base import LLMAuthError, LLMError, LLMQuotaError, LLMResponseError
from app.llm.gemini_client import GeminiClient
from tests.gemini_transport import API_KEY, DAILY_QUOTA, RETRY_INFO, GeminiStandIn, google_error, standin_client


def embedder(standin, **kw):
    kw.setdefault("dimensions", 768)
    return EmbeddingService(standin_client(standin), model="gemini-embedding-001", sleep=kw.pop("sleep", lambda s: None), **kw)


def llm(standin, **kw):
    return GeminiClient(standin_client(standin), model="gemini-3.1-flash-lite", sleep=kw.pop("sleep", lambda s: None), **kw)


# ---- embeddings: what we send ------------------------------------------------------------------------------
def test_embedding_requests_use_the_documented_fields():
    s = GeminiStandIn()
    vectors = embedder(s).embed_documents(["first chunk", "second chunk"])
    (call,) = s.calls(":batchEmbedContents")
    assert call["path"].endswith("/models/gemini-embedding-001:batchEmbedContents") and call["key"] == API_KEY
    assert [r["content"]["parts"][0]["text"] for r in call["body"]["requests"]] == ["first chunk", "second chunk"]
    assert {r["taskType"] for r in call["body"]["requests"]} == {"RETRIEVAL_DOCUMENT"}
    assert {r["outputDimensionality"] for r in call["body"]["requests"]} == {768}
    assert {r["model"] for r in call["body"]["requests"]} == {"models/gemini-embedding-001"}
    assert len(vectors) == 2 and len(vectors[0]) == 768


def test_queries_use_the_query_task_type_and_the_same_dimensions():
    s = GeminiStandIn()
    vec = embedder(s).embed_query("what is the tower height?")
    (req,) = s.calls(":batchEmbedContents")[0]["body"]["requests"]
    assert req["taskType"] == "RETRIEVAL_QUERY" and req["outputDimensionality"] == 768 and len(vec) == 768


def test_250_chunks_become_three_requests_of_100_100_50():
    s = GeminiStandIn()
    embedder(s).embed_documents([f"chunk number {i}" for i in range(250)])
    assert [len(c["body"]["requests"]) for c in s.calls(":batchEmbedContents")] == [100, 100, 50]


# ---- generation: what we send and how we read the answer -------------------------------------------------------
def test_generation_request_carries_system_prompt_limits_and_minimal_thinking():
    s = GeminiStandIn(reply=lambda sys, user: "A grounded answer [1].")
    out = llm(s, max_tokens=2048).generate(system="SYSTEM RULES", user="the prompt")
    (call,) = s.calls(":generateContent")
    body = call["body"]
    assert call["path"].endswith("/models/gemini-3.1-flash-lite:generateContent") and call["key"] == API_KEY
    assert body["systemInstruction"]["parts"][0]["text"] == "SYSTEM RULES"
    assert body["contents"][0]["parts"][0]["text"] == "the prompt"
    cfg = body["generationConfig"]
    assert cfg["maxOutputTokens"] == 2048 and "temperature" not in cfg
    assert cfg["thinkingConfig"] == {"thinking_level": "MINIMAL"}
    assert (out.text, out.model, out.input_tokens, out.output_tokens, out.truncated) == ("A grounded answer [1].", "gemini-3.1-flash-lite", 120, 30, False)


def test_temperature_and_thinking_budget_variants():
    s = GeminiStandIn()
    llm(s, temperature=0.3, thinking_level=None, thinking_budget=0).generate(system="s", user="u")
    cfg = s.calls(":generateContent")[0]["body"]["generationConfig"]
    assert cfg["temperature"] == 0.3
    assert cfg["thinkingConfig"] == {"thinking_budget": 0}  # Gemini 2.5 style; never sent together with a level


def test_thought_summaries_are_not_part_of_the_answer():
    s = GeminiStandIn(reply=lambda a, b: "Final answer.", thought_text="Let me think about this...")
    assert llm(s).generate(system="s", user="u").text == "Final answer."


def test_max_tokens_finish_reason_marks_truncation():
    s = GeminiStandIn(reply=lambda a, b: "cut off mid", finish_reason="MAX_TOKENS")
    assert llm(s).generate(system="s", user="u").truncated is True


@pytest.mark.parametrize("standin", [GeminiStandIn(block_reason="SAFETY"), GeminiStandIn(finish_reason="SAFETY"),
                                     GeminiStandIn(finish_reason="PROHIBITED_CONTENT")])
def test_safety_blocks_become_a_clear_error(standin):
    with pytest.raises(LLMResponseError, match="safety filters"):
        llm(standin).generate(system="s", user="u")


# ---- real HTTP errors, parsed by the real SDK ---------------------------------------------------------------------
def test_rate_limit_is_retried_after_the_delay_google_reports():
    sleeps, s = [], GeminiStandIn()
    s.failures = [google_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded for metric. Please retry in 20s.", [RETRY_INFO(20)])]
    out = llm(s, sleep=sleeps.append).generate(system="s", user="u")
    assert out.text and len(s.calls(":generateContent")) == 2 and sleeps[0] >= 21.0


def test_overloaded_and_server_errors_are_retried_for_both_services():
    s = GeminiStandIn()
    s.failures = [google_error(503, "UNAVAILABLE", "The model is overloaded."), google_error(500, "INTERNAL", "Internal error.")]
    assert llm(s).generate(system="s", user="u").text
    s.failures = [google_error(503, "UNAVAILABLE", "The model is overloaded.")]
    assert len(embedder(s).embed_documents(["hello there"])) == 1


def test_daily_quota_is_a_clear_non_retried_error_for_both_services():
    s = GeminiStandIn()
    s.failures = [google_error(429, "RESOURCE_EXHAUSTED", "You exceeded your current quota.", [DAILY_QUOTA])]
    with pytest.raises(LLMQuotaError):
        llm(s).generate(system="s", user="u")
    assert len(s.calls(":generateContent")) == 1
    s.failures = [google_error(429, "RESOURCE_EXHAUSTED", "You exceeded your current quota.", [DAILY_QUOTA])]
    with pytest.raises(EmbeddingQuotaError):
        embedder(s).embed_documents(["hello there"])


def test_retries_give_up_with_a_retryable_error():
    s = GeminiStandIn()
    s.failures = [google_error(429, "RESOURCE_EXHAUSTED", "Slow down.", [RETRY_INFO(1)])] * 10
    with pytest.raises(LLMError) as exc:
        llm(s, max_retries=2).generate(system="s", user="u")
    assert exc.value.retryable and len(s.calls(":generateContent")) == 3


def test_a_wrong_api_key_is_reported_as_an_auth_error_without_echoing_it(caplog):
    wrong = "AIzaSy-WRONG-KEY-9999"
    s = GeminiStandIn()
    bad_llm = GeminiClient(standin_client(s, api_key=wrong), model="gemini-3.1-flash-lite", sleep=lambda x: None)
    bad_emb = EmbeddingService(standin_client(s, api_key=wrong), model="gemini-embedding-001", dimensions=768, sleep=lambda x: None)
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMAuthError) as e1:
            bad_llm.generate(system="s", user="u")
        with pytest.raises(EmbeddingAuthError) as e2:
            bad_emb.embed_documents(["hello there"])
    for text in (e1.value.message, e2.value.message, caplog.text):
        assert "WRONG-KEY" not in text
    assert len(s.requests) == 2  # auth failures are never retried


def test_unknown_model_gives_actionable_guidance():
    s = GeminiStandIn()
    s.failures = [google_error(404, "NOT_FOUND", "models/not-a-model is not found for API version v1.")]
    with pytest.raises(LLMError, match="LLM_MODEL"):
        llm(s).generate(system="s", user="u")
    s.failures = [google_error(404, "NOT_FOUND", "models/x is not found.")]
    with pytest.raises(EmbeddingError, match="EMBEDDING_MODEL"):
        embedder(s).embed_documents(["hello there"])


def test_a_real_network_failure_is_classified_as_a_network_problem_not_a_generic_error():
    """Regression: the SDK's own exception class (httpx2.ConnectError) was once missed by the classifier."""
    import httpx
    from app.providers.gemini import make_client

    def refuse(request):
        raise httpx.ConnectError("[Errno -2] Name or service not known")

    client = make_client("AIzaSy-test-0123456789", httpx_client=httpx.Client(transport=httpx.MockTransport(refuse)))
    calls = []
    svc = EmbeddingService(client, model="gemini-embedding-001", dimensions=768, sleep=calls.append)
    with pytest.raises(EmbeddingError) as exc:
        svc.embed_documents(["hello there"])
    assert exc.value.retryable and "internet connection" in exc.value.message and len(calls) == 2  # 3 attempts, 2 waits


def test_classifier_recognises_both_http_library_families():
    import httpx
    from app.providers import gemini
    exceptions = [httpx.ConnectError("x"), httpx.ReadTimeout("x"), ConnectionResetError(), TimeoutError()]
    try:
        import httpx2
        exceptions += [httpx2.ConnectError("x"), httpx2.ReadTimeout("x"), httpx2.RemoteProtocolError("x")]
    except ImportError:  # pragma: no cover
        pass
    assert all(gemini.classify(e).kind == gemini.NETWORK for e in exceptions)
    assert gemini.classify(ValueError("x")).kind == gemini.OTHER
