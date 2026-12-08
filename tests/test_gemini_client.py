import logging
from types import SimpleNamespace as NS

import pytest

from app.llm.base import LLMAuthError, LLMError, LLMQuotaError, LLMResponseError
from app.llm.gemini_client import GeminiClient
from tests import fakes_llm as f


def client(outcomes, **kw):
    sdk = f.FakeGemini(outcomes)
    kw.setdefault("sleep", lambda s: None)
    return sdk, GeminiClient(sdk, model="gemini-test", **kw)


def test_success_and_request_shape():
    sdk, c = client([f.message("Answer [1].", model="gemini-3.1-flash-lite")], max_tokens=300)
    r = c.generate(system="SYS", user="USR")
    assert (r.text, r.model, r.truncated, r.input_tokens, r.output_tokens) == ("Answer [1].", "gemini-3.1-flash-lite", False, 11, 7)
    call = sdk.calls[0]
    assert call["model"] == "gemini-test" and call["contents"] == "USR" and call["system"] == "SYS"
    assert call["max_tokens"] == 300 and call["thinking_level"] == "MINIMAL" and call["temperature"] is None


def test_temperature_only_sent_when_configured():
    sdk, c = client([f.message()], temperature=0.2)
    c.generate(system="s", user="u")
    assert sdk.calls[0]["temperature"] == 0.2


def test_thinking_budget_mode_for_gemini_2_5_models_and_exclusivity():
    sdk, c = client([f.message()], thinking_level=None, thinking_budget=0)
    c.generate(system="s", user="u")
    assert sdk.calls[0]["thinking_budget"] == 0 and sdk.calls[0]["thinking_level"] is None
    with pytest.raises(ValueError):
        GeminiClient(f.FakeGemini(), model="m", thinking_level="low", thinking_budget=512)


def test_text_parts_are_joined_and_thought_summaries_skipped():
    parts = [NS(text="Thinking about it...", thought=True), NS(text="Part one. ", thought=None), NS(text="Part two.", thought=False)]
    _, c = client([f.message(parts=parts)])
    assert c.generate(system="s", user="u").text == "Part one. Part two."


def test_max_tokens_with_text_is_marked_truncated_but_without_text_is_an_actionable_error():
    _, c = client([f.message("cut off", finish="MAX_TOKENS")])
    assert c.generate(system="s", user="u").truncated is True
    _, c2 = client([f.message(parts=[NS(text="", thought=None)], finish="MAX_TOKENS")])
    with pytest.raises(LLMResponseError, match="LLM_MAX_TOKENS"):
        c2.generate(system="s", user="u")


@pytest.mark.parametrize("bad,needle", [
    (f.message(blocked="SAFETY"), "safety filters"),
    (f.message("partial", finish="SAFETY"), "safety filters"),
    (f.message("x", finish="PROHIBITED_CONTENT"), "safety filters"),
    (f.message("x", finish="RECITATION"), "safety filters"),
    (f.message(parts=[]), "empty"),
    (f.message(text="   "), "empty"),
    (NS(candidates=[], prompt_feedback=None), "no answer"),
    (NS(candidates=None, prompt_feedback=None), "no answer"),
])
def test_blocked_empty_and_malformed_responses(bad, needle):
    _, c = client([bad])
    with pytest.raises(LLMResponseError, match=needle):
        c.generate(system="s", user="u")


@pytest.mark.parametrize("make", [f.g_rate_limit, f.g_overloaded, f.g_server_error, f.g_connection, f.g_timeout])
def test_transient_errors_retried(make):
    sdk, c = client([make(), f.message("ok")])
    assert c.generate(system="s", user="u").text == "ok" and len(sdk.calls) == 2


def test_advised_retry_delay_is_honoured_and_backoff_grows():
    sleeps = []
    sdk, c = client([f.g_rate_limit("30"), f.g_rate_limit(), f.message("ok")], sleep=sleeps.append)
    c.generate(system="s", user="u")
    assert sleeps[0] >= 31.0 and sleeps[1] >= 4.0


def test_retry_exhaustion_is_retryable_and_explains_free_tier_limits():
    sdk, c = client([f.g_rate_limit()], max_retries=2)
    with pytest.raises(LLMError) as exc:
        c.generate(system="s", user="u")
    assert exc.value.retryable and len(sdk.calls) == 3 and "free-tier" in exc.value.message


def test_daily_quota_is_not_retried():
    sdk, c = client([f.g_daily_quota()])
    with pytest.raises(LLMQuotaError) as exc:
        c.generate(system="s", user="u")
    assert len(sdk.calls) == 1 and exc.value.code == "llm_quota_exhausted" and "midnight Pacific" in exc.value.message


@pytest.mark.parametrize("make", [f.g_auth, f.g_permission_denied])
def test_auth_errors_not_retried_and_no_key_leak(make, caplog):
    sdk, c = client([make()])
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMAuthError) as exc:
            c.generate(system="s", user="u")
    assert len(sdk.calls) == 1 and "SECRETKEY" not in exc.value.message and "SECRETKEY" not in caplog.text


def test_unknown_model_and_bad_request_not_retried():
    for make, needle in ((f.g_not_found, "LLM_MODEL"), (f.g_bad_request, "rejected the request")):
        sdk, c = client([make()])
        with pytest.raises(LLMError) as exc:
            c.generate(system="s", user="u")
        assert len(sdk.calls) == 1 and not exc.value.retryable and needle in exc.value.message


def test_from_settings(settings):
    sdk = f.FakeGemini()
    c = GeminiClient.from_settings(settings, client=sdk)
    assert c.model_name == settings.llm_model == "gemini-3.1-flash-lite"
    c.generate(system="s", user="u")
    assert sdk.calls[0]["thinking_level"] == "MINIMAL" and sdk.calls[0]["max_tokens"] == 2048
    assert GeminiClient.from_settings(settings).model_name == settings.llm_model  # real SDK client, no network call


def test_network_outage_gives_up_after_three_attempts_with_a_clear_message():
    sdk, c = client([f.g_connection()], max_retries=5)
    with pytest.raises(LLMError) as exc:
        c.generate(system="s", user="u")
    assert len(sdk.calls) == 3 and exc.value.retryable and "internet connection" in exc.value.message
