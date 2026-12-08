import pytest
from pydantic import ValidationError

from app.config.settings import Settings

KEYS = {"gemini_api_key": "AIza-aaaa"}


def test_defaults_match_documented_values():
    s = Settings(_env_file=None, **KEYS)
    assert (s.chunk_size, s.chunk_overlap, s.top_k) == (1000, 200, 5)
    assert s.chroma_collection_name == "research_documents"
    assert s.similarity_threshold is None
    assert s.backend_url == "http://localhost:8000"


def test_missing_required_keys_fail(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)
    text = str(exc.value).lower()
    assert "gemini_api_key" in text


def test_blank_secret_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_api_key="   ")


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100, **KEYS)


def test_env_vars_and_empty_threshold(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-env")
    monkeypatch.setenv("TOP_K", "8")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "")  # empty -> None
    s = Settings(_env_file=None)
    assert s.top_k == 8 and s.similarity_threshold is None


def test_threshold_numeric_and_bounds(monkeypatch):
    s = Settings(_env_file=None, similarity_threshold=0.35, **KEYS)
    assert s.similarity_threshold == 0.35
    with pytest.raises(ValidationError):
        Settings(_env_file=None, similarity_threshold=5, **KEYS)


def test_invalid_log_level_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="LOUD", **KEYS)


def test_secrets_not_in_repr_or_public_summary():
    s = Settings(_env_file=None, **KEYS)
    assert "AIza-aaaa" not in repr(s) and "AIza-aaaa" not in str(s.public_summary())


def test_validation_errors_do_not_echo_secret_values():
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None, gemini_api_key="AIza-LEAKCHECK", chunk_size=-1)
    assert "AIza-LEAKCHECK" not in str(exc.value)


@pytest.mark.parametrize("name", ["ab", "-bad-name", "bad name", "bad/name", "name-", ""])
def test_invalid_collection_names_rejected(name):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chroma_collection_name=name, **KEYS) if name else Settings(
            _env_file=None, chroma_collection_name=" ", **KEYS)


def test_phase3_defaults():
    s = Settings(_env_file=None, **KEYS)
    assert (s.embedding_batch_size, s.embedding_max_retries, s.embedding_dimensions) == (100, 5, 768)
    assert s.chroma_collection_name == "research_documents"


def test_gemini_free_tier_defaults():
    s = Settings(_env_file=None, **KEYS)
    assert (s.llm_model, s.embedding_model) == ("gemini-3.1-flash-lite", "gemini-embedding-001")
    assert (s.llm_thinking_level, s.llm_thinking_budget, s.llm_temperature, s.llm_max_tokens) == ("minimal", None, None, 2048)


def test_one_key_serves_both_and_old_provider_keys_are_gone():
    fields = set(Settings.model_fields)
    assert "gemini_api_key" in fields and not {"anthropic_api_key", "openai_api_key", "claude_model"} & fields
    assert Settings(_env_file=None, **KEYS).secret_values() == ["AIza-aaaa"]


def test_thinking_controls(monkeypatch):
    low = Settings(_env_file=None, llm_thinking_level="LOW", **KEYS)
    assert low.llm_thinking_level == "low"
    off = Settings(_env_file=None, llm_thinking_level="none", **KEYS)
    assert off.llm_thinking_level is None
    # a budget (Gemini 2.5 models) replaces the default level instead of conflicting with it
    budget = Settings(_env_file=None, llm_thinking_budget=0, llm_model="gemini-2.5-flash-lite", **KEYS)
    assert (budget.llm_thinking_level, budget.llm_thinking_budget) == (None, 0)
    with pytest.raises(ValidationError):  # explicitly setting both is an error (Gemini rejects it too)
        Settings(_env_file=None, llm_thinking_level="low", llm_thinking_budget=512, **KEYS)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_thinking_level="extreme", **KEYS)
    monkeypatch.setenv("LLM_TEMPERATURE", "none")
    assert Settings(_env_file=None, **KEYS).llm_temperature is None


@pytest.mark.parametrize("field,value", [("embedding_dimensions", 64), ("embedding_dimensions", 4000),
                                         ("embedding_batch_size", 101), ("chunk_size", 7000), ("llm_temperature", 3.0)])
def test_gemini_limits_are_enforced(field, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value}, **KEYS)
