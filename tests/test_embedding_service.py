import logging
from types import SimpleNamespace

import pytest

from app.embeddings.embedding_service import (
    EmbeddingAuthError, EmbeddingDimensionError, EmbeddingError, EmbeddingQuotaError, EmbeddingService,
)
from tests import fakes
from tests.fakes import FakeGeminiClient, fake_embed

MODEL = "gemini-embedding-001"


def service(client=None, **kw):
    client = client or FakeGeminiClient()
    kw.setdefault("model", MODEL)
    kw.setdefault("dimensions", fakes.DIMS)  # production default is 768; the fake produces 256-d vectors
    kw.setdefault("sleep", lambda s: None)
    return client, EmbeddingService(client, **kw)


def test_batches_of_at_most_100_and_order_preserved():
    client, svc = service()
    texts = [f"text number {i}" for i in range(250)]
    vectors = svc.embed_documents(texts)
    assert [len(c["input"]) for c in client.calls] == [100, 100, 50]
    assert len(vectors) == 250
    assert all(v == pytest.approx(fake_embed(t)) for v, t in zip(vectors, texts))


def test_documents_and_queries_use_matching_task_types_and_the_same_model():
    client, svc = service()
    svc.embed_documents(["a document chunk"])
    q = svc.embed_query("a question")
    assert [c["task_type"] for c in client.calls] == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
    assert {c["model"] for c in client.calls} == {MODEL}
    assert q == pytest.approx(fake_embed("a question"))


def test_output_dimensionality_is_forwarded_and_validated():
    client, svc = service(dimensions=64)
    vectors = svc.embed_documents(["hello world"])
    assert client.calls[0]["dimensions"] == 64 and len(vectors[0]) == 64 and svc.dimensions == 64


def test_default_size_vectors_are_left_alone_and_shorter_ones_are_normalised():
    full = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **k: SimpleNamespace(
        embeddings=[SimpleNamespace(values=[2.0] * 3072)])))
    _, svc = service(full, dimensions=None)
    assert svc.embed_documents(["x"])[0] == [2.0] * 3072  # API already normalises the 3072 default

    short = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **k: SimpleNamespace(
        embeddings=[SimpleNamespace(values=[3.0, 4.0])])))
    _, svc2 = service(short, dimensions=2)
    assert svc2.embed_documents(["x"])[0] == pytest.approx([0.6, 0.8])


def test_zero_vector_is_rejected():
    zero = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **k: SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.0, 0.0])])))
    _, svc = service(zero, dimensions=2)
    with pytest.raises(EmbeddingError):
        svc.embed_documents(["x"])


def test_gemini_embedding_2_and_oversized_batches_are_refused():
    with pytest.raises(ValueError, match="gemini-embedding-2"):
        EmbeddingService(FakeGeminiClient(), model="gemini-embedding-2")
    with pytest.raises(ValueError):
        EmbeddingService(FakeGeminiClient(), model=MODEL, batch_size=101)


def test_rate_limit_is_retried_using_the_delay_google_reports():
    sleeps = []
    client = FakeGeminiClient(errors=[fakes.rate_limit("20.5"), fakes.rate_limit()])
    _, svc = service(client, sleep=sleeps.append)
    assert len(svc.embed_documents(["x y z"])) == 1
    assert len(client.calls) == 3 and len(sleeps) == 2
    assert sleeps[0] >= 21.5 and sleeps[1] >= 4.0  # advised delay + margin, then exponential backoff


@pytest.mark.parametrize("make_error", [fakes.server_error, fakes.overloaded, fakes.connection_error, fakes.timeout_error])
def test_transient_errors_are_retried(make_error):
    client = FakeGeminiClient(errors=[make_error()])
    _, svc = service(client)
    assert svc.embed_documents(["hello world"])
    assert len(client.calls) == 2


def test_retry_exhaustion_raises_retryable_error_with_a_helpful_message():
    client = FakeGeminiClient(errors=[fakes.rate_limit() for _ in range(10)])
    _, svc = service(client, max_retries=3)
    with pytest.raises(EmbeddingError) as exc:
        svc.embed_documents(["hello"])
    assert exc.value.retryable is True and len(client.calls) == 4
    assert "rate limiting" in exc.value.message and "free-tier" in exc.value.message


def test_daily_free_tier_quota_is_not_retried():
    client = FakeGeminiClient(errors=[fakes.daily_quota()])
    _, svc = service(client)
    with pytest.raises(EmbeddingQuotaError) as exc:
        svc.embed_documents(["hello"])
    assert len(client.calls) == 1 and not exc.value.retryable
    assert exc.value.code == "embedding_quota_exhausted" and "midnight Pacific" in exc.value.message


@pytest.mark.parametrize("make_error", [fakes.auth_error, fakes.permission_denied])
def test_auth_errors_not_retried_and_never_leak_the_key(make_error, caplog):
    client = FakeGeminiClient(errors=[make_error()])
    _, svc = service(client)
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(EmbeddingAuthError) as exc:
            svc.embed_documents(["hello"])
    assert len(client.calls) == 1 and exc.value.code == "embedding_auth_error"
    assert "SECRETKEY" not in exc.value.message and "SECRETKEY" not in caplog.text
    assert "GEMINI_API_KEY" in exc.value.message


def test_unknown_model_and_bad_request_are_not_retried():
    for make_error, needle in ((fakes.not_found, "LLM_MODEL / EMBEDDING_MODEL"), (fakes.bad_request, "rejected the request")):
        client = FakeGeminiClient(errors=[make_error()])
        _, svc = service(client)
        with pytest.raises(EmbeddingError) as exc:
            svc.embed_documents(["hello"])
        assert len(client.calls) == 1 and not exc.value.retryable and needle in exc.value.message


def test_dimension_mismatch_and_inconsistency_are_detected():
    wrong_size = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **k: SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.1] * 32)])))
    _, svc = service(wrong_size, dimensions=64)  # asked for 64, got 32
    with pytest.raises(EmbeddingDimensionError):
        svc.embed_documents(["hello"])
    client, svc2 = service(model="test-embed", dimensions=None, batch_size=1)  # unknown model: size learned from use
    svc2.embed_documents(["first"])
    client.embeddings.dims = 32
    with pytest.raises(EmbeddingDimensionError, match="changed"):
        svc2.embed_documents(["second"])


def test_wrong_count_is_an_error():
    client = FakeGeminiClient()
    client.embeddings.truncate_response = True
    _, svc = service(client)
    with pytest.raises(EmbeddingError):
        svc.embed_documents(["a b", "c d"])


@pytest.mark.parametrize("bad", [[], [""], ["ok", "   "], [None]])
def test_invalid_inputs_rejected_before_any_api_call(bad):
    client, svc = service()
    with pytest.raises(ValueError):
        svc.embed_documents(bad)
    assert client.calls == []


def test_from_settings_uses_configured_model_and_never_calls_the_api(settings):
    client = FakeGeminiClient()
    svc = EmbeddingService.from_settings(settings, client=client)
    assert svc.model_name == settings.embedding_model == MODEL and svc.dimensions == 768 and client.calls == []
    real = EmbeddingService.from_settings(settings)  # builds the real SDK client; makes no network call
    assert real.model_name == MODEL
    assert settings.gemini_api_key.get_secret_value() not in repr(real.model_name)


def test_network_outage_gives_up_after_three_attempts_with_a_clear_message():
    client = FakeGeminiClient(errors=[fakes.connection_error() for _ in range(10)])
    _, svc = service(client, max_retries=5)
    with pytest.raises(EmbeddingError) as exc:
        svc.embed_documents(["hello"])
    assert len(client.calls) == 3 and exc.value.retryable and "internet connection" in exc.value.message
