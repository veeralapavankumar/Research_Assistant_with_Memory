import pytest

from app.embeddings.embedding_service import EmbeddingService
from app.vectorstore.chroma_client import ChromaStore
from app.vectorstore.retriever import Retriever
from tests.fakes import FakeGeminiClient
from tests.helpers_store import MODEL, make_doc

PY = ["python is a programming language used for scripting", "python programming supports many libraries"]
COOK = ["cooking pasta requires boiling water and salt", "a good tomato sauce simmers slowly with garlic"]
SPACE = ["the telescope observed distant galaxies and stars", "astronomy studies planets stars and galaxies"]


@pytest.fixture
def env(tmp_path):
    client = FakeGeminiClient()
    embedder = EmbeddingService(client, model=MODEL, sleep=lambda s: None)
    store = ChromaStore(tmp_path / "c", "research_test", MODEL)
    for url, texts, title in [("https://py.org/intro", PY, "Python"), ("https://food.org/pasta", COOK, "Cooking"),
                              ("https://space.org/stars", SPACE, "Space")]:
        doc_id, chunks, _ = make_doc(url, texts, title)
        store.replace_document(doc_id, chunks, embedder.embed_documents(texts))
    return client, embedder, store


def test_retrieves_semantically_relevant_chunks_with_full_fields(env):
    _, embedder, store = env
    results = Retriever(embedder, store, top_k=3).retrieve("python programming language")
    top = results[0]
    assert top.source_url == "https://py.org/intro" and top.source_title == "Python"
    assert top.content in PY and top.chunk_id.endswith(("-00000", "-00001")) and top.document_id.startswith("doc_")
    assert top.similarity == pytest.approx(1 - top.distance) and 0 <= top.distance < 0.6
    assert [r.distance for r in results] == sorted(r.distance for r in results)


def test_multiple_chunks_across_documents(env):
    _, embedder, store = env
    results = Retriever(embedder, store, top_k=6).retrieve("stars and galaxies and planets python")
    assert len(results) == 6 and len({r.source_url for r in results}) >= 2


def test_top_k_default_and_override(env):
    _, embedder, store = env
    r = Retriever(embedder, store, top_k=2)
    assert len(r.retrieve("water")) == 2 and len(r.retrieve("water", top_k=4)) == 4


def test_threshold_is_a_maximum_distance(env):
    _, embedder, store = env
    strict = Retriever(embedder, store, top_k=6, max_distance=0.7)
    results = strict.retrieve("python programming language")
    assert results and all(x.distance <= 0.7 for x in results)
    assert all(x.source_url == "https://py.org/intro" for x in results)
    assert strict.retrieve("quantum chromodynamics lattice") == []  # nothing close enough -> not-found signal
    assert len(strict.retrieve("quantum chromodynamics lattice", max_distance=None)) == 6  # cut-off disabled
    assert Retriever(embedder, store, top_k=6).retrieve("quantum chromodynamics lattice")  # default: no cut-off
    assert strict.max_distance == 0.7


def test_source_url_filter_with_normalisation(env):
    _, embedder, store = env
    r = Retriever(embedder, store, top_k=6)
    only_food = r.retrieve("python programming", source_urls=["HTTPS://Food.org/pasta/?utm_source=x#frag"])
    assert only_food and {c.source_url for c in only_food} == {"https://food.org/pasta"}
    two = r.retrieve("water stars", source_urls=["https://food.org/pasta", "https://space.org/stars"])
    assert {c.source_url for c in two} == {"https://food.org/pasta", "https://space.org/stars"}
    assert r.retrieve("anything", source_urls=["https://unknown.org/"]) == []


def test_invalid_inputs(env):
    _, embedder, store = env
    r = Retriever(embedder, store)
    for bad in ("", "   "):
        with pytest.raises(ValueError):
            r.retrieve(bad)
    with pytest.raises(ValueError):
        r.retrieve("q", top_k=0)
    with pytest.raises(ValueError):
        r.retrieve("q", source_urls=["ftp://bad.example"])
    with pytest.raises(ValueError):
        Retriever(embedder, store, top_k=0)


def test_query_embedded_with_same_model_and_empty_store(env, tmp_path):
    client, embedder, store = env
    Retriever(embedder, store).retrieve("hello there")
    assert {c["model"] for c in client.calls} == {MODEL}
    empty = ChromaStore(tmp_path / "empty", "research_test", MODEL)
    assert Retriever(embedder, empty).retrieve("hello") == []


def test_from_settings(settings, env):
    _, embedder, store = env
    r = Retriever.from_settings(settings.model_copy(update={"top_k": 3, "similarity_threshold": 0.5}), embedder, store)
    assert r.max_distance == 0.5 and len(r.retrieve("python", max_distance=None)) == 3
