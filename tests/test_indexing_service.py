import pytest

from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.ingestion_service import IngestionService
from app.services.indexing_service import IndexingService
from app.vectorstore.chroma_client import ChromaStore, VectorStoreError
from app.vectorstore.retriever import Retriever
from tests import fakes
from tests.fakes import FakeGeminiClient
from tests.test_ingestion_service import FakeLoader, page_html

MODEL = "test-embed"


def topic(word, n=60, extra=""):
    return " ".join(f"The {word} sentence number {i} discusses {word} in detail." for i in range(n)) + extra


class Env:
    def __init__(self, tmp_path, pages, client=None):
        self.path = tmp_path / "chroma"
        self.pages = pages
        self.client = client or FakeGeminiClient()
        self.open()

    def open(self):  # (re)open everything, as an application restart would
        self.store = ChromaStore(self.path, "research_test", MODEL)
        self.embedder = EmbeddingService(self.client, model=MODEL, sleep=lambda s: None)
        ingestion = IngestionService(loader=FakeLoader(self.pages), chunk_size=400, chunk_overlap=80, registry=self.store)
        self.indexer = IndexingService(ingestion, self.embedder, self.store)
        self.retriever = Retriever(self.embedder, self.store, top_k=3)


def pages():
    return {
        "https://a.com/owls": page_html("Owls", topic("owl")),
        "https://b.com/bees": page_html("Bees", topic("bee")),
        "https://c.com/cats": page_html("Cats", topic("cat")),
    }


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path, pages())


def test_multiple_urls_are_indexed_with_metadata(env):
    batch = env.indexer.index_urls(list(env.pages))
    assert batch.status == "completed" and batch.successful == 3
    assert [r.status for r in batch.results] == ["new"] * 3
    assert env.store.count() == sum(r.chunk_count for r in batch.results) > 3
    docs = {d.source_url: d for d in env.store.list_documents()}
    assert set(docs) == set(env.pages) and docs["https://b.com/bees"].source_title == "Bees"


def test_duplicate_ingestion_does_not_re_embed_or_duplicate(env):
    first = env.indexer.index_urls(list(env.pages))
    embedded, count = env.client.embedded_texts, env.store.count()
    again = env.indexer.index_urls(list(env.pages))
    assert [r.status for r in again.results] == ["unchanged"] * 3
    assert env.client.embedded_texts == embedded and env.store.count() == count
    assert again.successful == 3 and first.results[0].content_hash == again.results[0].content_hash


def test_changed_page_is_updated_only_for_that_document(env):
    env.indexer.index_urls(list(env.pages))
    others_before = {d.source_url: d for d in env.store.list_documents()}
    env.pages["https://b.com/bees"] = page_html("Bees v2", topic("bee", n=10))  # shorter page
    batch = env.indexer.index_urls(list(env.pages))
    assert {r.requested_url: r.status for r in batch.results} == {
        "https://a.com/owls": "unchanged", "https://b.com/bees": "updated", "https://c.com/cats": "unchanged"}
    now = {d.source_url: d for d in env.store.list_documents()}
    assert now["https://b.com/bees"].chunk_count < others_before["https://b.com/bees"].chunk_count  # stale chunks gone
    assert now["https://b.com/bees"].source_title == "Bees v2"
    for url in ("https://a.com/owls", "https://c.com/cats"):
        assert now[url] == others_before[url]


def test_adding_new_url_keeps_previous_documents_and_chunk_ids_stable(env):
    env.indexer.index_urls(["https://a.com/owls"])
    ids_before = set(env.store._collection.get(include=[])["ids"])
    env.indexer.index_urls(["https://b.com/bees"])
    ids_after = set(env.store._collection.get(include=[])["ids"])
    assert ids_before < ids_after
    top = env.retriever.retrieve("owl sentence")[0]
    assert top.source_url == "https://a.com/owls"


def test_force_reindex_rewrites_same_ids(env):
    env.indexer.index_url("https://a.com/owls")
    ids = sorted(env.store._collection.get(include=[])["ids"])
    embedded = env.client.embedded_texts
    result = env.indexer.index_url("https://a.com/owls", force=True)
    assert result.status == "updated" and env.client.embedded_texts > embedded
    assert sorted(env.store._collection.get(include=[])["ids"]) == ids


def test_persistence_across_restart_keeps_duplicate_detection(env):
    env.indexer.index_urls(list(env.pages))
    count, embedded = env.store.count(), env.client.embedded_texts
    env.open()  # restart
    assert env.store.count() == count
    assert env.indexer.index_url("https://a.com/owls").status == "unchanged"
    assert env.client.embedded_texts == embedded
    assert env.retriever.retrieve("bee sentence")[0].source_url == "https://b.com/bees"


def test_end_to_end_retrieval_with_url_filter_and_chunk_ids(env):
    env.indexer.index_urls(list(env.pages))
    res = env.retriever.retrieve("cat sentence discusses", source_urls=["https://c.com/cats"])
    assert res and all(r.source_url == "https://c.com/cats" for r in res)
    stored = set(env.store._collection.get(include=[])["ids"])
    assert all(r.chunk_id in stored for r in res)


def test_embedding_failure_isolated_per_url_and_leaves_no_partial_data(tmp_path):
    client = FakeGeminiClient(fail_when=lambda texts: fakes.auth_error() if any("bee" in t for t in texts) else None)
    env = Env(tmp_path, pages(), client)
    batch = env.indexer.index_urls(list(env.pages))
    by_url = {r.requested_url: r for r in batch.results}
    assert by_url["https://b.com/bees"].status == "failed"
    assert by_url["https://b.com/bees"].error_code == "embedding_auth_error"
    assert "SECRETKEY" not in by_url["https://b.com/bees"].error_message
    assert by_url["https://a.com/owls"].status == "new" and by_url["https://c.com/cats"].status == "new"
    assert batch.status == "partial" and batch.failed == 1
    assert "https://b.com/bees" not in {d.source_url for d in env.store.list_documents()}
    client.embeddings.fail_when = None  # provider recovers -> a retry indexes it normally
    assert env.indexer.index_url("https://b.com/bees").status == "new"


def test_store_failure_marks_url_failed(env, monkeypatch):
    def boom(*a, **k):
        raise VectorStoreError("Vector database write failed.")
    monkeypatch.setattr(env.store, "replace_document", boom)
    result = env.indexer.index_url("https://a.com/owls")
    assert result.status == "failed" and result.error_code == "vector_store_error"


def test_ingestion_failures_pass_through(env):
    batch = env.indexer.index_urls(["https://a.com/owls", "not a url"])
    assert batch.status == "partial" and [r.status for r in batch.results] == ["new", "failed"]


def test_from_settings_builds_stack_without_network(settings, tmp_path):
    s = settings.model_copy(update={"chroma_persist_directory": tmp_path / "cfg"})
    indexer = IndexingService.from_settings(s)
    assert (tmp_path / "cfg").is_dir() and indexer._store.count() == 0
