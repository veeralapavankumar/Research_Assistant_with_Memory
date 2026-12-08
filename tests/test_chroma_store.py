import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.vectorstore.chroma_client import (
    ChromaStore, EmbeddingModelMismatchError, VectorDimensionError,
)
from tests.fakes import fake_embed
from tests.helpers_store import MODEL, make_doc

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def path(tmp_path):
    return tmp_path / "chroma"


@pytest.fixture
def store(path):
    return ChromaStore(path, "research_test", MODEL)


def test_initialisation_creates_persistent_cosine_collection(path, store):
    assert path.is_dir() and store.count() == 0
    meta = store._collection.metadata
    assert meta["hnsw:space"] == "cosine" and meta["embedding_model"] == MODEL


def test_reopen_never_resets_data(path, store):
    doc_id, chunks, vecs = make_doc("https://a.com/x", ["alpha one", "alpha two"])
    store.replace_document(doc_id, chunks, vecs)
    again = ChromaStore(path, "research_test", MODEL)  # simulates app restart in-process
    assert again.count() == 2
    assert again.query(fake_embed("alpha one"), 1)[0].chunk_id == chunks[0].chunk_id


def test_data_survives_real_process_restart(path, store):
    doc_id, chunks, vecs = make_doc("https://a.com/x", ["persistent knowledge about owls", "other text"])
    store.replace_document(doc_id, chunks, vecs)
    script = (
        "import json,sys\n"
        "from app.vectorstore.chroma_client import ChromaStore\n"
        "s = ChromaStore(sys.argv[1], 'research_test', 'test-embed')\n"
        "hits = s.query(json.loads(sys.argv[2]), 1)\n"
        "print(json.dumps({'count': s.count(), 'top': hits[0].chunk_id, 'url': hits[0].metadata['source_url'],"
        " 'hash': s.get_content_hash(sys.argv[3])}))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script, str(path), json.dumps(fake_embed("owls knowledge")), doc_id],
        capture_output=True, text=True, cwd=ROOT, check=True,
    ).stdout.strip().splitlines()[-1]
    data = json.loads(out)
    assert data == {"count": 2, "top": chunks[0].chunk_id, "url": "https://a.com/x", "hash": chunks[0].content_hash}


def test_different_embedding_model_is_refused(path, store):
    with pytest.raises(EmbeddingModelMismatchError):
        ChromaStore(path, "research_test", "another-model")


def test_chroma_reset_is_disabled(store):
    with pytest.raises(Exception):
        store._client.reset()
    assert not any(hasattr(store, n) for n in ("reset", "delete_collection", "delete_document"))


def test_metadata_and_stable_ids(store):
    doc_id, chunks, vecs = make_doc("https://a.com/x", ["one", "two", "three"], title="My Title")
    assert store.replace_document(doc_id, chunks, vecs) == 3
    raw = store._collection.get(include=["metadatas", "documents"])
    assert sorted(raw["ids"]) == sorted(c.chunk_id for c in chunks)
    meta = store._collection.get(ids=[chunks[1].chunk_id], include=["metadatas"])["metadatas"][0]
    assert meta["source_url"] == "https://a.com/x" and meta["source_title"] == "My Title"
    assert meta["chunk_index"] == 1 and meta["chunk_total"] == 3 and meta["document_id"] == doc_id
    assert meta["content_hash"] == chunks[0].content_hash and meta["embedding_model"] == MODEL


def test_multiple_documents_accumulate_without_deleting_others(store):
    a = make_doc("https://a.com/x", ["alpha text", "alpha more"], title="A")
    b = make_doc("https://b.com/y", ["beta text", "beta more", "beta last"], title="B")
    store.replace_document(a[0], a[1], a[2])
    store.replace_document(b[0], b[1], b[2])
    assert store.count() == 5
    docs = {d.source_url: d for d in store.list_documents()}
    assert docs["https://a.com/x"].chunk_count == 2 and docs["https://b.com/y"].chunk_count == 3
    assert docs["https://b.com/y"].source_title == "B"


def test_reupsert_is_idempotent(store):
    doc_id, chunks, vecs = make_doc("https://a.com/x", ["one", "two"])
    for _ in range(3):
        store.replace_document(doc_id, chunks, vecs)
    assert store.count() == 2


def test_shrinking_document_removes_only_its_own_stale_chunks(store):
    other = make_doc("https://b.com/y", ["keep me", "keep me too"])
    store.replace_document(other[0], other[1], other[2])
    big = make_doc("https://a.com/x", ["c0", "c1", "c2", "c3", "c4"])
    store.replace_document(big[0], big[1], big[2])
    assert store.count() == 7
    small = make_doc("https://a.com/x", ["n0", "n1"], version="v2")
    store.replace_document(small[0], small[1], small[2])
    assert store.count() == 4
    assert {d.source_url: d.chunk_count for d in store.list_documents()} == {
        "https://a.com/x": 2, "https://b.com/y": 2}
    assert store.get_content_hash(small[0]) == small[1][0].content_hash


def test_get_content_hash_known_unknown_and_partial(store):
    doc_id, chunks, vecs = make_doc("https://a.com/x", ["one", "two", "three"])
    assert store.get_content_hash(doc_id) is None
    store.replace_document(doc_id, chunks, vecs)
    assert store.get_content_hash(doc_id) == chunks[0].content_hash
    store._collection.delete(ids=[chunks[2].chunk_id])  # simulate an interrupted write
    assert store.get_content_hash(doc_id) is None


def test_dimension_mismatch_on_write_and_query(store):
    a = make_doc("https://a.com/x", ["alpha"])
    store.replace_document(a[0], a[1], a[2])
    b = make_doc("https://b.com/y", ["beta"])
    with pytest.raises(VectorDimensionError):
        store.replace_document(b[0], b[1], [fake_embed("beta", 32)])
    assert store.count() == 1
    with pytest.raises(VectorDimensionError):
        store.query(fake_embed("alpha", 32), 1)


def test_write_validation(store):
    doc_id, chunks, vecs = make_doc("https://a.com/x", ["one", "two"])
    with pytest.raises(ValueError):
        store.replace_document(doc_id, [], [])
    with pytest.raises(ValueError):
        store.replace_document(doc_id, chunks, vecs[:1])
    with pytest.raises(ValueError):
        store.replace_document("doc_other", chunks, vecs)
    with pytest.raises(ValueError):
        store.replace_document(doc_id, [chunks[0], chunks[0]], [vecs[0], vecs[0]])
    assert store.count() == 0


def test_query_distance_semantics_and_ordering(store):
    doc_id, chunks, vecs = make_doc("https://a.com/x", ["red apple fruit", "blue ocean water", "green leaf plant"])
    store.replace_document(doc_id, chunks, vecs)
    hits = store.query(fake_embed("red apple fruit"), 3)
    assert hits[0].chunk_id == chunks[0].chunk_id and hits[0].distance < 1e-3
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)
    assert all(0.0 <= h.distance <= 2.0 for h in hits)
    assert hits[-1].distance > 0.9  # unrelated text is ~orthogonal (cosine distance ~1)


def test_query_filters_by_source_url(store):
    a = make_doc("https://a.com/x", ["shared topic words here"])
    b = make_doc("https://b.com/y", ["shared topic words here too"])
    c = make_doc("https://c.com/z", ["shared topic words again"])
    for d in (a, b, c):
        store.replace_document(*d)
    q = fake_embed("shared topic words")
    assert {h.metadata["source_url"] for h in store.query(q, 10)} == {"https://a.com/x", "https://b.com/y", "https://c.com/z"}
    assert [h.metadata["source_url"] for h in store.query(q, 10, source_urls=["https://b.com/y"])] == ["https://b.com/y"]
    both = store.query(q, 10, source_urls=["https://a.com/x", "https://c.com/z"])
    assert {h.metadata["source_url"] for h in both} == {"https://a.com/x", "https://c.com/z"}
    assert store.query(q, 10, source_urls=["https://nowhere.com/"]) == []
    assert store.query(q, 10, source_urls=[]) == []


def test_empty_store_and_oversized_n_results(store):
    assert store.query(fake_embed("anything"), 5) == []
    doc_id, chunks, vecs = make_doc("https://a.com/x", ["only one chunk"])
    store.replace_document(doc_id, chunks, vecs)
    assert len(store.query(fake_embed("chunk"), 50)) == 1
    with pytest.raises(ValueError):
        store.query(fake_embed("chunk"), 0)
