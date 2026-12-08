import pytest

from app.ingestion.errors import HTTPStatusError, InvalidURLError
from app.ingestion.ingestion_service import IngestionService, make_chunk_id, make_document_id
from app.ingestion.registry import InMemoryDocumentRegistry
from app.ingestion.url_loader import LoadedPage

BODY = " ".join(f"Sentence number {i} talks about topic alpha." for i in range(120))


def page_html(title="Doc Title", body=BODY):
    return f"<html><head><title>{title}</title></head><body><main><h1>{title}</h1><p>{body}</p></main></body></html>"


class FakeLoader:
    def __init__(self, pages):
        self.pages = pages  # url -> html | Exception | (final_url, html)
        self.calls = []

    def load(self, url):
        self.calls.append(url)
        value = self.pages[url]
        if isinstance(value, Exception):
            raise value
        final, html = value if isinstance(value, tuple) else (url, value)
        return LoadedPage(url, final, 200, "text/html", html.encode(), ())


def svc(pages, registry=None, **kw):
    return IngestionService(loader=FakeLoader(pages), chunk_size=400, chunk_overlap=80, registry=registry, **kw)


def test_new_document_has_complete_chunk_metadata():
    res = svc({"https://example.com/a": page_html()}).ingest_url("https://example.com/a")
    assert res.status == "new" and res.chunk_count == len(res.chunks) > 1
    for i, c in enumerate(res.chunks):
        assert c.chunk_index == i and c.chunk_id == make_chunk_id(res.document_id, i)
        assert c.source_url == "https://example.com/a" and c.source_title == "Doc Title"
        assert c.document_id == res.document_id and c.content.strip() and c.ingested_at
        assert c.content_hash == res.content_hash and len(c.content) <= 400


def test_ids_are_deterministic_and_stable_across_url_variants():
    variants = [
        "https://example.com/a", "HTTPS://EXAMPLE.com/a/", "https://example.com/a#section",
        "https://example.com/a?utm_source=x",
    ]
    ids, chunk_ids = set(), set()
    for v in variants:
        res = svc({v: page_html()}).ingest_url(v)
        ids.add(res.document_id)
        chunk_ids.add(tuple(c.chunk_id for c in res.chunks))
    assert len(ids) == 1 and len(chunk_ids) == 1
    assert make_document_id("https://example.com/a") in ids


def test_different_urls_get_different_ids():
    s = svc({"https://example.com/a": page_html(), "https://example.com/b": page_html()})
    assert s.ingest_url("https://example.com/a").document_id != s.ingest_url("https://example.com/b").document_id


def test_unchanged_detected_via_registry_and_force_reindexes():
    reg = InMemoryDocumentRegistry()
    s = svc({"https://example.com/a": page_html()}, registry=reg)
    first = s.ingest_url("https://example.com/a")
    assert first.status == "new"
    assert s.ingest_url("https://example.com/a").status == "new"  # service never writes the registry itself
    reg.mark_indexed(first.document_id, first.content_hash)
    again = s.ingest_url("https://example.com/a")
    assert again.status == "unchanged" and again.chunks == [] and again.content_hash == first.content_hash
    forced = s.ingest_url("https://example.com/a", force=True)
    assert forced.status == "updated" and forced.chunk_count == first.chunk_count


def test_changed_content_is_updated_with_same_document_id():
    reg = InMemoryDocumentRegistry()
    pages = {"https://example.com/a": page_html()}
    s = svc(pages, registry=reg)
    first = s.ingest_url("https://example.com/a")
    reg.mark_indexed(first.document_id, first.content_hash)
    pages["https://example.com/a"] = page_html(body=BODY + " A brand new closing paragraph appears.")
    second = s.ingest_url("https://example.com/a")
    assert second.status == "updated" and second.document_id == first.document_id
    assert second.content_hash != first.content_hash


def test_redirect_final_url_is_the_source_of_truth():
    s = svc({"http://example.com/old": ("https://www.example.com/new/", page_html())})
    res = s.ingest_url("http://example.com/old")
    assert res.source_url == "https://www.example.com/new"
    assert res.requested_url == "http://example.com/old"


def test_title_falls_back_to_hostname():
    html = f"<html><body><main><p>{BODY}</p></main></body></html>"
    assert svc({"https://example.com/a": html}).ingest_url("https://example.com/a").source_title == "example.com"


def test_empty_page_fails_with_code():
    s = svc({"https://example.com/e": "<html><body><script>app()</script></body></html>"})
    res = s.ingest_url("https://example.com/e")
    assert res.status == "failed" and res.error_code == "empty_content" and res.chunks == []


def test_loader_errors_become_failed_results_with_codes():
    s = svc({"https://example.com/x": HTTPStatusError("Server returned HTTP 404.", 404),
             "https://example.com/y": InvalidURLError("bad")})
    assert s.ingest_url("https://example.com/x").error_code == "http_error"
    assert s.ingest_url("https://example.com/y").error_code == "invalid_url"


def test_unexpected_errors_are_contained_and_generic():
    s = svc({"https://example.com/z": RuntimeError("secret /etc/shadow detail")})
    res = s.ingest_url("https://example.com/z")
    assert res.status == "failed" and res.error_code == "unexpected_error"
    assert "shadow" not in res.error_message


def test_batch_partial_failure_and_duplicates():
    pages = {
        "https://example.com/a": page_html("A"), "https://example.com/b": page_html("B"),
        "https://example.com/bad": HTTPStatusError("Server returned HTTP 500.", 500),
        "https://other.com/alias": ("https://example.com/a", page_html("A")),
    }
    s = svc(pages)
    batch = s.ingest_urls([
        "https://example.com/a", "https://example.com/a/", "https://example.com/b",
        "https://example.com/bad", "https://other.com/alias", "not a url",
    ])
    statuses = [r.status for r in batch.results]
    assert statuses == ["new", "skipped_duplicate", "new", "failed", "skipped_duplicate", "failed"]
    assert (batch.total_urls, batch.successful, batch.failed, batch.skipped) == (6, 2, 2, 2)
    assert batch.status == "partial"
    assert s._loader.calls.count("https://example.com/a") == 1  # duplicate never refetched


def test_batch_all_ok_all_failed_and_limits():
    ok = svc({"https://example.com/a": page_html()})
    assert ok.ingest_urls(["https://example.com/a"]).status == "completed"
    bad = svc({})
    assert bad.ingest_urls(["ftp://x.com", "nope"]).status == "failed"
    with pytest.raises(ValueError):
        ok.ingest_urls([])
    with pytest.raises(ValueError):
        svc({}, max_urls_per_request=2).ingest_urls(["https://a.com", "https://b.com", "https://c.com"])


def test_result_serialisation_excludes_chunks_but_keeps_metadata():
    res = svc({"https://example.com/a": page_html()}).ingest_url("https://example.com/a")
    dumped = res.model_dump()
    assert "chunks" not in dumped and dumped["chunk_count"] == len(res.chunks)
    assert res.chunks  # still available in-process for the indexer


def test_invalid_chunk_config_rejected():
    with pytest.raises(ValueError):
        IngestionService(loader=FakeLoader({}), chunk_size=100, chunk_overlap=100)
