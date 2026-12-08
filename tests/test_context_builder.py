from app.ingestion.chunker import chunk_text
from app.services.context_builder import PASSAGE_SEPARATOR, build_contexts
from app.vectorstore.retriever import RetrievedChunk


def rc(cid, url, text, dist=0.3, idx=0, title="T"):
    return RetrievedChunk(chunk_id=cid, document_id="d_" + url, content=text, source_url=url,
                          source_title=title, chunk_index=idx, distance=dist, similarity=1 - dist)


def test_sources_numbered_per_page_by_best_distance():
    chunks = [rc("b1", "https://b.com", "bee text one", 0.5, 0, "Bees"), rc("a1", "https://a.com", "owl text", 0.2, 0, "Owls"),
              rc("b2", "https://b.com", "bee text two", 0.1, 3, "Bees")]
    b = build_contexts(chunks, 10_000)
    assert [(s.number, s.url, s.title) for s in b.sources] == [(1, "https://b.com", "Bees"), (2, "https://a.com", "Owls")]
    assert b.sources[0].chunk_ids == ("b1", "b2") and b.sources[0].best_distance == 0.1
    assert PASSAGE_SEPARATOR in b.sources[0].text  # non-adjacent chunks stay separate
    assert b.used_chunk_ids == {"a1", "b1", "b2"}


def test_duplicate_chunks_are_not_sent_twice():
    chunks = [rc("c1", "https://a.com", "Same   text\nhere", 0.2), rc("c1", "https://a.com", "Same text here", 0.2),
              rc("c2", "https://a.com", "same TEXT here", 0.3, 1), rc("c3", "https://b.com", "same text here", 0.4)]
    b = build_contexts(chunks, 10_000)
    assert b.skipped == {"c1": "duplicate", "c2": "duplicate"} or set(b.skipped.values()) == {"duplicate"}
    assert len([c for s in b.sources for c in s.chunk_ids]) == 2  # one per page; other page keeps its own attribution
    assert {s.url for s in b.sources} == {"https://a.com", "https://b.com"}


def test_adjacent_overlapping_chunks_are_merged_without_repeating_overlap():
    text = " ".join(f"word{i:03d}" for i in range(200))
    pieces = chunk_text(text, 300, 80)
    chunks = [rc(f"c{i}", "https://a.com", p, 0.2 + i * 0.01, i) for i, p in enumerate(pieces[:3])]
    merged = build_contexts(chunks, 10_000).sources[0].text
    assert PASSAGE_SEPARATOR not in merged
    words = merged.split()
    assert len(words) == len(set(words))  # no word repeated -> overlap trimmed
    assert merged.startswith(pieces[0]) and words == [f"word{i:03d}" for i in range(len(words))]


def test_context_budget_drops_least_relevant_first_but_keeps_one():
    chunks = [rc("far", "https://c.com", "x" * 80, 0.9), rc("near", "https://a.com", "y" * 80, 0.1),
              rc("mid", "https://b.com", "z" * 80, 0.5)]
    b = build_contexts(chunks, 170)
    assert b.used_chunk_ids == {"near", "mid"} and b.skipped == {"far": "context_budget"}
    tiny = build_contexts(chunks, 10)
    assert tiny.used_chunk_ids == {"near"}  # always at least the best chunk


def test_title_falls_back_to_url_and_whitespace_collapsed():
    b = build_contexts([rc("c", "https://a.com", "text", title="  Multi \n line  ")], 100)
    assert b.sources[0].title == "Multi line"
    assert build_contexts([rc("c", "https://a.com", "text", title="")], 100).sources[0].title == "https://a.com"


def test_empty_input():
    b = build_contexts([], 100)
    assert b.sources == [] and b.used_chunk_ids == set()
