import pytest

from app.ingestion.chunker import chunk_text


def words(n):
    return " ".join(f"w{i:04d}" for i in range(n))


def shared_overlap(a: str, b: str) -> int:
    for k in range(min(len(a), len(b)), 0, -1):
        if a.endswith(b[:k]):
            return k
    return 0


def test_short_and_empty():
    assert chunk_text("") == [] and chunk_text("  \n ") == []
    assert chunk_text("hello", 100, 10) == ["hello"]


def test_chunk_sizes_and_overlap():
    text = words(600)
    chunks = chunk_text(text, 300, 60)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert shared_overlap(a, b) >= 60 - 8  # at most one word lost to word-snapping


def test_no_text_lost_and_no_mid_word_splits():
    text = words(400)
    chunks = chunk_text(text, 200, 40)
    assert {w for c in chunks for w in c.split()} == set(text.split())
    valid = set(text.split())
    assert all(w in valid for c in chunks for w in c.split())


def test_prefers_paragraph_boundaries():
    para = ("sentence one is here. " * 8).strip()
    text = "\n\n".join([para] * 4)
    chunks = chunk_text(text, 400, 50)
    assert chunks[0].endswith("here.")


def test_long_unbroken_token_is_hard_split():
    chunks = chunk_text("x" * 2500, 1000, 100)
    assert all(len(c) <= 1000 for c in chunks)
    assert sum(len(c) for c in chunks) >= 2500


@pytest.mark.parametrize("size,overlap", [(10, 9), (10, 0), (50, 25), (7, 3), (1000, 999)])
def test_always_terminates_with_progress(size, overlap):
    chunks = chunk_text(words(300), size, overlap)
    assert chunks and all(len(c) <= size for c in chunks)


def test_unicode_text():
    text = " ".join(["日本語のテキスト", "Ünïcödé", "emoji🙂"] * 100)
    assert all(len(c) <= 120 for c in chunk_text(text, 120, 20))


def test_invalid_parameters():
    for size, overlap in [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)]:
        with pytest.raises(ValueError):
            chunk_text("abc", size, overlap)


def test_deterministic():
    text = words(500)
    assert chunk_text(text, 300, 50) == chunk_text(text, 300, 50)
