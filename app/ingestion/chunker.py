"""Split text into overlapping, boundary-aware chunks.

Character-based windows of at most ``chunk_size`` characters. The end of each
window is moved back to the best natural boundary found in its second half
(paragraph, line, sentence, clause, word) and the next window starts
``chunk_overlap`` characters before that end, snapped forward to a word start,
so chunks never begin mid-word (except for single tokens longer than a window).
"""
from __future__ import annotations

_BOUNDARIES = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Return overlapping chunks of ``text`` (empty list for blank text).

    Raises:
        ValueError: for non-positive ``chunk_size`` or an invalid overlap.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
    text = text.strip()
    n = len(text)
    if n == 0:
        return []
    if n <= chunk_size:
        return [text]

    min_len = max(chunk_overlap + 1, chunk_size // 2)  # guarantees forward progress
    chunks: list[str] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            floor = start + min_len
            for sep in _BOUNDARIES:
                idx = text.rfind(sep, floor, end)
                if idx != -1:
                    end = idx + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        nxt = max(end - chunk_overlap, start + 1)
        if not text[nxt - 1].isspace():  # snap forward to the next word start
            while nxt < end and not text[nxt].isspace():
                nxt += 1
            while nxt < end and text[nxt].isspace():
                nxt += 1
        start = max(nxt, start + 1)
    return chunks
