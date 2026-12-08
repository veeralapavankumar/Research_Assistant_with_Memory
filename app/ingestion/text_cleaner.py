"""Normalise extracted text while preserving structure.

* Unicode NFC, CRLF -> LF, zero-width/soft-hyphen/control characters removed,
  exotic spaces (NBSP etc.) become plain spaces.
* Prose: runs of spaces/tabs collapse, lines are stripped, consecutive
  duplicate lines (typical menu leftovers) are dropped, 3+ blank lines -> 1.
* Fenced code blocks (```...```) are kept verbatim (only trailing whitespace
  trimmed) so indentation in technical pages survives.
"""
from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ODD_SPACE = re.compile(r"[^\S\n\t]")
_FENCE = re.compile(r"(```.*?```)", re.DOTALL)


def _base(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_ZERO_WIDTH)
    text = _CONTROL.sub("", text)
    return _ODD_SPACE.sub(" ", text)


def _clean_prose(segment: str) -> str:
    lines: list[str] = []
    previous = None
    for raw in segment.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if line and line == previous:
            continue
        lines.append(line)
        if line:
            previous = line
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


def clean_text(text: str) -> str:
    """Return normalised text (idempotent)."""
    if not text:
        return ""
    pieces: list[str] = []
    for segment in _FENCE.split(_base(text)):
        if segment.startswith("```") and segment.endswith("```") and len(segment) >= 6:
            pieces.append("\n".join(line.rstrip() for line in segment.split("\n")))
        else:
            pieces.append(_clean_prose(segment))
    return re.sub(r"\n{3,}", "\n\n", "".join(pieces)).strip()
