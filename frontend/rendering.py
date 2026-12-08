"""Pure helpers for safe display (no Streamlit imports: easy to unit test).

Model output derives from untrusted webpages, so it is never rendered as HTML
and is stripped of markdown that could make the browser fetch or link to
arbitrary URLs (images, inline links). Real source links are built here from
backend-supplied titles/URLs only, and only for http(s).
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Iterable, Optional
from urllib.parse import urlsplit

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\((?:[^()]|\([^)]*\))*\)")
_URL_SPLIT = re.compile(r"[\s,;]+")
_STATUS = {
    "new": ("\u2705", "Added"),
    "updated": ("\U0001f504", "Updated"),
    "unchanged": ("\u2714\ufe0f", "Already up to date"),
    "skipped_duplicate": ("\u23ed\ufe0f", "Duplicate (skipped)"),
    "failed": ("\u274c", "Failed"),
}


def parse_urls(text: str) -> list[str]:
    """Split pasted text into URLs (newline/space/comma separated), de-duplicated in order."""
    seen: dict[str, None] = {}
    for token in _URL_SPLIT.split(text or ""):
        token = token.strip().strip("<>\"'")
        if token:
            seen.setdefault(token, None)
    return list(seen)


def sanitize_markdown(text: str) -> str:
    """Make untrusted text safe for ``st.markdown`` (no images/links, no LaTeX surprises)."""
    text = _IMAGE.sub("", text or "")
    text = _LINK.sub(r"\1", text)
    return text.replace("$", "\\$")


def _is_http(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.netloc) and not re.search(r"\s", url)


def escape_markdown(label: str) -> str:
    return re.sub(r"([\\\[\]`*_<>$])", r"\\\1", " ".join(label.split()))


def safe_link(label: str, url: str) -> str:
    """Markdown link for http(s) URLs, otherwise just the escaped label."""
    label = escape_markdown(label) or escape_markdown(url)
    if not _is_http(url):
        return label
    return f"[{label}]({url.replace('(', '%28').replace(')', '%29')})"


def source_lines(sources: Iterable[dict[str, Any]]) -> list[str]:
    """One markdown line per cited source: ``[n] Title \u2014 original URL`` (both clickable)."""
    lines = []
    for s in sources:
        url = str(s.get("url", ""))
        shown = url if len(url) <= 70 else url[:69] + "\u2026"
        lines.append(f"**[{int(s.get('number', 0))}]** {safe_link(str(s.get('title', '')), url)} \u2014 {safe_link(shown, url)}")
    return lines


def status_label(status: str) -> tuple[str, str]:
    return _STATUS.get(status, ("\u2022", status))


def format_date(iso: Optional[str]) -> str:
    if not iso:
        return ""
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %Y")
    except ValueError:
        return iso


def truncate(text: str, limit: int) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "\u2026"


def host_of(url: str) -> str:
    try:
        return urlsplit(url).hostname or url
    except ValueError:
        return url
