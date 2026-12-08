"""Extract readable, structure-preserving text from HTML.

Removes scripts/styles/navigation/ads/cookie banners/hidden elements, prefers
the main content region, and keeps headings (``#``), list items (``- ``),
table rows (`` | ``-joined) and code (fenced).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Union

from bs4 import BeautifulSoup
from bs4.element import NavigableString, PreformattedString, Tag

from app.ingestion.errors import ParsingError

_REMOVE_TAGS = [
    "script", "style", "noscript", "template", "iframe", "svg", "canvas", "nav",
    "footer", "aside", "form", "button", "select", "dialog", "object", "embed", "link", "meta",
]
_REMOVE_ROLES = {"navigation", "banner", "contentinfo", "complementary", "dialog", "alertdialog", "search"}
_JUNK_TOKENS = {
    "ad", "ads", "advert", "advertisement", "adsbygoogle", "sponsored", "cookie", "cookies",
    "consent", "popup", "newsletter", "breadcrumb", "breadcrumbs", "sidebar", "share", "social",
}
_PROTECTED = {"html", "body", "main", "article"}
_HEADINGS = {f"h{i}": i for i in range(1, 7)}
_BLOCKS = {
    "p", "div", "section", "article", "main", "header", "ul", "ol", "blockquote", "table",
    "thead", "tbody", "tfoot", "caption", "dl", "dt", "dd", "figure", "figcaption", "hr",
    "address", "details", "summary", "fieldset",
}
_MAIN_MIN_SHARE = 0.25
_WRAPPER_SHARE = 0.5  # an element holding more of the page than this is layout, not a widget


@dataclass(frozen=True)
class ExtractedDocument:
    """Title and structured plain text of a page (before cleaning)."""

    title: Optional[str]
    text: str


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _is_noise(el: Tag, body_len: int) -> bool:
    if el.name in _PROTECTED:
        return False
    attrs = el.attrs or {}
    if "hidden" in attrs or str(attrs.get("aria-hidden", "")).lower() == "true":
        return True
    style = str(attrs.get("style", "")).replace(" ", "").lower()
    if "display:none" in style or "visibility:hidden" in style:
        return True
    if str(attrs.get("role", "")).lower() in _REMOVE_ROLES:
        return True
    classes = attrs.get("class") or []
    if isinstance(classes, str):
        classes = [classes]
    raw = " ".join(classes) + " " + str(attrs.get("id", ""))
    tokens = {t for t in re.split(r"[^a-z0-9]+", raw.lower()) if t}
    if not (tokens & _JUNK_TOKENS):
        return False
    # Never drop a layout wrapper (e.g. "has-sidebar"): it contains the article
    # or holds most of the page's text, unlike a real ad/sidebar widget.
    if el.find(["article", "main", "h1"]) is not None:
        return False
    return len(el.get_text(" ", strip=True)) <= _WRAPPER_SHARE * body_len


def _strip_noise(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(_REMOVE_TAGS):
        tag.decompose()
    body_len = len((soup.body or soup).get_text(" ", strip=True)) or 1
    doomed = [el for el in soup.find_all(True) if _is_noise(el, body_len)]
    for el in doomed:
        if not getattr(el, "decomposed", False):
            el.decompose()


def _extract_title(soup: BeautifulSoup) -> Optional[str]:
    candidates: list[str] = []
    if soup.title:
        candidates.append(soup.title.get_text(" "))
    og = soup.find("meta", attrs={"property": "og:title"})
    if isinstance(og, Tag):
        candidates.append(str(og.get("content", "")))
    h1 = soup.find("h1")
    if h1:
        candidates.append(h1.get_text(" "))
    for c in candidates:
        title = _collapse(c)
        if title:
            return title[:300]
    return None


def _select_root(soup: BeautifulSoup) -> Tag:
    body = soup.body or soup
    body_len = len(body.get_text(" ", strip=True)) or 1
    candidates: list[Tag] = []
    main = soup.find("main") or soup.find(attrs={"role": "main"})
    if isinstance(main, Tag):
        candidates.append(main)
    articles = soup.find_all("article")
    if len(articles) == 1:
        candidates.append(articles[0])
    for cand in candidates:
        if len(cand.get_text(" ", strip=True)) >= _MAIN_MIN_SHARE * body_len:
            return cand
    return body  # type: ignore[return-value]


class _Walker:
    """Single pass over the DOM producing text blocks."""

    def __init__(self) -> None:
        self.blocks: list[str] = []
        self._buf: list[str] = []
        self._prefix = ""

    def _flush(self) -> None:
        text = _collapse("".join(self._buf))
        self._buf = []
        if text:
            self.blocks.append(self._prefix + text)
            self._prefix = ""

    def walk(self, node: Tag) -> None:
        for child in node.children:
            if isinstance(child, PreformattedString):
                continue  # comments, doctype, CDATA
            if isinstance(child, NavigableString):
                self._buf.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name in _HEADINGS:
                self._flush()
                text = _collapse(child.get_text(" "))
                if text:
                    self.blocks.append("#" * _HEADINGS[name] + " " + text)
            elif name == "pre":
                self._flush()
                code = child.get_text().strip("\n")
                if code.strip():
                    self.blocks.append("```\n" + code + "\n```")
            elif name == "tr":
                self._flush()
                cells = [_collapse(c.get_text(" ")) for c in child.find_all(["th", "td"])]
                row = " | ".join(c for c in cells if c)
                if row:
                    self.blocks.append(row)
            elif name == "li":
                self._flush()
                self._prefix = "- "
                self.walk(child)
                self._flush()
                self._prefix = ""
            elif name == "br":
                self._buf.append(" ")
            elif name in _BLOCKS:
                self._flush()
                self.walk(child)
                self._flush()
            else:  # inline element
                self.walk(child)

    def result(self) -> str:
        self._flush()
        return "\n\n".join(self.blocks)


def extract_content(html: Union[bytes, str]) -> ExtractedDocument:
    """Parse ``html`` and return its title and structured text.

    Raises:
        ParsingError: if the markup cannot be processed.
    """
    try:
        soup = BeautifulSoup(html, "html.parser")
        title = _extract_title(soup)
        _strip_noise(soup)
        walker = _Walker()
        walker.walk(_select_root(soup))
        return ExtractedDocument(title=title, text=walker.result())
    except RecursionError:
        raise ParsingError("Page markup is nested too deeply to parse.") from None
    except Exception:
        raise ParsingError("The page could not be parsed as HTML.") from None
