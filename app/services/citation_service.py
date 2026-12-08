"""Extract, validate and format citations in a model answer.

What is guaranteed (deterministic checks)
-----------------------------------------
* Every ``[n]`` left in the answer maps to a source that was actually sent to
  the model, and therefore to its retrieved chunk ids and original URL.
  Unknown numbers are removed (and reported); grouped markers such as
  ``[1, 7]`` keep only valid numbers.
* An answer without any valid citation is not trusted and is replaced by
  ``"Not found in the provided sources."``. So is an answer that starts with
  that phrase (anything after it is discarded: it could only be outside
  knowledge).
* URLs written inline that are not one of the supplied source URLs are removed.
* Citations are renumbered ``[1]..[k]`` by first appearance and the
  ``Sources:`` list is generated here, from supplied data only.

What is only a heuristic
------------------------
Whether a cited page really *substantiates* a sentence cannot be verified
without understanding the text. ``warnings`` flags cited sentences containing
numbers that do not occur in the cited text, or whose content words barely
overlap with it. Warnings never edit the answer; treat them as "check this",
not as proof either way. Paraphrase, number words ("three") and synonyms can
trigger false alarms.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from app.llm.prompt_templates import NOT_FOUND_MESSAGE
from app.services.context_builder import SourceContext

_MARKER = re.compile(r"(\s*)\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_SINGLE = re.compile(r"\[(\d+)\]")
_URL = re.compile(r"https?://[^\s<>\"'\]]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"\u201c(])|\n+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[a-z][a-z'-]{3,}")
_STOPWORDS = frozenset(
    "about above after again also because been before being between both could does doing down during each "
    "from have having here into more most much only other over same should since some such than that their "
    "them then there these they this those through under until very were what when where which while will "
    "with would your".split()
)
_MIN_WORDS_FOR_OVERLAP = 4
_MIN_OVERLAP_SHARE = 0.35


class SourceCitation(BaseModel):
    """A source actually cited in the final answer."""

    number: int
    title: str
    url: str
    chunk_ids: list[str] = Field(default_factory=list)
    best_distance: float


class ProcessedAnswer(BaseModel):
    """Validated answer plus citation bookkeeping."""

    answer: str
    found: bool
    cited_sources: list[SourceCitation] = Field(default_factory=list)
    sources_text: str = ""
    invalid_citations: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    reason: Optional[str] = None  # why the answer is "not found" (None when found)


def _stem(word: str) -> str:
    return re.sub(r"(ing|ed|es|s|ly)$", "", word) if len(word) > 5 else word


def _content_words(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOPWORDS]


def _numbers(text: str) -> list[str]:
    return [n.replace(",", "") for n in _NUMBER.findall(text)]


class CitationService:
    """Validate citations against the sources that were sent to the model."""

    def process(self, raw_answer: str, sources: Sequence[SourceContext]) -> ProcessedAnswer:
        text = (raw_answer or "").strip()
        if not text:
            return self._not_found("empty_answer")
        if self._is_not_found(text):
            return self._not_found("model_not_found")

        known = {s.number: s for s in sources}
        warnings: list[str] = []
        text = self._strip_unknown_urls(text, {s.url for s in sources}, warnings)

        invalid: list[int] = []

        def fix(match: re.Match[str]) -> str:
            numbers = [int(n) for n in re.split(r"\s*[,;]\s*", match.group(2))]
            valid = list(dict.fromkeys(n for n in numbers if n in known))
            invalid.extend(n for n in numbers if n not in known)
            if not valid:
                return ""  # drop the marker together with the space before it
            return match.group(1) + "".join(f"[{n}]" for n in valid)

        text = _MARKER.sub(fix, text).strip()
        invalid = sorted(set(invalid))
        if invalid:
            warnings.append(f"Removed citation(s) that do not match any provided source: {invalid}")

        order: list[int] = []
        for m in _SINGLE.finditer(text):
            n = int(m.group(1))
            if n in known and n not in order:
                order.append(n)
        if not order:
            result = self._not_found("no_valid_citations", invalid)
            result.warnings = warnings + ["The model answered without any valid citation, so the answer was discarded."]
            return result

        mapping = {old: new for new, old in enumerate(order, start=1)}
        text = _SINGLE.sub(lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping else m.group(0), text)
        cited = [dataclasses.replace(known[old], number=new) for old, new in mapping.items()]
        warnings.extend(self._support_warnings(text, {c.number: c for c in cited}))

        return ProcessedAnswer(
            answer=text,
            found=True,
            cited_sources=[self._public(c) for c in cited],
            sources_text=self.format_sources(cited),
            invalid_citations=invalid,
            warnings=warnings,
        )

    @staticmethod
    def format_sources(cited: Sequence[SourceContext | SourceCitation]) -> str:
        """``Sources:`` block built only from supplied titles and URLs."""
        lines = [f"[{c.number}] {' '.join(c.title.split())} \u2014 {c.url}" for c in cited]
        return "Sources:\n" + "\n".join(lines) if lines else ""

    # ------------------------------------------------------------------
    @staticmethod
    def _is_not_found(text: str) -> bool:
        cleaned = text.strip().strip("\"'`*_ \u201c\u201d").casefold()
        return cleaned.startswith(NOT_FOUND_MESSAGE.casefold().rstrip("."))

    @staticmethod
    def _not_found(reason: str, invalid: Optional[list[int]] = None) -> ProcessedAnswer:
        return ProcessedAnswer(answer=NOT_FOUND_MESSAGE, found=False, reason=reason, invalid_citations=invalid or [])

    @staticmethod
    def _public(source: SourceContext) -> SourceCitation:
        return SourceCitation(
            number=source.number, title=source.title, url=source.url,
            chunk_ids=list(source.chunk_ids), best_distance=source.best_distance,
        )

    @staticmethod
    def _strip_unknown_urls(text: str, allowed: set[str], warnings: list[str]) -> str:
        removed: list[str] = []

        def check(match: re.Match[str]) -> str:
            raw = match.group(0)
            url = raw.rstrip(".,;:!?)")
            if url in allowed:
                return raw
            removed.append(url)
            return raw[len(url):]  # keep trailing punctuation

        text = _URL.sub(check, text)
        if removed:
            # Count only: the removed URLs are model/webpage-controlled and must not be echoed back.
            warnings.append(f"Removed {len(removed)} URL(s) that were not among the provided sources.")
        return re.sub(r"[ \t]{2,}", " ", text)

    @staticmethod
    def _support_warnings(text: str, cited: dict[int, SourceContext]) -> list[str]:
        warnings: list[str] = []
        for sentence in _SENTENCE.split(text):
            numbers = [int(n) for n in _SINGLE.findall(sentence)]
            if not numbers:
                continue
            body = _SINGLE.sub(" ", sentence)
            evidence = " ".join(cited[n].text for n in numbers if n in cited)
            snippet = " ".join(body.split())[:120]
            evidence_numbers = set(_numbers(evidence))
            missing = [n for n in _numbers(body) if n not in evidence_numbers]
            if missing:
                warnings.append(
                    f"Possibly unsupported (numbers {missing} not found in the cited source text): {snippet}"
                )
                continue
            words = _content_words(body)
            if len(words) >= _MIN_WORDS_FOR_OVERLAP:
                evidence_words = set(_content_words(evidence))
                share = sum(w in evidence_words for w in words) / len(words)
                if share < _MIN_OVERLAP_SHARE:
                    warnings.append(
                        f"Possibly unsupported (low wording overlap with the cited source text): {snippet}"
                    )
        return warnings
