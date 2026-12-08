"""Test doubles for the LLM layer (no network)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, Optional, Union

from app.llm.base import LLMResponse
from tests import fakes

class FakeLLM:
    """Scripted ``LLMClient``: records prompts, returns canned or computed text."""

    def __init__(self, reply: Union[str, Callable[[str, str], str]] = "", *, truncated: bool = False,
                 error: Optional[Exception] = None) -> None:
        self.reply, self.truncated, self.error = reply, truncated, error
        self.calls: list[dict] = []

    def generate(self, *, system: str, user: str) -> LLMResponse:
        self.calls.append({"system": system, "user": user})
        if self.error:
            raise self.error
        text = self.reply(system, user) if callable(self.reply) else self.reply
        return LLMResponse(text=text, model="fake-gemini", truncated=self.truncated)


# Gemini-style error helpers (real SDK exception classes); names kept short for the tests.
g_rate_limit = fakes.rate_limit
g_daily_quota = fakes.daily_quota
g_overloaded = fakes.overloaded
g_server_error = fakes.server_error
g_auth = fakes.auth_error
g_permission_denied = fakes.permission_denied
g_bad_request = fakes.bad_request
g_not_found = fakes.not_found
g_connection = fakes.connection_error
g_timeout = fakes.timeout_error


def message(text="hi", finish="STOP", parts=None, blocked=None, model="gemini-test"):
    """A ``generate_content`` response as the SDK would return it."""
    if parts is None:
        parts = [SimpleNamespace(text=text, thought=None)]
    candidate = SimpleNamespace(finish_reason=SimpleNamespace(name=finish) if finish else None,
                                content=SimpleNamespace(parts=parts))
    return SimpleNamespace(candidates=[candidate],
                           prompt_feedback=SimpleNamespace(block_reason=blocked) if blocked else None,
                           usage_metadata=SimpleNamespace(prompt_token_count=11, candidates_token_count=7),
                           model_version=model)


class FakeGemini:
    """Mimics ``client.models.generate_content``; records what the application asked for."""

    def __init__(self, outcomes: Optional[list] = None) -> None:
        self.outcomes = list(outcomes or [message()])
        self.calls: list[dict] = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *, model, contents, config=None):
        thinking = getattr(config, "thinking_config", None)
        level = getattr(thinking, "thinking_level", None)
        self.calls.append({
            "model": model, "contents": contents, "system": getattr(config, "system_instruction", None),
            "max_tokens": getattr(config, "max_output_tokens", None), "temperature": getattr(config, "temperature", None),
            "thinking_level": getattr(level, "name", level), "thinking_budget": getattr(thinking, "thinking_budget", None),
        })
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


# ---------------------------------------------------------------------------
# A grounded "model" stand-in: answers ONLY from the <source> blocks in its
# prompt (extractive), cites them, and says "Not found..." when the sources do
# not share enough content words with the question. It lets end-to-end tests
# run many supported/unsupported questions through the real pipeline. It does
# NOT prove how the real Gemini models behave.
# ---------------------------------------------------------------------------
import re as _re

from app.llm.prompt_templates import NOT_FOUND_MESSAGE

_SRC = _re.compile(r'<source id="(\d+)" title="[^"]*" url="[^"]*">\n(.*?)\n</source>', _re.DOTALL)
_STOP = {"what", "who", "how", "when", "where", "which", "does", "this", "that", "with", "from", "have", "about", "there", "their"}


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in _re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOP}


def extractive_reply(system: str, user: str) -> str:
    question = _re.search(r"<question>\n(.*?)\n</question>", user, _re.DOTALL).group(1)
    q = _words(question)
    best, best_score = None, 0
    for number, text in _SRC.findall(user):
        for sentence in _re.split(r"(?<=[.!?])\s+", text):
            score = len(q & _words(sentence))
            if score > best_score:
                best, best_score = (number, sentence.strip()), score
    if best is None or best_score < 2:
        return NOT_FOUND_MESSAGE
    number, sentence = best
    return f"{sentence.rstrip('.')} [{number}]."


class ComputedGemini:
    """Fake Gemini SDK whose answers are computed from the prompt (extractive, grounded)."""

    def __init__(self, reply_fn=extractive_reply) -> None:
        self.calls: list[dict] = []
        self._fn = reply_fn
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "system": getattr(config, "system_instruction", None),
                           "max_tokens": getattr(config, "max_output_tokens", None)})
        return message(self._fn(getattr(config, "system_instruction", ""), contents), model=model)
