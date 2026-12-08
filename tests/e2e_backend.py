"""Backend process for the n8n end-to-end test.

The real FastAPI app, real Chroma, real SQLite and the real ingestion/indexing pipeline; only the outside
world is faked (embeddings, LLM, web pages served from memory). Started with::

    python -m uvicorn tests.e2e_backend:create_app --factory
"""
from __future__ import annotations

import time

from app.api.dependencies import build_container
from app.config.settings import Settings
from app.embeddings.embedding_service import EmbeddingService
from app.main import create_app as _create_app
from tests.api_env import ValidatingLoader
from tests.fakes import FakeGeminiClient
from tests.fakes_llm import FakeLLM, extractive_reply


def _page(title: str, sentence: str) -> str:
    body = " ".join([sentence] * 14)
    return f"<html><head><title>{title}</title></head><body><main><h1>{title}</h1><p>{body}</p></main></body></html>"


PAGES = {
    "https://example.com/article-1": _page("Article One", "The Eiffel Tower is 330 metres tall and was completed in 1889."),
    "https://example.com/article-2": _page("Article Two", "Honey bees communicate through a waggle dance to share food locations."),
    "https://example.com/slow": _page("Slow Page", "This page is deliberately slow to fetch for the timeout test."),
}


class SlowLoader(ValidatingLoader):
    def load(self, url):
        if url.endswith("/slow"):
            time.sleep(4)
        return super().load(url)


def create_app():
    settings = Settings(_env_file=None)  # keys and paths come from the environment set by the test
    embedder = EmbeddingService(FakeGeminiClient(), model="test-embed", sleep=lambda s: None)
    container = build_container(settings, embedder=embedder, llm=FakeLLM(extractive_reply), loader=SlowLoader(PAGES))
    return _create_app(settings, container)
