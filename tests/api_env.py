"""Shared factory: real FastAPI app + Chroma + SQLite, fake embeddings/LLM/loader."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.dependencies import build_container
from app.embeddings.embedding_service import EmbeddingService
from app.main import create_app
from tests.fakes import FakeGeminiClient
from tests.fakes_llm import FakeLLM, extractive_reply
from app.ingestion.errors import HTTPStatusError
from app.ingestion.url_loader import validate_url_syntax
from tests.test_ingestion_service import FakeLoader


class ValidatingLoader(FakeLoader):
    """Like the real loader: validates the URL first, unknown pages are HTTP 404."""

    def load(self, url):
        validate_url_syntax(url)
        if url not in self.pages:
            raise HTTPStatusError("Server returned HTTP 404.", 404)
        return super().load(url)

EIFFEL_HTML = ("<html><head><title>Eiffel Tower</title></head><body><main><h1>Eiffel Tower</h1><p>"
               + " ".join(["The Eiffel Tower is 330 metres tall and was completed in 1889."] * 12)
               + " The Eiffel Tower was designed by the engineering company of Gustave Eiffel.</p></main></body></html>")
BEES_HTML = ("<html><head><title>Bee Facts</title></head><body><main><p>"
             + " ".join(["Honey bees communicate through a waggle dance to share food locations."] * 12)
             + "</p></main></body></html>")
PAGES = {"https://a.com/eiffel": EIFFEL_HTML, "https://c.com/bees": BEES_HTML}


class ApiEnv:
    """``sdk_standin``: route embeddings AND answers through the REAL Gemini SDK into a stand-in server."""

    def __init__(self, tmp_path, settings, llm=None, pages=None, sdk_standin=None):
        self.settings = settings.model_copy(update={
            "chroma_persist_directory": tmp_path / "chroma", "sessions_db_path": tmp_path / "sessions.db",
            "similarity_threshold": 0.75, "chunk_size": 400, "chunk_overlap": 80})
        self.gemini = FakeGeminiClient()
        self.standin = sdk_standin
        self.llm = llm or (None if sdk_standin else FakeLLM(extractive_reply))
        self.pages = dict(PAGES if pages is None else pages)
        self.boot()

    def boot(self):  # (re)build everything over the same files = application restart
        if self.standin is not None:
            from app.llm.gemini_client import GeminiClient
            from tests.gemini_transport import standin_client
            key = self.settings.gemini_api_key.get_secret_value()  # the key from settings, exactly as production uses it
            embedder = EmbeddingService.from_settings(self.settings, client=standin_client(self.standin, key), sleep=lambda s: None)
            llm = self.llm or GeminiClient.from_settings(self.settings, client=standin_client(self.standin, key), sleep=lambda s: None)
        else:
            embedder = EmbeddingService(self.gemini, model="test-embed", sleep=lambda s: None)
            llm = self.llm
        self.container = build_container(self.settings, embedder=embedder, llm=llm, loader=ValidatingLoader(self.pages))
        self.client = TestClient(create_app(self.settings, self.container), raise_server_exceptions=False)
