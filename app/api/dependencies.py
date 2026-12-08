"""Dependency container: builds the service graph once, lazily.

Lazy on purpose: ``create_app`` (and ``/health``) stay cheap and never touch
Chroma/SQLite; the first request that needs a service builds everything.
Nothing here resets or deletes stored data.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Optional

from fastapi import Request

from app.config.settings import Settings
from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.ingestion_service import IngestionService, PageLoader
from app.llm.base import LLMClient
from app.llm.gemini_client import GeminiClient
from app.services.chat_service import ChatService
from app.services.indexing_service import IndexingService
from app.services.qa_service import QAService
from app.services.session_service import SessionService
from app.vectorstore.chroma_client import ChromaStore
from app.vectorstore.retriever import Retriever

logger = logging.getLogger(__name__)
_lock = threading.Lock()


@dataclass
class Container:
    settings: Settings
    store: ChromaStore
    embedder: EmbeddingService
    indexer: IndexingService
    retriever: Retriever
    qa: QAService
    sessions: SessionService
    chat: ChatService


def build_container(
    settings: Settings,
    *,
    embedder: Optional[EmbeddingService] = None,
    llm: Optional[LLMClient] = None,
    store: Optional[ChromaStore] = None,
    sessions: Optional[SessionService] = None,
    loader: Optional[PageLoader] = None,
) -> Container:
    """Wire the services; every collaborator can be injected (tests)."""
    store = store or ChromaStore.from_settings(settings)
    embedder = embedder or EmbeddingService.from_settings(settings)  # [EMBEDDING-PROVIDER] Gemini embeddings
    llm = llm or GeminiClient.from_settings(settings)  # [LLM-PROVIDER] Gemini answers; swap this line to change provider
    indexer = IndexingService(IngestionService.from_settings(settings, registry=store, loader=loader), embedder, store)
    retriever = Retriever.from_settings(settings, embedder, store)
    qa = QAService.from_settings(settings, retriever, llm)
    sessions = sessions or SessionService(settings.sessions_db_path)
    return Container(settings, store, embedder, indexer, retriever, qa, sessions, ChatService(qa, sessions))


def get_container(request: Request) -> Container:
    """FastAPI dependency returning the (lazily built) container."""
    container: Optional[Container] = getattr(request.app.state, "container", None)
    if container is None:
        with _lock:
            container = getattr(request.app.state, "container", None)
            if container is None:
                logger.info("Building service container")
                container = build_container(request.app.state.settings)
                request.app.state.container = container
    return container
