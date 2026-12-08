"""Centralised, validated application settings.

All configuration comes from environment variables (optionally loaded from a
local ``.env`` file via python-dotenv). Nothing secret is ever hard-coded.

Retrieval note
--------------
``SIMILARITY_THRESHOLD`` is interpreted by the retriever (Phase 3) as a
**maximum cosine distance** as returned by ChromaDB (collection created with
``hnsw:space = cosine``): ``distance = 1 - cosine_similarity``, range 0..2,
*lower is better*. A chunk is kept only if ``distance <= threshold``. When the
variable is empty, no distance cut-off is applied. Distance and similarity are
NOT interchangeable; calibrate this on a test set (Phase 8).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_LOG_LEVELS = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}


class Settings(BaseSettings):
    """Typed application configuration loaded from the environment."""

    # env_ignore_empty: `KEY=` in .env counts as "not set" (so optional values
    # become None/defaults and required secrets fail validation clearly).
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_ignore_empty=True,
        hide_input_in_errors=True,  # validation errors must never echo secret values
    )

    # --- Application -------------------------------------------------------
    app_name: str = "Research Assistant With Memory"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    # --- Secrets (never logged, never returned by the API) -----------------
    gemini_api_key: SecretStr  # [LLM-PROVIDER] [EMBEDDING-PROVIDER] one free Google AI Studio key for answers AND embeddings
    n8n_webhook_secret: Optional[SecretStr] = None  # reference copy only: n8n itself checks the webhook secret (Header Auth credential)

    # --- Model names -------------------------------------------------------
    llm_model: str = "gemini-3.1-flash-lite"  # [LLM-PROVIDER] answer model; must be free on your Gemini account (docs/gemini.md)
    embedding_model: str = "gemini-embedding-001"  # [EMBEDDING-PROVIDER] free, text-only; changing it requires re-embedding

    # --- Storage -----------------------------------------------------------
    chroma_persist_directory: Path = Path("./storage/chroma_db")
    chroma_collection_name: str = "research_documents"
    sessions_db_path: Path = Path("./sessions/sessions.db")  # SQLite, used from Phase 7

    # --- Embeddings (Phase 3) ----------------------------------------------
    embedding_dimensions: Optional[int] = Field(default=768, ge=128, le=3072)  # [EMBEDDING-PROVIDER] 768 = Google-recommended, near-lossless
    embedding_batch_size: int = Field(default=100, gt=0, le=100)
    embedding_max_retries: int = Field(default=5, ge=0, le=10)

    # --- LLM generation (Phase 4) ------------------------------------------
    llm_max_tokens: int = Field(default=2048, gt=0)  # [LLM-PROVIDER] shared with thinking tokens on Gemini 3 models
    llm_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)  # [LLM-PROVIDER] unset = model default (Google advises keeping it for Gemini 3)
    llm_thinking_level: Optional[str] = "minimal"  # [LLM-PROVIDER] Gemini 3 models: minimal|low|medium|high ("none" omits it)
    llm_thinking_budget: Optional[int] = Field(default=None, ge=0)  # [LLM-PROVIDER] Gemini 2.5 models only; cannot be combined with the level
    llm_max_retries: int = Field(default=3, ge=0, le=10)  # [LLM-PROVIDER]
    max_context_chars: int = Field(default=12000, ge=500)  # source text budget sent to the LLM

    # --- Export / UI (Phase 5) ---------------------------------------------
    pdf_font_path: Optional[Path] = None  # optional Unicode TTF for PDF export (e.g. DejaVuSans.ttf)

    # --- RAG tuning --------------------------------------------------------
    chunk_size: int = Field(default=1000, gt=0, le=6000)  # gemini-embedding-001 accepts 2048 tokens per text
    chunk_overlap: int = Field(default=200, ge=0)
    top_k: int = Field(default=5, gt=0)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=2.0)

    # --- Networking --------------------------------------------------------
    backend_url: str = "http://localhost:8000"

    # --- URL fetching limits (Phase 2) -------------------------------------
    fetch_timeout_seconds: float = Field(default=10.0, gt=0)  # per connect/read operation
    fetch_total_timeout_seconds: float = Field(default=20.0, gt=0)  # whole fetch incl. redirects
    max_response_bytes: int = Field(default=5_000_000, gt=0)  # decoded body size cap
    max_redirects: int = Field(default=5, ge=0, le=10)
    max_urls_per_request: int = Field(default=20, gt=0)

    @field_validator("gemini_api_key")
    @classmethod
    def _secret_not_blank(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("chroma_collection_name")
    @classmethod
    def _valid_collection_name(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]", value):
            raise ValueError(
                "must be 3-512 chars of [a-zA-Z0-9._-], starting and ending with a letter or digit"
            )
        return value

    @field_validator("llm_temperature", "llm_thinking_budget", "llm_thinking_level", mode="before")
    @classmethod
    def _none_words(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().lower() in {"none", "null", "off"}:
            return None
        return value

    @field_validator("llm_thinking_level")
    @classmethod
    def _valid_thinking_level(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        level = value.strip().lower()
        if level not in {"minimal", "low", "medium", "high"}:
            raise ValueError("must be one of minimal, low, medium, high (or 'none')")
        return level

    @field_validator("log_level")
    @classmethod
    def _valid_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in _LOG_LEVELS:
            raise ValueError(f"must be one of {sorted(_LOG_LEVELS)}")
        return level

    @model_validator(mode="after")
    def _consistent(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.llm_thinking_budget is not None:
            # Gemini rejects requests that set both; a budget means the user targets a Gemini 2.5 model.
            if "llm_thinking_level" in self.model_fields_set and self.llm_thinking_level is not None:
                raise ValueError("set LLM_THINKING_LEVEL (Gemini 3) or LLM_THINKING_BUDGET (Gemini 2.5), not both")
            object.__setattr__(self, "llm_thinking_level", None)
        return self

    def secret_values(self) -> list[str]:
        """Return raw secret strings so the logging filter can redact them."""
        secrets = [self.gemini_api_key, self.n8n_webhook_secret]
        return [s.get_secret_value() for s in secrets if s is not None]

    def public_summary(self) -> dict[str, Any]:
        """Non-sensitive configuration summary (safe to expose via the API)."""
        return {
            "chroma_collection_name": self.chroma_collection_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "embedding_model": self.embedding_model,
            "llm_model": self.llm_model,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process (``.env`` is read via python-dotenv)."""
    load_dotenv()
    return Settings()  # type: ignore[call-arg]  # required fields come from the environment
