"""Chat = QA + persistence. Keeps HTTP routes and the UI free of business logic."""
from __future__ import annotations

from typing import Any, Optional, Sequence

from app.services.qa_service import QAResult, QAService
from app.services.session_service import SessionService


class ChatService:
    """Answer a question and (optionally) save the exchange in a session."""

    def __init__(self, qa: QAService, sessions: SessionService) -> None:
        self._qa = qa
        self._sessions = sessions

    def ask(
        self,
        question: str,
        *,
        session_id: Optional[str] = None,
        top_k: Optional[int] = None,
        source_urls: Optional[Sequence[str]] = None,
    ) -> QAResult:
        """Ask, then persist question + answer atomically (only after success).

        Raises:
            SessionNotFoundError: unknown ``session_id`` (checked before any paid call).
        """
        if session_id is not None:
            self._sessions.get_session(session_id)  # fail fast: 404 before embedding/LLM calls
        result = self._qa.ask(question, top_k=top_k, source_urls=source_urls)
        if session_id is not None:
            payload: dict[str, Any] = result.model_dump(exclude={"question", "answer", "formatted_answer"})
            self._sessions.add_exchange(session_id, question.strip(), result.answer, payload)
        return result
