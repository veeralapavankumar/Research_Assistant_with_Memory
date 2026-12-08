"""Persistent chat sessions (SQLite). Independent of the knowledge base.

Conversations live in their own SQLite file (``SESSIONS_DB_PATH``); the Chroma
knowledge base is never read or written here, so clearing/restoring chats can
never affect ingested documents and vice versa.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_TITLE = "New conversation"
MAX_TITLE_CHARS = 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    payload TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""


class SessionNotFoundError(Exception):
    """Unknown session id."""

    code = "session_not_found"

    def __init__(self, session_id: str) -> None:
        super().__init__("Conversation not found.")
        self.message = "Conversation not found."
        self.session_id = session_id


class SessionStoreError(Exception):
    """The session database could not be used."""

    code = "session_store_error"

    def __init__(self, message: str = "The conversation database failed.") -> None:
        super().__init__(message)
        self.message = message


class SessionSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class StoredMessage(BaseModel):
    id: int
    role: str
    content: str
    created_at: str
    payload: Optional[dict[str, Any]] = None  # assistant messages: sources, retrieval, warnings, found, ...


class SessionDetail(SessionSummary):
    messages: list[StoredMessage] = Field(default_factory=list)


def _load_payload(raw: Optional[str]) -> Optional[dict[str, Any]]:
    """Decode an assistant payload; corrupted/unexpected data degrades to ``None`` (the text is kept)."""
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        logger.warning("Ignoring a corrupted message payload")
        return None
    return value if isinstance(value, dict) else None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _title_from(question: str) -> str:
    flat = " ".join(question.split())
    return flat if len(flat) <= MAX_TITLE_CHARS else flat[: MAX_TITLE_CHARS - 1].rstrip() + "\u2026"


class SessionService:
    """CRUD for conversations. One short-lived connection per call (thread safe)."""

    def __init__(self, db_path: Path | str) -> None:
        self._path = Path(db_path)
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
        except (OSError, sqlite3.Error):
            raise SessionStoreError("Could not open the conversation database.") from None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path, timeout=10)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            with conn:  # commit / rollback
                yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------
    def create_session(self, title: Optional[str] = None) -> SessionSummary:
        session_id, now = uuid.uuid4().hex, _now()
        title = _title_from(title) if title and title.strip() else DEFAULT_TITLE
        try:
            with self._connect() as conn:
                conn.execute("INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                             (session_id, title, now, now))
        except sqlite3.Error:
            raise SessionStoreError() from None
        return SessionSummary(id=session_id, title=title, created_at=now, updated_at=now)

    def list_sessions(self, limit: int = 200) -> list[SessionSummary]:
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT s.id, s.title, s.created_at, s.updated_at, COUNT(m.id) AS n FROM sessions s "
                    "LEFT JOIN messages m ON m.session_id = s.id GROUP BY s.id "
                    "ORDER BY s.updated_at DESC LIMIT ?", (limit,)).fetchall()
        except sqlite3.Error:
            raise SessionStoreError() from None
        return [SessionSummary(id=r["id"], title=r["title"], created_at=r["created_at"],
                               updated_at=r["updated_at"], message_count=r["n"]) for r in rows]

    def get_session(self, session_id: str) -> SessionDetail:
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
                if row is None:
                    raise SessionNotFoundError(session_id)
                msgs = conn.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,)).fetchall()
        except sqlite3.Error:
            raise SessionStoreError() from None
        messages = [
            StoredMessage(id=m["id"], role=m["role"], content=m["content"], created_at=m["created_at"],
                          payload=_load_payload(m["payload"]))
            for m in msgs
        ]
        return SessionDetail(id=row["id"], title=row["title"], created_at=row["created_at"],
                             updated_at=row["updated_at"], message_count=len(messages), messages=messages)

    def exists(self, session_id: str) -> bool:
        try:
            with self._connect() as conn:
                return conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone() is not None
        except sqlite3.Error:
            raise SessionStoreError() from None

    def add_exchange(self, session_id: str, question: str, answer: str, payload: Optional[dict[str, Any]] = None) -> None:
        """Atomically store a question and its answer; first question names the session."""
        now = _now()
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT title FROM sessions WHERE id = ?", (session_id,)).fetchone()
                if row is None:
                    raise SessionNotFoundError(session_id)
                conn.execute("INSERT INTO messages (session_id, role, content, payload, created_at) VALUES (?, 'user', ?, NULL, ?)",
                             (session_id, question, now))
                conn.execute("INSERT INTO messages (session_id, role, content, payload, created_at) VALUES (?, 'assistant', ?, ?, ?)",
                             (session_id, answer, json.dumps(payload) if payload is not None else None, now))
                title = _title_from(question) if row["title"] == DEFAULT_TITLE else row["title"]
                conn.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?", (title, now, session_id))
        except sqlite3.Error:
            raise SessionStoreError() from None
