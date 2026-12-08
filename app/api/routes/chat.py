"""Question answering and conversation endpoints."""
from __future__ import annotations

import re

from fastapi import APIRouter, Depends, Response

from app.api.dependencies import Container, get_container
from app.api.errors import InvalidRequestError
from app.api.schemas import AskRequest, AskResponse, CreateSessionRequest
from app.export.pdf_generator import generate_conversation_pdf
from app.services.session_service import SessionDetail, SessionSummary

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post("/qa/ask", response_model=AskResponse)
def ask(body: AskRequest, c: Container = Depends(get_container)) -> AskResponse:
    """Answer a question from the knowledge base (saved in the session if given)."""
    try:
        result = c.chat.ask(body.question, session_id=body.session_id, top_k=body.top_k, source_urls=body.source_urls)
    except ValueError as exc:
        raise InvalidRequestError(str(exc)) from None
    return AskResponse(**result.model_dump(), session_id=body.session_id)


@router.post("/sessions", response_model=SessionSummary, status_code=201)
def create_session(body: CreateSessionRequest | None = None, c: Container = Depends(get_container)) -> SessionSummary:
    return c.sessions.create_session(body.title if body else None)


@router.get("/sessions", response_model=list[SessionSummary])
def list_sessions(c: Container = Depends(get_container)) -> list[SessionSummary]:
    return c.sessions.list_sessions()


@router.get("/sessions/{session_id}", response_model=SessionDetail)
def get_session(session_id: str, c: Container = Depends(get_container)) -> SessionDetail:
    return c.sessions.get_session(session_id)


@router.get("/sessions/{session_id}/export.pdf")
def export_session_pdf(session_id: str, c: Container = Depends(get_container)) -> Response:
    """Download the complete conversation as a PDF."""
    session = c.sessions.get_session(session_id)
    pdf = generate_conversation_pdf(session, font_path=c.settings.pdf_font_path)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", session.title).strip("-").lower()[:40] or "conversation"
    return Response(content=pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{slug}.pdf"'})
