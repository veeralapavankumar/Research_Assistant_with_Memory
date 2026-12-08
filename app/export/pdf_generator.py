"""Conversation -> PDF (ReportLab).

All text is XML-escaped before it reaches ReportLab's mini-markup parser; only
``http``/``https`` URLs become links. Non-Latin text needs a Unicode font: set
``PDF_FONT_PATH`` or install DejaVu Sans (searched automatically). Without one,
characters outside Latin-1 are replaced by "?" instead of printing black boxes.
"""
from __future__ import annotations

import io
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape, quoteattr

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import HRFlowable, KeepTogether, Paragraph, SimpleDocTemplate, Spacer

from app.services.session_service import SessionDetail, StoredMessage

logger = logging.getLogger(__name__)

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/arial.ttf",
]
_UNICODE_FONT = "ResearchUnicode"
_MAX_DISPLAY_URL = 300


def _register_font(font_path: Optional[Path]) -> tuple[str, bool]:
    """Return ``(font_name, is_unicode)``."""
    candidates = ([str(font_path)] if font_path else []) + _FONT_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            try:
                if _UNICODE_FONT not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(_UNICODE_FONT, path))
                return _UNICODE_FONT, True
            except Exception:  # unreadable / unsupported font file
                logger.warning("Could not load PDF font %s", path)
    return "Helvetica", False


def _text(value: str, unicode_ok: bool) -> str:
    if not unicode_ok:
        value = value.encode("latin-1", "replace").decode("latin-1")
    return escape(value).replace("\r\n", "\n").replace("\n", "<br/>")


def _link(url: str, label: str) -> str:
    if url.lower().startswith(("http://", "https://")):
        return f"<link href={quoteattr(url)} color=\"#1a56db\">{label}</link>"
    return label


def _fmt_date(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return iso


def generate_conversation_pdf(session: SessionDetail, *, font_path: Optional[Path] = None) -> bytes:
    """Render the complete conversation as a PDF and return its bytes."""
    font, uni = _register_font(font_path)
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName=font, fontSize=10, leading=14, alignment=TA_LEFT)
    small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#555555"))
    title_style = ParagraphStyle("title", parent=base["Title"], fontName=font, fontSize=18, leading=22, alignment=TA_LEFT)
    label = ParagraphStyle("label", parent=body, fontSize=8.5, textColor=colors.HexColor("#1a56db"), spaceBefore=6)
    note = ParagraphStyle("note", parent=body, textColor=colors.HexColor("#92400e"))

    def footer(canvas, doc):  # type: ignore[no-untyped-def]
        canvas.saveState()
        canvas.setFont(font, 8)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm,
                            bottomMargin=18 * mm, title=session.title[:100] or "Conversation",
                            author="Research Assistant With Memory")
    story: list = [
        Paragraph("Research Assistant \u2014 Conversation", title_style),
        Paragraph(f"<b>{_text(session.title, uni)}</b>", body),
        Paragraph(f"Session ID: {_text(session.id, uni)}", small),
        Paragraph(f"Started {_fmt_date(session.created_at)} &nbsp;|&nbsp; Exported "
                  f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp; "
                  f"{sum(m.role == 'user' for m in session.messages)} question(s)", small),
        Spacer(1, 4 * mm), HRFlowable(width="100%", color=colors.HexColor("#cccccc")), Spacer(1, 3 * mm),
    ]
    if not session.messages:
        story.append(Paragraph("This conversation has no messages yet.", body))

    number = 0
    for msg in session.messages:
        if msg.role == "user":
            number += 1
            story.append(KeepTogether([Paragraph(f"QUESTION {number}", label), Paragraph(_text(msg.content, uni), body)]))
        else:
            story.extend(_assistant_block(msg, body, small, label, note, uni))
            story.extend([Spacer(1, 3 * mm), HRFlowable(width="100%", color=colors.HexColor("#e5e5e5")), Spacer(1, 2 * mm)])
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


def _assistant_block(msg: StoredMessage, body, small, label, note, uni: bool) -> list:  # type: ignore[no-untyped-def]
    payload = msg.payload or {}
    found = payload.get("found", True)
    block: list = [Paragraph("ANSWER", label), Paragraph(_text(msg.content, uni), note if not found else body)]
    sources = payload.get("sources") or []
    if found and sources:
        block.append(Paragraph("SOURCES", label))
        for s in sources:
            url = str(s.get("url", ""))
            shown = url if len(url) <= _MAX_DISPLAY_URL else url[: _MAX_DISPLAY_URL - 1] + "\u2026"
            block.append(Paragraph(
                f"[{int(s.get('number', 0))}] {_text(str(s.get('title', '')), uni)} \u2014 "
                f"{_link(url, _text(shown, uni))}", small))
    warnings = payload.get("warnings") or []
    if warnings:
        block.append(Paragraph("VERIFICATION NOTES", label))
        block.extend(Paragraph("\u2022 " + _text(str(w), uni), small) for w in warnings)
    return block
