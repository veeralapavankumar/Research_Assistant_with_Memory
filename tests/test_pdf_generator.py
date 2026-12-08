import io

from pypdf import PdfReader

from app.export import pdf_generator
from app.export.pdf_generator import generate_conversation_pdf
from app.services.session_service import SessionDetail, StoredMessage


def msg(i, role, content, payload=None):
    return StoredMessage(id=i, role=role, content=content, created_at="2026-11-27T10:00:00+00:00", payload=payload)


def session(messages, title="Eiffel research"):
    return SessionDetail(id="s1", title=title, created_at="2026-11-27T09:00:00+00:00",
                         updated_at="2026-11-27T10:00:00+00:00", message_count=len(messages), messages=messages)


FOUND = {"found": True, "sources": [
    {"number": 1, "title": "Eiffel Tower", "url": "https://a.com/eiffel", "chunk_ids": ["c1"], "best_distance": 0.1},
    {"number": 2, "title": "Paris Guide", "url": "https://b.com/paris", "chunk_ids": ["c2"], "best_distance": 0.2}],
    "warnings": ["Possibly unsupported (numbers ['450'] not found in the cited source text): The tower is 450 m."]}


def read(pdf: bytes):
    reader = PdfReader(io.BytesIO(pdf))
    text = "\n".join(p.extract_text() for p in reader.pages)
    uris = [a.get_object()["/A"]["/URI"] for p in reader.pages for a in (p.get("/Annots") or []) if "/A" in a.get_object()]
    return reader, text, uris


def test_complete_conversation_with_sources_and_links():
    pdf = generate_conversation_pdf(session([
        msg(1, "user", "How tall is the Eiffel Tower?"), msg(2, "assistant", "It is 330 metres tall [1]. Paris is in France [2].", FOUND),
        msg(3, "user", "Who painted the Mona Lisa?"), msg(4, "assistant", "Not found in the provided sources.", {"found": False, "sources": []})]))
    assert pdf.startswith(b"%PDF")
    _, text, uris = read(pdf)
    for needle in ["Eiffel research", "QUESTION 1", "QUESTION 2", "How tall is the Eiffel Tower?", "330 metres tall [1]",
                   "[1] Eiffel Tower", "https://a.com/eiffel", "[2] Paris Guide", "Mona Lisa", "Not found in the provided sources.",
                   "VERIFICATION NOTES", "2 question(s)", "Page 1", "Session ID: s1"]:
        assert needle in text, needle
    assert "https://a.com/eiffel" in uris and "https://b.com/paris" in uris


def test_markup_characters_are_escaped_not_interpreted():
    nasty = "<b>bold</b> & <script>alert(1)</script> <font color=red>x</font> \"quoted\""
    pdf = generate_conversation_pdf(session([msg(1, "user", nasty), msg(2, "assistant", nasty + " [1]", FOUND)], title="<i>t</i> & co"))
    _, text, _ = read(pdf)
    assert "<b>bold</b>" in text and "<script>alert(1)</script>" in text and "<i>t</i> & co" in text


def test_only_http_urls_become_links():
    payload = {"found": True, "sources": [{"number": 1, "title": "Bad", "url": "javascript:alert(1)"},
                                          {"number": 2, "title": "File", "url": "file:///etc/passwd"},
                                          {"number": 3, "title": "Ok", "url": "https://ok.com/x?a=1&b=2"}]}
    _, text, uris = read(generate_conversation_pdf(session([msg(1, "user", "q"), msg(2, "assistant", "a [1]", payload)])))
    assert uris == ["https://ok.com/x?a=1&b=2"] and "javascript:alert(1)" in text


def test_long_conversation_paginates_and_long_urls_do_not_crash():
    long_url = "https://a.com/" + "segment/" * 80
    payload = {"found": True, "sources": [{"number": 1, "title": "Long", "url": long_url}]}
    msgs = []
    for i in range(40):
        msgs += [msg(2 * i, "user", f"Question {i} " + "word " * 40), msg(2 * i + 1, "assistant", "Answer " + "text " * 120 + "[1]", payload)]
    reader, text, _ = read(generate_conversation_pdf(session(msgs)))
    assert len(reader.pages) > 3 and "QUESTION 40" in text


def test_empty_conversation():
    _, text, _ = read(generate_conversation_pdf(session([])))
    assert "no messages yet" in text and "0 question(s)" in text


def test_unicode_text_with_font_and_safe_fallback_without(monkeypatch):
    telugu = "\u0c24\u0c46\u0c32\u0c41\u0c17\u0c41 \u00e9\u00e8 \u2014 \u65e5\u672c\u8a9e"
    s = session([msg(1, "user", telugu), msg(2, "assistant", "ok [1]", FOUND)])
    assert generate_conversation_pdf(s).startswith(b"%PDF")  # uses DejaVu when installed
    monkeypatch.setattr(pdf_generator, "_FONT_CANDIDATES", [])
    monkeypatch.setattr(pdf_generator, "_register_font", lambda p: ("Helvetica", False))
    _, text, _ = read(generate_conversation_pdf(s))
    assert "?" in text and "\u00e9\u00e8" in text  # Latin-1 survives, unsupported glyphs become '?'


def test_missing_or_broken_font_path_falls_back(tmp_path):
    bad = tmp_path / "broken.ttf"
    bad.write_text("not a font")
    assert generate_conversation_pdf(session([msg(1, "user", "q")]), font_path=bad).startswith(b"%PDF")
    assert generate_conversation_pdf(session([msg(1, "user", "q")]), font_path=tmp_path / "missing.ttf").startswith(b"%PDF")
