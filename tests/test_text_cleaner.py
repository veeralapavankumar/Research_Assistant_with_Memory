from app.ingestion.text_cleaner import clean_text


def test_whitespace_and_blank_lines():
    assert clean_text("a   b\t\tc\n\n\n\n\nd  ") == "a b c\n\nd"


def test_unicode_and_control_chars():
    raw = "caf\u00e9\u00a0au\u200b lait\x00\x07\u00adok\r\nnext\rline"
    assert clean_text(raw) == "café au laitok\nnext\nline"


def test_consecutive_duplicate_lines_removed_but_not_distant_ones():
    assert clean_text("Home\nHome\nHome\nabout\nHome") == "Home\nabout\nHome"


def test_code_blocks_preserved_verbatim():
    text = "Intro   text\n\n```\ndef f():\n    return   1   \n\n\n\n    pass\n```\n\nAfter   text"
    out = clean_text(text)
    assert "    return   1\n" in out and "    pass" in out
    assert "Intro text" in out and "After text" in out


def test_idempotent_and_empty():
    sample = "A  b\n\n\n\nC\u00a0d\n\n```\n  x\n```\n"
    assert clean_text(clean_text(sample)) == clean_text(sample)
    assert clean_text("") == "" and clean_text("  \n\n ") == ""
