import sqlite3

import pytest

from app.services.session_service import DEFAULT_TITLE, SessionNotFoundError, SessionService, SessionStoreError


@pytest.fixture
def svc(tmp_path):
    return SessionService(tmp_path / "data" / "sessions.db")


def test_create_and_list_newest_activity_first(svc):
    a, b = svc.create_session(), svc.create_session("My research topic")
    assert a.title == DEFAULT_TITLE and b.title == "My research topic" and a.id != b.id
    svc.add_exchange(a.id, "First question?", "Answer [1].", {"found": True})
    listed = svc.list_sessions()
    assert [s.id for s in listed] == [a.id, b.id]  # `a` was touched last
    assert listed[0].message_count == 2 and listed[1].message_count == 0


def test_first_question_names_the_session_later_ones_do_not(svc):
    s = svc.create_session()
    svc.add_exchange(s.id, "What is the height of   the Eiffel Tower?", "A", None)
    svc.add_exchange(s.id, "Second question", "B", None)
    assert svc.get_session(s.id).title == "What is the height of the Eiffel Tower?"
    long = svc.create_session()
    svc.add_exchange(long.id, "x" * 200, "A", None)
    t = svc.get_session(long.id).title
    assert len(t) == 60 and t.endswith("\u2026")
    named = svc.create_session("Custom")
    svc.add_exchange(named.id, "ignored for title", "A", None)
    assert svc.get_session(named.id).title == "Custom"


def test_messages_keep_order_roles_and_payload(svc):
    s = svc.create_session()
    payload = {"found": True, "sources": [{"number": 1, "title": "T \u2014 \u00e9", "url": "https://a.com/x"}], "warnings": []}
    svc.add_exchange(s.id, "Q1", "A1 [1]", payload)
    svc.add_exchange(s.id, "Q2 \u0c24\u0c46\u0c32\u0c41\u0c17\u0c41", "Not found in the provided sources.", {"found": False})
    d = svc.get_session(s.id)
    assert [(m.role, m.content) for m in d.messages] == [
        ("user", "Q1"), ("assistant", "A1 [1]"), ("user", "Q2 \u0c24\u0c46\u0c32\u0c41\u0c17\u0c41"),
        ("assistant", "Not found in the provided sources.")]
    assert d.messages[1].payload == payload and d.messages[0].payload is None and d.message_count == 4
    assert [m.id for m in d.messages] == sorted(m.id for m in d.messages)


def test_conversations_survive_restart(tmp_path):
    path = tmp_path / "s.db"
    first = SessionService(path)
    s = first.create_session()
    first.add_exchange(s.id, "Persist me", "Done", {"found": True})
    again = SessionService(path)  # new process / new object
    d = again.get_session(s.id)
    assert d.title == "Persist me" and len(d.messages) == 2 and again.exists(s.id)


def test_unknown_session_and_no_orphan_rows(svc):
    with pytest.raises(SessionNotFoundError):
        svc.get_session("nope")
    with pytest.raises(SessionNotFoundError):
        svc.add_exchange("nope", "Q", "A", None)
    assert not svc.exists("nope")
    with sqlite3.connect(svc._path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0


def test_sql_injection_attempts_are_inert(svc):
    s = svc.create_session("'); DROP TABLE sessions; --")
    svc.add_exchange(s.id, "Robert'); DROP TABLE messages;--", "ok", None)
    with pytest.raises(SessionNotFoundError):
        svc.get_session("x' OR '1'='1")
    assert len(svc.list_sessions()) == 1 and len(svc.get_session(s.id).messages) == 2


def test_unusable_database_path_raises_store_error(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(SessionStoreError):
        SessionService(blocker / "sub" / "s.db")


def test_corrupted_payload_does_not_break_the_conversation(svc):
    s = svc.create_session()
    svc.add_exchange(s.id, "Q1", "A1 [1]", {"found": True, "sources": []})
    svc.add_exchange(s.id, "Q2", "A2", {"found": True})
    with sqlite3.connect(svc._path) as conn:
        conn.execute("UPDATE messages SET payload = '{not json' WHERE content = 'A1 [1]'")
        conn.execute("UPDATE messages SET payload = '[1, 2]' WHERE content = 'A2'")
    detail = svc.get_session(s.id)
    assert [m.content for m in detail.messages] == ["Q1", "A1 [1]", "Q2", "A2"]
    assert detail.messages[1].payload is None and detail.messages[3].payload is None


def test_sessions_never_mix_messages(svc):
    a, b = svc.create_session(), svc.create_session()
    svc.add_exchange(a.id, "question for A", "answer for A", None)
    svc.add_exchange(b.id, "question for B", "answer for B", None)
    assert [m.content for m in svc.get_session(a.id).messages] == ["question for A", "answer for A"]
    assert [m.content for m in svc.get_session(b.id).messages] == ["question for B", "answer for B"]
