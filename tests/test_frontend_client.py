import httpx
import pytest

from frontend.api_client import BackendClient, BackendError
from tests.api_env import ApiEnv

A = "https://a.com/eiffel"


@pytest.fixture
def api(tmp_path, settings):
    env = ApiEnv(tmp_path, settings)
    return env, BackendClient(client=env.client)


def test_full_round_trip_through_real_api(api):
    env, c = api
    assert c.health()["status"] in ("ok", "degraded")
    assert c.knowledge_base()["document_count"] == 0
    res = c.ingest_urls([A, "not a url"])
    assert res["status"] == "partial" and res["results"][0]["status"] == "new"
    assert c.knowledge_base()["documents"][0]["source_url"] == A
    s = c.create_session()
    answer = c.ask("How tall is the Eiffel Tower?", session_id=s["id"], source_urls=[A], top_k=3)
    assert answer["found"] and answer["session_id"] == s["id"] and answer["retrieval"]["top_k"] == 3
    assert [x["id"] for x in c.list_sessions()] == [s["id"]]
    assert len(c.get_session(s["id"])["messages"]) == 2
    assert c.export_pdf(s["id"]).startswith(b"%PDF")


def test_error_envelope_becomes_backend_error(api):
    _, c = api
    with pytest.raises(BackendError) as e404:
        c.get_session("nope")
    assert e404.value.status_code == 404 and e404.value.code == "session_not_found" and e404.value.message == "Conversation not found."
    with pytest.raises(BackendError) as e422:
        c.ask("")
    assert e422.value.status_code == 422 and e422.value.code == "validation_error"


def make(handler):
    return BackendClient("http://localhost:8000", client=httpx.Client(base_url="http://localhost:8000", transport=httpx.MockTransport(handler)))


def test_unreachable_backend_message_explains_how_to_start_it():
    def refuse(request):
        raise httpx.ConnectError("refused")
    with pytest.raises(BackendError) as e:
        make(refuse).health()
    assert e.value.code == "backend_unreachable" and "uvicorn app.main:create_app --factory" in e.value.message
    assert "http://localhost:8000" in e.value.message


def test_timeout_and_network_errors():
    def slow(request):
        raise httpx.ReadTimeout("slow")
    def broken(request):
        raise httpx.RemoteProtocolError("bad")
    with pytest.raises(BackendError) as e1:
        make(slow).knowledge_base()
    assert e1.value.code == "timeout"
    with pytest.raises(BackendError) as e2:
        make(broken).knowledge_base()
    assert e2.value.code == "network_error"


def test_non_json_error_and_success_bodies_are_handled():
    with pytest.raises(BackendError) as e:
        make(lambda r: httpx.Response(500, text="<html>oops</html>")).health()
    assert e.value.status_code == 500 and "HTTP 500" in e.value.message and "oops" not in e.value.message
    with pytest.raises(BackendError) as e2:
        make(lambda r: httpx.Response(200, text="not json")).health()
    assert e2.value.code == "bad_response"


def test_request_shapes():
    seen = []
    def record(request):
        seen.append((request.method, request.url.path, request.content))
        return httpx.Response(200, json={})
    c = make(record)
    c.ingest_urls(["https://a.com"], force=True)
    c.ask("q", session_id="s1", source_urls=["https://a.com"], top_k=2)
    c.ask("plain")
    c.create_session()
    assert seen[0][:2] == ("POST", "/api/v1/ingestion/urls") and b'"force":true' in seen[0][2]
    assert b'"session_id":"s1"' in seen[1][2] and b'"top_k":2' in seen[1][2]
    assert seen[2][2] == b'{"question":"plain"}'
    assert seen[3][:2] == ("POST", "/api/v1/sessions")
