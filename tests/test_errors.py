from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.api.errors import ExternalServiceError, NotFoundError
from app.main import create_app


def _app(settings):
    app = create_app(settings)

    class Body(BaseModel):
        n: int

    @app.get("/_t/notfound")
    def _nf():
        raise NotFoundError("missing thing")

    @app.get("/_t/upstream")
    def _up():
        raise ExternalServiceError("upstream down", details={"service": "gemini"})

    @app.get("/_t/boom")
    def _boom():
        raise RuntimeError("secret internal detail /etc/passwd")

    @app.post("/_t/validate")
    def _val(body: Body):
        return body

    return app


def test_unknown_route_uses_envelope(settings):
    r = TestClient(_app(settings)).get("/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "http_error"


def test_app_errors_use_envelope(settings):
    c = TestClient(_app(settings))
    r = c.get("/_t/notfound")
    assert r.status_code == 404 and r.json() == {
        "error": {"code": "not_found", "message": "missing thing"}
    }
    r = c.get("/_t/upstream")
    assert r.status_code == 502
    assert r.json()["error"]["details"] == {"service": "gemini"}


def test_validation_error_envelope(settings):
    r = TestClient(_app(settings)).post("/_t/validate", json={"n": "abc"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_unhandled_error_does_not_leak(settings):
    c = TestClient(_app(settings), raise_server_exceptions=False)
    r = c.get("/_t/boom")
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert "passwd" not in r.text
