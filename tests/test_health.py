from tests.conftest import FAKE_GEMINI


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["config"]["chunk_size"] == 1000


def test_health_never_leaks_secrets(client):
    text = client.get("/health").text
    assert FAKE_GEMINI not in text
    assert "api_key" not in text.lower()


def test_health_reports_dependency_status(client):
    deps = client.get("/health").json()["dependencies"]
    assert deps["gemini_key_configured"] is True
    assert deps["n8n_secret_configured"] is False
    assert deps["chroma_storage"] in {"ok", "will_be_created"}


def test_health_degraded_when_storage_unusable(settings, tmp_path):
    from fastapi.testclient import TestClient
    from app.main import create_app

    blocker = tmp_path / "afile"
    blocker.write_text("x")  # a file where a directory is expected
    bad = settings.model_copy(update={"chroma_persist_directory": blocker / "chroma"})
    body = TestClient(create_app(bad)).get("/health").json()
    assert body["dependencies"]["chroma_storage"] == "error"
    assert body["status"] == "degraded"
