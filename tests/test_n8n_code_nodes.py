"""Executes the exported Code-node JavaScript with Node.js.

Inputs for 'Process Ingestion Response' are REAL responses from the real FastAPI backend
(fake embeddings/web only), so the contract between the workflow and the backend is exercised.
"""
import json

import pytest

from tests.api_env import ApiEnv
from tests.n8n_support import NODE, run_code_node

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is required to execute the workflow's Code nodes")

A, B = "https://a.com/eiffel", "https://c.com/bees"
CFG = {"backend_url": "http://localhost:8000/", "max_urls": 20}


def vr(body):
    return run_code_node("Validate Request", {"body": body, "headers": {}, **CFG})["json"]


def vl(urls, force=False):
    return run_code_node("Validate URL List", {"urls_raw": urls, "backend_url": "http://localhost:8000", "force": force})["json"]


# ---- Validate Request ---------------------------------------------------------------------------
def test_valid_request_passes_and_backend_url_is_cleaned():
    out = vr({"urls": [A, B]})
    assert out == {"ok": True, "backend_url": "http://localhost:8000", "urls_raw": [A, B], "force": False}
    assert vr({"urls": [A], "force": True})["force"] is True


@pytest.mark.parametrize("body,code", [
    (None, "invalid_payload"), ([], "invalid_payload"), ("text", "invalid_payload"), (5, "invalid_payload"),
    ({}, "invalid_payload"), ({"urls": "https://a.com"}, "invalid_payload"), ({"urls": {}}, "invalid_payload"),
    ({"urls": []}, "invalid_payload"), ({"urls": [A], "force": "yes"}, "invalid_payload"),
    ({"urls": [A], "force": 1}, "invalid_payload"), ({"urls": [f"https://s{i}.com" for i in range(21)]}, "too_many_urls"),
])
def test_invalid_requests_get_400_with_structured_error(body, code):
    out = vr(body)
    assert out["ok"] is False and out["http_status"] == 400
    assert out["response"]["status"] == "error" and out["response"]["error"]["code"] == code
    assert out["response"]["error"]["message"]


def test_exactly_the_maximum_is_accepted():
    assert vr({"urls": [f"https://s{i}.com" for i in range(20)]})["ok"] is True


# ---- Validate URL List ---------------------------------------------------------------------------
def test_valid_urls_are_trimmed_and_keep_order():
    out = vl(["  https://b.com/two  ", "https://a.com/one"])
    assert out["ok"] and out["urls"] == ["https://b.com/two", "https://a.com/one"]
    assert out["rejected_results"] == [] and out["duplicates_removed"] == 0 and out["force"] is False
    assert vl([A], force=True)["force"] is True


@pytest.mark.parametrize("bad,reason", [
    ("ftp://files.example/a", "Only http and https"), ("javascript:alert(1)", "Only http and https"),
    ("file:///etc/passwd", "Only http and https"), ("not a url", "valid absolute URL"), ("//x.com/a", "valid absolute URL"),
    ("http://", "valid absolute URL"), ("", "non-empty string"), ("   ", "non-empty string"),
    (42, "non-empty string"), (None, "non-empty string"), ({"a": 1}, "non-empty string"),
    ("http://user:pw@x.com/a", "credentials"), ("https://a.com/" + "x" * 2100, "too long"),
])
def test_bad_urls_are_rejected_individually(bad, reason):
    out = vl([bad, "https://good.com/ok"])
    assert out["ok"] and out["urls"] == ["https://good.com/ok"]
    (rej,) = out["rejected_results"]
    assert rej["status"] == "failed" and rej["error_code"] == "invalid_url" and reason in rej["error_message"]
    assert rej["rejected_by"] == "n8n" and len(rej["requested_url"]) <= 300


def test_duplicates_removed_but_distinct_urls_kept():
    out = vl(["https://Example.com/a", "https://example.com/a/", "https://example.com/a#section",
              "HTTPS://example.com:443/a", "https://example.com/a?x=1", "https://example.com/b", "http://example.com/a"])
    assert out["urls"] == ["https://Example.com/a", "https://example.com/a?x=1", "https://example.com/b", "http://example.com/a"]
    assert out["duplicates_removed"] == 3


def test_all_invalid_returns_422_failed_response():
    out = vl(["ftp://x.com", "nonsense", 7])
    assert out["ok"] is False and out["http_status"] == 422
    r = out["response"]
    assert (r["status"], r["total_urls"], r["successful"], r["failed"], r["skipped"]) == ("failed", 3, 0, 3, 0)
    assert r["error"]["code"] == "no_valid_urls" and len(r["results"]) == 3


# ---- Process Ingestion Response (against REAL backend replies) --------------------------------------------
@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    from app.config.settings import Settings
    s = Settings(_env_file=None, gemini_api_key="AIzaSy-test-0123456789")
    return ApiEnv(tmp_path_factory.mktemp("n8n"), s)


def call_backend(env, urls, force=False):
    r = env.client.post("/api/v1/ingestion/urls", json={"urls": urls, "force": force})
    return {"statusCode": r.status_code, "headers": dict(r.headers), "body": r.json()}


def process(response, rejected=None, dup=0):
    prev = {"rejected_results": rejected or [], "duplicates_removed": dup}
    return run_code_node("Process Ingestion Response", response, {"Validate URL List": prev})["json"]


def test_completed_then_unchanged_on_repeat(backend):
    first = process(call_backend(backend, [A, B]))
    assert first["http_status"] == 200
    r = first["response"]
    assert (r["status"], r["total_urls"], r["successful"], r["failed"], r["skipped"], r["duplicates_removed"]) == ("completed", 2, 2, 0, 0, 0)
    assert [x["status"] for x in r["results"]] == ["new", "new"] and r["results"][0]["source_title"] == "Eiffel Tower"
    again = process(call_backend(backend, [A, B]))["response"]  # same payload again: nothing is re-processed
    assert again["status"] == "completed" and [x["status"] for x in again["results"]] == ["unchanged", "unchanged"]


def test_partial_when_backend_reports_a_failed_url(tmp_path, settings):
    env = ApiEnv(tmp_path, settings)
    out = process(call_backend(env, [A, "https://missing.example/x"]))
    r = out["response"]
    assert out["http_status"] == 207 and (r["status"], r["successful"], r["failed"], r["total_urls"]) == ("partial", 1, 1, 2)
    assert r["results"][1]["error_code"] == "http_error"


def test_all_failed_is_422(tmp_path, settings):
    env = ApiEnv(tmp_path, settings)
    out = process(call_backend(env, ["https://missing.example/x"]))
    assert out["http_status"] == 422 and out["response"]["status"] == "failed" and out["response"]["failed"] == 1


def test_rejected_urls_from_n8n_are_merged_into_counts_and_results(tmp_path, settings):
    env = ApiEnv(tmp_path, settings)
    rejected = vl(["ftp://x.example/a", A])["rejected_results"]
    out = process(call_backend(env, [A]), rejected=rejected, dup=2)
    r = out["response"]
    assert out["http_status"] == 207 and (r["status"], r["total_urls"], r["successful"], r["failed"], r["duplicates_removed"]) == ("partial", 2, 1, 1, 2)
    assert r["results"][-1]["rejected_by"] == "n8n" and r["results"][-1]["requested_url"] == "ftp://x.example/a"


def test_backend_duplicates_are_reported_as_skipped(tmp_path, settings):
    env = ApiEnv(tmp_path, settings)
    out = process(call_backend(env, [A, A + "?utm_source=x"]))  # same page after the backend's normalisation
    r = out["response"]
    assert r["status"] == "completed" and r["skipped"] == 1 and r["successful"] == 1


@pytest.mark.parametrize("response,status,code", [
    ({"error": "connect ECONNREFUSED 127.0.0.1:8000"}, 502, "backend_unreachable"),
    ({"error": {"message": "getaddrinfo ENOTFOUND backend.internal"}}, 502, "backend_unreachable"),
    ({"error": "timeout of 300000ms exceeded"}, 504, "backend_timeout"),
    ({"error": {"message": "ETIMEDOUT 10.0.0.5:8000"}}, 504, "backend_timeout"),
    ({"statusCode": 500, "body": {"error": {"code": "internal_error", "message": "boom"}}}, 502, "backend_error"),
    ({"statusCode": 503, "body": {"error": {"code": "vector_store_error", "message": "Vector database write failed."}}}, 502, "backend_error"),
    ({"statusCode": 422, "body": {"error": {"code": "invalid_request", "message": "at most 20 URLs per request"}}}, 502, "backend_rejected_request"),
    ({"statusCode": 404, "body": "<html>nope</html>"}, 502, "backend_rejected_request"),
    ({"statusCode": 200, "body": {"unexpected": True}}, 502, "bad_backend_response"),
    ({"statusCode": 200, "body": "plain text"}, 502, "bad_backend_response"),
    ({"statusCode": 200, "body": None}, 502, "bad_backend_response"),
])
def test_backend_failures_become_structured_errors_without_internal_details(response, status, code):
    out = process(response)
    assert out["http_status"] == status and out["response"]["status"] == "error" and out["response"]["error"]["code"] == code
    leaked = json.dumps(out["response"])
    for secret in ("127.0.0.1", "10.0.0.5", "backend.internal", "ECONNREFUSED", "boom", "<html>"):
        assert secret not in leaked
    if code == "backend_rejected_request" and response.get("statusCode") == 422:
        assert "at most 20 URLs" in out["response"]["error"]["message"]
