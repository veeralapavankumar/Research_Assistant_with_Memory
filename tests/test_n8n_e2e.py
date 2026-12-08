"""End-to-end: a REAL n8n instance runs the exported workflow against the REAL backend app.

Skipped unless an n8n binary is available (``N8N_BIN`` or ``n8n`` on PATH, or /opt/n8n-rt). Nothing here is
mocked on the n8n side: the workflow JSON is imported with n8n's own CLI, activated, and called over HTTP.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from tests.n8n_support import ROOT, load_workflow

N8N_BIN = os.environ.get("N8N_BIN") or shutil.which("n8n") or (
    "/opt/n8n-rt/node_modules/.bin/n8n" if Path("/opt/n8n-rt/node_modules/.bin/n8n").exists() else None)
pytestmark = [
    pytest.mark.skipif(not N8N_BIN, reason="n8n is not installed (set N8N_BIN to run the end-to-end test)"),
    pytest.mark.skipif(sys.platform == "win32", reason="the end-to-end test uses POSIX process groups"),
]

SECRET = "e2e-shared-secret-7f3c9a1d"
A1, A2 = "https://example.com/article-1", "https://example.com/article-2"
MAIN, FAST = "ingest-urls", "ingest-urls-fast"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(url: str, timeout: float, ok=lambda r: r.status_code == 200, proc=None) -> None:
    deadline, last = time.time() + timeout, None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"process exited early with code {proc.returncode} while waiting for {url}")
        try:
            if ok(httpx.get(url, timeout=3)):
                return
        except httpx.HTTPError as exc:
            last = exc
        time.sleep(1)
    raise TimeoutError(f"{url} not ready after {timeout}s ({last})")


class Stack:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.backend_port, self.n8n_port = free_port(), free_port()
        self.backend_url = f"http://127.0.0.1:{self.backend_port}"
        self.n8n_url = f"http://127.0.0.1:{self.n8n_port}"
        self.backend_proc = self.n8n_proc = None
        self.n8n_env = {
            **os.environ, "N8N_USER_FOLDER": str(tmp / "n8n-home"), "N8N_PORT": str(self.n8n_port),
            "N8N_HOST": "127.0.0.1", "N8N_LISTEN_ADDRESS": "127.0.0.1", "N8N_ENCRYPTION_KEY": "e2e-encryption-key", "N8N_DIAGNOSTICS_ENABLED": "false",
            "N8N_VERSION_NOTIFICATIONS_ENABLED": "false", "N8N_PERSONALIZATION_ENABLED": "false",
            "N8N_HIRING_BANNER_ENABLED": "false", "N8N_SECURE_COOKIE": "false", "N8N_TEMPLATES_ENABLED": "false",
            "WEBHOOK_URL": self.n8n_url + "/", "N8N_LOG_LEVEL": "info", "NODE_ENV": "production",
            "N8N_RUNNERS_ENABLED": "true", "N8N_PUBLIC_API_DISABLED": "true",
        }

    # -- processes ------------------------------------------------------------------------------
    def start_backend(self) -> None:
        env = {**os.environ, "GEMINI_API_KEY": "AIzaSy-e2e-0000",
               "CHROMA_PERSIST_DIRECTORY": str(self.tmp / "chroma"), "SESSIONS_DB_PATH": str(self.tmp / "sessions.db"),
               "CHUNK_SIZE": "400", "CHUNK_OVERLAP": "80", "LOG_LEVEL": "WARNING"}
        self.backend_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "tests.e2e_backend:create_app", "--factory", "--host", "127.0.0.1",
             "--port", str(self.backend_port)], cwd=ROOT, env=env, stdout=open(self.tmp / "backend.log", "w"),
            stderr=subprocess.STDOUT, start_new_session=True)
        wait_for(self.backend_url + "/health", 60, proc=self.backend_proc)

    def n8n_cli(self, *args: str) -> str:
        done = subprocess.run([N8N_BIN, *args], env=self.n8n_env, capture_output=True, text=True, timeout=300)
        (self.tmp / "n8n-cli.log").open("a").write(f"$ n8n {' '.join(args)}\n{done.stdout}\n{done.stderr}\n")
        assert done.returncode == 0, f"n8n {' '.join(args)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}"
        return done.stdout + done.stderr

    def setup_n8n(self) -> None:
        creds = self.tmp / "credentials.json"
        creds.write_text(json.dumps([{"id": "researchWebhookSecret", "name": "Webhook Shared Secret",
                                      "type": "httpHeaderAuth", "data": {"name": "X-Webhook-Secret", "value": SECRET}}]))
        self.n8n_cli("import:credentials", f"--input={creds}")
        main = load_workflow()
        for node in main["nodes"]:  # what an operator does in the UI: point "Workflow Config" at their backend
            if node["name"] == "Workflow Config":
                node["parameters"]["assignments"]["assignments"][0]["value"] = self.backend_url
        fast = copy.deepcopy(main)  # variant with a 1.5 s backend timeout to exercise the timeout path
        fast.update(id="researchIngestionFast", name="Research Assistant: URL Ingestion (fast timeout)")
        for node in fast["nodes"]:
            if node["name"] == "Webhook":
                node["parameters"]["path"] = FAST
                node["webhookId"] = "11111111-2222-4333-8444-555555555555"
            if node["name"] == "HTTP Request to Python Backend":
                node["parameters"]["options"]["timeout"] = 1500
        for name, wf in (("main", main), ("fast", fast)):
            path = self.tmp / f"{name}.workflow.json"
            path.write_text(json.dumps(wf))
            self.n8n_cli("import:workflow", f"--input={path}")
        for wf_id in ("researchIngestion", "researchIngestionFast"):
            try:
                self.n8n_cli("publish:workflow", f"--id={wf_id}")
            except AssertionError:
                self.n8n_cli("update:workflow", f"--id={wf_id}", "--active=true")

    def start_n8n(self) -> None:
        self.n8n_proc = subprocess.Popen([N8N_BIN, "start"], env=self.n8n_env, cwd=self.tmp,
                                         stdout=open(self.tmp / "n8n.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        wait_for(self.n8n_url + "/healthz", 240, proc=self.n8n_proc)
        for path in (MAIN, FAST):  # wait until each production webhook is registered (POST is not a 404)
            deadline = time.time() + 120
            while httpx.post(f"{self.n8n_url}/webhook/{path}", json={}, timeout=30).status_code == 404:
                assert time.time() < deadline and self.n8n_proc.poll() is None, f"webhook {path} never registered"
                time.sleep(1)

    def stop(self) -> None:
        for proc in (self.n8n_proc, self.backend_proc):
            if proc and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)

    # -- calls ------------------------------------------------------------------------------------
    def hook(self, payload=None, *, path=MAIN, secret=SECRET, raw=None, headers=None, timeout=120) -> httpx.Response:
        h = {"X-Webhook-Secret": secret} if secret is not None else {}
        h.update(headers or {})
        url = f"{self.n8n_url}/webhook/{path}"
        if raw is not None:
            return httpx.post(url, content=raw, headers=h, timeout=timeout)
        return httpx.post(url, json=payload, headers=h, timeout=timeout)

    def documents(self) -> dict:
        return httpx.get(self.backend_url + "/api/v1/documents", timeout=30).json()


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    s = Stack(tmp_path_factory.mktemp("n8n-e2e"))
    try:
        s.start_backend()
        s.setup_n8n()
        s.start_n8n()
        yield s
    finally:
        s.stop()
        for name in ("n8n.log", "n8n-cli.log", "backend.log"):
            keep = os.environ.get("N8N_E2E_KEEP_LOGS")
            if keep and (s.tmp / name).exists():
                shutil.copy(s.tmp / name, Path(keep) / name)


# ---- authentication -----------------------------------------------------------------------------------
def test_missing_or_wrong_secret_is_rejected_and_nothing_is_ingested(stack):
    for r in (stack.hook({"urls": [A1]}, secret=None), stack.hook({"urls": [A1]}, secret="wrong-secret")):
        assert r.status_code in (401, 403)
        assert SECRET not in r.text
    assert stack.documents()["document_count"] == 0


# ---- the documented example ----------------------------------------------------------------------------------
def test_two_urls_are_ingested_and_the_response_has_the_expected_shape(stack):
    r = stack.hook({"urls": [A1, A2]})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/json")
    body = r.json()
    assert (body["status"], body["total_urls"], body["successful"], body["failed"]) == ("completed", 2, 2, 0)
    assert [x["status"] for x in body["results"]] == ["new", "new"]
    assert {x["source_title"] for x in body["results"]} == {"Article One", "Article Two"}
    assert all(x["chunk_count"] > 0 for x in body["results"]) and body["skipped"] == 0 and body["duplicates_removed"] == 0
    docs = stack.documents()
    assert docs["document_count"] == 2 and {d["source_url"] for d in docs["documents"]} == {A1, A2}


def test_repeating_the_same_request_does_not_reprocess(stack):
    before = stack.documents()
    body = stack.hook({"urls": [A1, A2]}).json()
    assert body["status"] == "completed" and [x["status"] for x in body["results"]] == ["unchanged", "unchanged"]
    assert stack.documents() == before


def test_force_reingests(stack):
    body = stack.hook({"urls": [A1], "force": True}).json()
    assert body["status"] == "completed" and body["results"][0]["status"] == "updated"


# ---- duplicates, partial failures, validation ----------------------------------------------------------------
def test_duplicate_urls_in_one_request_are_collapsed(stack):
    body = stack.hook({"urls": [A1, A1 + "/", A1 + "#top", "HTTPS://EXAMPLE.com/article-1"]}).json()
    assert (body["status"], body["total_urls"], body["duplicates_removed"]) == ("completed", 1, 3)


def test_partial_failure_returns_207_with_per_url_errors(stack):
    r = stack.hook({"urls": [A1, "https://example.com/missing", "ftp://files.example/x", A2]})
    body = r.json()
    assert r.status_code == 207 and (body["status"], body["total_urls"], body["successful"], body["failed"]) == ("partial", 4, 2, 2)
    errors = {x["requested_url"]: x["error_code"] for x in body["results"] if x["status"] == "failed"}
    assert errors == {"https://example.com/missing": "http_error", "ftp://files.example/x": "invalid_url"}


def test_no_valid_urls_returns_422(stack):
    r = stack.hook({"urls": ["ftp://x.example/a", "nonsense", 5]})
    body = r.json()
    assert r.status_code == 422 and (body["status"], body["failed"], body["error"]["code"]) == ("failed", 3, "no_valid_urls")


@pytest.mark.parametrize("payload,code", [
    ({}, "invalid_payload"), ({"urls": "https://example.com/article-1"}, "invalid_payload"), ({"urls": []}, "invalid_payload"),
    ({"urls": [A1], "force": "yes"}, "invalid_payload"), ({"urls": [f"https://s{i}.example/p" for i in range(21)]}, "too_many_urls"),
    ([A1], "invalid_payload"),
])
def test_invalid_payloads_return_400_json(stack, payload, code):
    r = stack.hook(payload)
    assert r.status_code == 400 and r.headers["content-type"].startswith("application/json")
    assert r.json()["status"] == "error" and r.json()["error"]["code"] == code


def test_non_json_or_malformed_bodies_are_rejected_cleanly(stack):
    for r in (stack.hook(raw="urls=abc", headers={"Content-Type": "text/plain"}),
              stack.hook(raw="{not json", headers={"Content-Type": "application/json"})):
        assert 400 <= r.status_code < 500 and SECRET not in r.text
    assert stack.documents()["document_count"] == 2  # nothing new was ingested by any rejected request


# ---- failure modes of the backend ----------------------------------------------------------------------------------
def test_backend_timeout_returns_504(stack):
    r = stack.hook({"urls": ["https://example.com/slow"]}, path=FAST)
    assert r.status_code == 504 and r.json()["error"]["code"] == "backend_timeout"


def test_backend_down_returns_502_without_internal_details(stack):
    os.killpg(stack.backend_proc.pid, signal.SIGTERM)
    stack.backend_proc.wait(timeout=30)
    r = stack.hook({"urls": [A1]})
    assert r.status_code == 502 and r.json()["error"]["code"] == "backend_unreachable"
    assert str(stack.backend_port) not in r.text and "ECONNREFUSED" not in r.text and SECRET not in r.text
