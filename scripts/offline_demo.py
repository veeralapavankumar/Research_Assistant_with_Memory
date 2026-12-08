"""Three quick test cases through the REAL backend (FastAPI + ChromaDB + SQLite + PDF), fully offline.

The real google-genai SDK is used, but it talks to a stand-in server that imitates Gemini (bag-of-words embeddings,
an extractive 'model'), and web pages are served from memory. So this proves the
application logic (ingestion, retrieval, citation validation, not-found rule, sessions, PDF), not the behaviour of
the real Gemini service. Run:  python scripts/offline_demo.py
"""
from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pypdf import PdfReader  # noqa: E402

from app.config.settings import Settings  # noqa: E402
from tests.api_env import ApiEnv  # noqa: E402
from tests.fakes_llm import extractive_reply  # noqa: E402
from tests.gemini_transport import API_KEY, GeminiStandIn  # noqa: E402

A, B = "https://a.com/eiffel", "https://c.com/bees"


def main() -> int:
    settings = Settings(_env_file=None, gemini_api_key=API_KEY)  # the stand-in checks the key like Google does
    standin = GeminiStandIn(reply=extractive_reply)  # the REAL google-genai SDK talks to this stand-in server
    env = ApiEnv(Path(tempfile.mkdtemp()), settings, sdk_standin=standin)
    api, failures = env.client, []

    def check(label: str, ok: bool) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            failures.append(label)

    print("Setup: ingest two pages (+ one unsupported scheme, one missing page)")
    ing = api.post("/api/v1/ingestion/urls", json={"urls": [A, B, "ftp://files.example/x", "https://missing.example/p"]}).json()
    for r in ing["results"]:
        print(f"    {r['status']:<8} {r['requested_url']}  {r.get('error_message') or ''}")
    session = api.post("/api/v1/sessions").json()

    print("\nCase 1: supported question -> grounded answer with a validated citation")
    r1 = api.post("/api/v1/qa/ask", json={"question": "How tall is the Eiffel Tower?", "session_id": session["id"]}).json()
    print("    " + r1["formatted_answer"].replace("\n", "\n    "))
    check("answer found and mentions 330 metres", r1["found"] and "330 metres" in r1["answer"])
    check("citation [1] maps to the original URL", r1["sources"][0]["url"] == A and "[1]" in r1["answer"])

    print("\nCase 2: unsupported question -> exact not-found response, no sources")
    r2 = api.post("/api/v1/qa/ask", json={"question": "quantum chromodynamics lattice gauge theory", "session_id": session["id"]}).json()
    print(f"    {r2['answer']!r}  (reason: {r2['reason']})")
    check('answer is exactly "Not found in the provided sources."', r2["answer"] == "Not found in the provided sources." and not r2["found"])
    check("no sources listed", r2["sources"] == [])

    print("\nCase 3: invalid / unreachable URLs are reported per URL, the rest still succeed")
    check("2 ingested, 2 failed, batch status partial", (ing["successful"], ing["failed"], ing["status"]) == (2, 2, "partial"))
    codes = {r["requested_url"]: r["error_code"] for r in ing["results"] if r["status"] == "failed"}
    check("ftp:// -> invalid_url, missing page -> http_error",
          codes == {"ftp://files.example/x": "invalid_url", "https://missing.example/p": "http_error"})

    print("\nExtras: persistence and export")
    env.boot()  # restart the application over the same files
    detail = env.client.get(f"/api/v1/sessions/{session['id']}").json()
    check("conversation survives a restart (4 messages)", len(detail["messages"]) == 4)
    check("knowledge base survives a restart (2 documents)", env.client.get("/api/v1/documents").json()["document_count"] == 2)
    pdf = env.client.get(f"/api/v1/sessions/{session['id']}/export.pdf").content
    text = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    check("PDF contains questions, answers and the source URL", all(s in text for s in ("How tall is the Eiffel Tower?", "330 metres", A)))

    sent = {k: len(standin.calls(k)) for k in (":batchEmbedContents", ":generateContent")}
    check(f"SDK sent real-format requests ({sent[':batchEmbedContents']} embedding, {sent[':generateContent']} generation)",
          sent[":batchEmbedContents"] >= 3 and sent[":generateContent"] == 1)
    print(f"\n{'ALL CHECKS PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
