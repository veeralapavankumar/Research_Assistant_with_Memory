# Verification report

Honest split between what was **executed**, what was **implemented but not verified**, and known issues.
Last full run: **450 passed, 0 failed** (434 without the n8n end-to-end tests + 16 with a real n8n 2.35.7), after switching the AI provider to Gemini.

## Executed and passing
* **Unit/integration tests (pytest):** settings, ingestion (SSRF rules, redirects, size/timeouts, extraction,
  chunking, duplicates), embeddings (batching, retries, dimensions), ChromaDB (persistence incl. a real process
  restart, stale-chunk cleanup, partial-write detection, model-mismatch guard), retrieval/threshold, citation
  validation, prompt-injection neutralisation, QA outcomes, sessions (SQLite, corrupted payloads, isolation), PDF
  (Unicode, markup escaping, links), REST API, Streamlit UI (Streamlit's headless `AppTest` driving the real script
  against the real backend), Streamlit rendering safety.
* **n8n workflow executed in real n8n 2.35.7** against the real backend: 16 end-to-end tests (auth, 2-URL example,
  repeat = unchanged, force, duplicates, partial failure 207, no valid URLs 422, invalid payloads 400, malformed bodies,
  backend timeout 504, backend down 502). Running it found and fixed a real bug (no `URL` in n8n's Code sandbox).
* **Real processes:** uvicorn + `streamlit run` started separately; health, lazy container build, session creation,
  URL error handling and the 404 envelope verified over HTTP.
* **Mutation checks:** deliberately breaking stale-chunk cleanup, partial-write detection, the distance threshold,
  citation filtering, the "no chunks -> no LLM call" rule and prompt delimiter neutralisation made specific tests fail.
* **Static checks:** `pyflakes` clean on `app/`, `frontend/`, `tests/`; `compileall` clean.
* `python scripts/offline_demo.py` (real Google SDK against a stand-in Gemini server): supported question with citation, exact not-found reply, partial ingestion
  failure, restart persistence, PDF content.

## Implemented but NOT verified
* **Real Gemini embeddings and real Gemini answers.** No call to Google was ever made (no key, no network access in the
  development environment); the real SDK was exercised against a stand-in server. Real answer quality, real citation
  behaviour, the right `SIMILARITY_THRESHOLD` and model-parameter compatibility (e.g. `LLM_TEMPERATURE`) are unknown
  until you run it with your keys. Calibrate the threshold on your own questions.
* **Fetching real websites** end to end (the SSRF-safe loader is unit-tested with mock transports and a fake resolver;
  TLS certificate checks against pinned IPs, real redirects and real robots/anti-bot behaviour are untested).
* **Docker build/compose**, n8n in Docker, importing the workflow through the n8n web UI.
* **Visual appearance** of the Streamlit UI in a browser (behaviour and content are tested, not looks).
* **No RAG quality evaluation (Phase 8):** no evaluation dataset or RAGAS run exists, so no retrieval/faithfulness
  scores are claimed.

## Security review (summary)
Done: secrets only from environment, redacted in logs, never in API responses/UI; SSRF protections (public IPs only,
pinned IP, revalidated redirects, ports 80/443, size/time limits, no env proxies); prompt-injection delimiters;
answer/citation validation; UI never renders model output as HTML, strips images/links, plain-text warnings;
SQL parameterised; PDF text escaped; error messages generic.

| Severity | Finding | Status |
|---|---|---|
| High (deployment) | The REST API has **no authentication** | Open. Keep it on localhost/private network; add auth/reverse proxy before exposing it |
| Medium | n8n -> backend is plain HTTP with no shared secret | Open (same mitigation) |
| Medium | Support-of-claim check is heuristic only | Documented; warnings are hints, not proof |
| Medium | Real-service behaviour unverified (see above) | Open |
| Low | Chroma writes are serialised per process only (not across processes) | Documented |
| Low | No request-size limit beyond field limits (max 2000-char question, 50 URLs) | Open |
| Fixed | n8n Code node used `URL` (absent in n8n's sandbox) | Fixed, covered by tests |
| Fixed | Verification note echoed attacker-controlled URLs | Fixed (count only; UI plain text) |
| Fixed | Marker removal left stray spaces; wrapper `div`s with sidebar-like class names were dropped | Fixed, tested |

## Deployment readiness
Suitable for **local/demo use** by one trusted user. **Not production-ready** (no auth, no real-service verification,
no monitoring, Docker files unverified).
