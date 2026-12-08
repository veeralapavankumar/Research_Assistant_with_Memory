# n8n webhook integration (Phase 6)

An n8n workflow receives URLs over an authenticated webhook, validates them, calls the Python backend and returns a
structured JSON result.

```
POST /webhook/ingest-urls  (header X-Webhook-Secret)
  -> Webhook -> Workflow Config -> Validate Request -> Request Valid? -> Validate URL List -> Any Valid URLs?
  -> HTTP Request to Python Backend (POST /api/v1/ingestion/urls) -> Process Ingestion Response -> Return Webhook Response
```
Files: `n8n/research-ingestion.workflow.json` (the export to import), `n8n/code/*.js` (readable source of the three Code
nodes), `n8n/build_workflow.py` (regenerates the JSON from them; a test fails if they drift apart).

## What was actually executed
Tested with **n8n 2.35.7** (installed from npm) running the exported workflow, against the real FastAPI backend (real
ChromaDB + SQLite + ingestion pipeline). `tests/test_n8n_e2e.py` (16 tests) imports the credential and workflow with
n8n's own CLI, publishes it, starts n8n and calls the webhook over HTTP. All passed.

Faked in that run: the AI calls (Gemini embeddings and answers) and the web pages (served from memory). **Not tested:** real Gemini
calls, fetching real websites through the webhook, importing through the n8n web UI, Docker-based n8n,
queue mode, HTTPS. The e2e test is skipped automatically when n8n is not installed (set `N8N_BIN` to run it).

Running it for real found a bug the plain-Node tests had missed: n8n's Code-node sandbox has **no `URL` constructor**.
`Validate URL List` therefore parses URLs with regular expressions, and the Node test harness now runs Code nodes in a
bare sandbox so this cannot recur.

## Setup
1. **Start the backend** (`uvicorn app.main:create_app --factory --port 8000`).
2. **Start n8n** (e.g. `npx n8n`, or Docker). n8n 2.x blocks `$env` in nodes by default; the workflow does not use it.
3. **Create the credential** (Credentials -> Create -> *Header Auth*):
   name it **`Webhook Shared Secret`**, header name **`X-Webhook-Secret`**, value = a long random secret
   (e.g. `python -c "import secrets; print(secrets.token_urlsafe(32))"`). The secret is stored encrypted by n8n and is
   never part of the workflow JSON.
4. **Import** `n8n/research-ingestion.workflow.json` (Workflows -> Import from file). Open the **Webhook** node and make
   sure the credential above is selected.
5. **Set the backend address** in the **Workflow Config** node: `backend_url` (default `http://localhost:8000`; from a
   Docker n8n use `http://host.docker.internal:8000`, or `http://backend:8000` in docker-compose). `max_urls`
   (default 20) must not exceed the backend's `MAX_URLS_PER_REQUEST`.
6. **Publish/activate** the workflow. The *Test URL* (`/webhook-test/ingest-urls`) only works while "Listen for test
   event" is active; the *Production URL* (`/webhook/ingest-urls`) works once the workflow is published.

CLI alternative (what the e2e test does): `n8n import:credentials --input=creds.json`,
`n8n import:workflow --input=research-ingestion.workflow.json`, `n8n publish:workflow --id=researchIngestion`,
then (re)start n8n.

## Request
```bash
curl -X POST http://localhost:5678/webhook/ingest-urls \
  -H "Content-Type: application/json" -H "X-Webhook-Secret: $SECRET" \
  -d '{"urls": ["https://example.com/article-1", "https://example.com/article-2"], "force": false}'
```
`urls`: 1-20 strings. `force` (optional boolean): re-ingest even if the page is unchanged.

## Responses (captured from the real run; long fields shortened)
**200 completed**
```json
{"status": "completed", "total_urls": 2, "successful": 2, "failed": 0, "skipped": 0, "duplicates_removed": 0,
 "results": [{"status": "new", "requested_url": "https://example.com/article-1", "source_url": "https://example.com/article-1",
              "document_id": "doc_c9fb1023adc25cbc", "source_title": "Article One", "chunk_count": 3,
              "ingested_at": "2026-11-29T03:38:05+00:00", "error_code": null, "error_message": null}, "..."]}
```
Sending the same request again returns `"status": "unchanged"` for each result (nothing is re-embedded).

**207 partial** (some URLs failed): `{"status": "partial", "total_urls": 3, "successful": 1, "failed": 2, "results": [ ...,
{"status": "failed", "requested_url": "https://example.com/missing", "error_code": "http_error", "error_message": "Server returned HTTP 404."},
{"status": "failed", "requested_url": "ftp://files.example/x", "error_code": "invalid_url", "rejected_by": "n8n", "error_message": "Only http and https URLs are supported."}]}`

| HTTP | `status` / source | Meaning |
|---|---|---|
| 200 | `completed` | every URL ingested or already up to date |
| 207 | `partial` | at least one success and at least one failure (see `results`) |
| 422 | `failed` | no URL could be ingested (`no_valid_urls`, or all backend results failed) |
| 400 | `error` | bad body: `invalid_payload`, `too_many_urls` |
| 403 | plain text `Authorization data is wrong!` (from n8n) | missing/wrong `X-Webhook-Secret` |
| 422 | `{"code":422,"message":"Failed to parse request body",...}` (from n8n) | malformed JSON with a JSON content type |
| 502 | `error` | `backend_unreachable`, `backend_error`, `backend_rejected_request`, `bad_backend_response` |
| 504 | `error` | `backend_timeout` (the backend did not answer within the HTTP node's 300 s) |

Error bodies look like `{"status": "error", "error": {"code": "...", "message": "..."}}` and never include internal
hosts, ports or secrets. The two responses produced by n8n itself (403, malformed JSON) are n8n's own format.

## Duplicates, partial failures and timeouts
* The workflow removes duplicate URLs inside one request (same scheme/host/path ignoring case, trailing slash and
  `#fragment`; reported as `duplicates_removed`). The backend additionally skips pages that normalise to the same URL
  and pages whose content is unchanged (`unchanged`, `skipped`), so repeating a request is cheap and safe.
* One bad URL never blocks the others; rejected URLs appear in `results` with `rejected_by: "n8n"`.
* The backend processes URLs one after another inside a single HTTP call; the HTTP node waits up to 300 000 ms (change
  `options.timeout` in `n8n/build_workflow.py`). After a 504, repeat the same request: finished pages are skipped.

## Limits
* The n8n URL check is only a coarse first filter. The backend re-validates everything and enforces the SSRF rules.
* The backend API itself has no authentication: keep it on a private network/localhost and let only n8n reach it.
* With a free Gemini key, ingestion can pause for the advised rate-limit delay (up to ~70 s per retry, see `docs/gemini.md`), so
  large batches may approach the 300 s HTTP timeout: send fewer URLs per request or raise the timeout.
* The webhook responds only after ingestion finishes (n8n "Respond to Webhook"), so callers need a generous timeout.
* The backend's `N8N_WEBHOOK_SECRET` setting is only a reference copy; the secret is enforced by n8n's credential.
