# Research Assistant With Memory

Multi-source RAG app: ingest URLs, store embeddings in persistent ChromaDB, ask
questions across all sources, get grounded answers with URL citations, keep
multi-session history, export Q&A as PDF.

**Status: 450 tests passing. Phases 1-7 delivered; Phase 8 review and Docker files included (Docker unverified).** See `docs/verification.md` for what was executed and what was not.

| Phase | Scope | Status |
|---|---|---|
| 1 | Foundation: settings, logging, errors, `/health` | Done |
| 2 | URL ingestion (SSRF-safe fetch, extract, clean, chunk) | Done |
| 3 | Embeddings + persistent ChromaDB + retrieval | Done |
| 4 | Gemini RAG answers + citation validation | Done |
| 5 | Streamlit UI (+ sessions, PDF export, REST API) | Done |
| 6 | n8n webhook workflow | Done, executed in real n8n 2.35.7 (see `docs/n8n.md`) |
| 7 | Sessions + PDF export | Done (delivered with Phase 5, hardened in Phase 7) |
| 8 | QA / security review | `docs/verification.md`; no live-service evaluation |

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)
```

## Run
```bash
uvicorn app.main:create_app --factory --reload
curl http://localhost:8000/health
```

## Test
```bash
python -m pytest -v
```

## Configuration
See `.env.example` (every variable is commented there; `docs/gemini.md` explains the AI settings and free-tier limits). `GEMINI_API_KEY` is the only required secret; the
app refuses to start without them. Empty values (`KEY=`) count as unset.

`SIMILARITY_THRESHOLD` is a **maximum cosine distance** (ChromaDB returns
distance, lower = more similar, range 0..2). Empty = no cut-off.

## Changing the LLM or embedding provider
Search the code for these markers:
- `# [LLM-PROVIDER]`: the Gemini key/model/settings for answers (`app/llm/gemini_client.py`, `app/providers/gemini.py`)
- `# [EMBEDDING-PROVIDER]`: the Gemini embedding model/dimensions (`app/embeddings/embedding_service.py`); changing it requires re-indexing
Both use the same free `GEMINI_API_KEY`. See `docs/gemini.md`.

## Error format
All errors: `{"error": {"code": "...", "message": "...", "details": ...}}`.
Unexpected errors return a generic 500; details go to server logs only.

## Security notes (Phase 1)
- Secrets come only from the environment; `.env` is git-ignored.
- Logs redact known secret values; validation errors never echo inputs.
- `/health` returns non-secret config only.

## Phase 2: ingestion (`app/ingestion/`)
`UrlLoader` (SSRF-safe fetch) -> `extract_content` -> `clean_text` -> `chunk_text`, orchestrated by
`IngestionService.ingest_url(s)`, which returns structured results (`new`, `updated`, `unchanged`,
`skipped_duplicate`, `failed` with an `error_code`). Document ids are `doc_<sha256(normalised final URL)[:16]>`,
chunk ids `<document_id>-<index:05d>`; both are deterministic.

SSRF protection: http/https only, ports 80/443 only, no credentials, every resolved IP must be public,
the validated IP is pinned for the connection, redirects are re-validated, env proxies are ignored,
timeouts + 5 MB decoded-size cap + HTML-only content types.

## Phase 3: embeddings and vector store
- `app/embeddings/embedding_service.py`: batching (default 100), retries with backoff for rate limits and
  transient errors, dimension validation, safe error messages. `[EMBEDDING-PROVIDER]`
- `app/vectorstore/chroma_client.py`: persistent collection, cosine distance, model-mismatch guard,
  `replace_document` (upsert, then delete only that document's stale chunks), duplicate detection.
- `app/vectorstore/retriever.py`: question -> top-k chunks, optional `source_urls` filter, threshold.
- `app/services/indexing_service.py`: ingest + embed + store; one URL failing never affects others.

**Distance and threshold:** the collection uses cosine distance (`1 - cosine_similarity`, range 0..2,
lower is better). `SIMILARITY_THRESHOLD` is a *maximum distance*: chunks with `distance <= threshold`
are kept; empty = no cut-off. It is applied after top-k, so fewer than `top_k` results (or none) can come
back; none means "not found". Calibrate it on real questions in Phase 8.

**Changing the embedding model or dimensions** changes the vector space. The store refuses to open a
collection indexed with a different model; use a new `CHROMA_COLLECTION_NAME` and re-index.

**Changing `CHUNK_SIZE`/`CHUNK_OVERLAP`** does not change a page's content hash, so unchanged pages are
skipped; re-ingest with `force=True` to rebuild chunks.

Nothing in the app deletes or resets the database: Chroma `allow_reset` is off and the only deletion is
the removal of a re-ingested document's own stale chunks.

## Phase 4: grounded answers (`app/llm`, `app/services`)
`QAService.ask(question)`: embed -> retrieve (threshold) -> build numbered, de-duplicated source context ->
Gemini -> validate citations -> `QAResult` (answer, `sources`, retrieval details, warnings, `found`).

- **Not found:** the exact text `Not found in the provided sources.` is returned when nothing passes the
  threshold (the model is not even called), when the model says so, or when its answer has no valid citation.
- **Citations:** sources are numbered per page. Unknown `[n]` are removed, answers without any valid citation are
  discarded, inline URLs that are not provided sources are removed, numbering is normalised and the
  `Sources:` block is generated by the application from retrieved data only (never by the model).
- **Prompt injection:** webpage text is delimited, tag-neutralised and declared untrusted in system + user prompts.
- **Limits:** the support check is a heuristic. `warnings` flag cited sentences with numbers missing from the
  source or low wording overlap; nothing proves a source *substantiates* a claim. Treat them as hints.
- **Changing the LLM provider:** search for `# [LLM-PROVIDER]` (only `app/llm/gemini_client.py`, `app/providers/gemini.py`, settings, the
  container and `.env.example`). Everything else uses `app/llm/base.py:LLMClient`.

## Phase 5: running the application
Two processes: the FastAPI backend and the Streamlit UI (a thin HTTP client; it never imports backend code and
never sees API keys).
```bash
pip install -r requirements.txt
cp .env.example .env                       # set GEMINI_API_KEY (backend only)

# terminal 1: backend
uvicorn app.main:create_app --factory --port 8000

# terminal 2: UI
streamlit run frontend/app.py              # http://localhost:8501
```
The UI reads only `BACKEND_URL` (environment or `.env`, default `http://localhost:8000`).

**Using it:** paste one or more URLs in the sidebar and press *Add to knowledge base* (progress and per-URL
results are shown; add more at any time). Ask questions in the chat; sources under each answer link to the
original pages. *New conversation* starts a fresh chat, past chats are listed in the sidebar and restored with
one click, and *Export PDF* downloads the complete current conversation. The optional *Limit answers to specific
sources* selector filters retrieval by URL.

**Persistence:** knowledge base = `CHROMA_PERSIST_DIRECTORY`; conversations = `SESSIONS_DB_PATH` (SQLite).
They are independent: chats never touch documents and ingesting never touches chats. Both survive restarts.

**Security notes:** the backend API has no authentication, so keep it on localhost (default) or behind your own
auth/reverse proxy. Model output is never rendered as HTML; images and inline links are stripped and `$` escaped.
Verification notes are plain text. The UI loads no secrets.

**PDF fonts:** non-Latin text needs a Unicode font. DejaVu Sans is detected automatically if installed, or set
`PDF_FONT_PATH`. Without one, unsupported characters are printed as `?`.

See `docs/api.md` for the REST endpoints.

## Quick check (no API keys needed)
```bash
python -m pytest -q                    # unit + integration tests (n8n/Node tests skip if those tools are missing)
python scripts/offline_demo.py         # 3 end-to-end cases through the real backend, fully offline
```

## Phase 6/7/8 and deployment
* **n8n webhook:** `docs/n8n.md` (setup, example request/response, status codes, what was executed).
* **Sessions + PDF:** `GET /api/v1/sessions/{id}` returns every message with its `payload` (citations/sources,
  retrieval details, warnings); corrupted stored payloads degrade to "no details" instead of breaking the chat.
  The PDF lists title, session title, session ID, export date, every Q&A, sources and clickable URLs.
* **Docker:** `Dockerfile` and `docker-compose.yml` (backend, frontend, n8n, persistent volumes). They were
  written but **not built or run** (no Docker in the development environment).
* **Review:** `docs/verification.md`.
