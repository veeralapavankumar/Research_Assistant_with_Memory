# Architecture (Phases 1-5)

## Principles
- Separate packages: `ingestion`, `embeddings`, `vectorstore`, `llm`, `services`,
  `export`, `api`, `config`; frontend and n8n talk only to FastAPI.
- Knowledge (ChromaDB) and conversations (SQLite) are stored independently.
- Providers are isolated: only `app/llm/gemini_client.py`, `app/embeddings/embedding_service.py` and
  `app/providers/gemini.py` import Google's SDK (markers `[LLM-PROVIDER]`, `[EMBEDDING-PROVIDER]`).

## Implemented
- `app/config/settings.py`: validated `Settings` (pydantic-settings), cached `get_settings()`.
- `app/config/logging_config.py`: idempotent logging + secret-redacting filter.
- `app/api/errors.py`: `AppError` hierarchy and uniform error envelope.
- `app/api/schemas.py`: shared schemas.
- `app/api/routes/health.py`: `GET /health` (status, dependency states, non-secret config).
- `app/config/status.py`: local dependency checks (key configured, storage writable); no network calls. `status` is `degraded` if a required dependency is unusable.
- `app/main.py`: `create_app()` factory (run with `--factory`; importing the module
  does not require secrets, which keeps tests and tooling simple).

## Planned data design
Chunk metadata: chunk_id, document_id, source_url, source_title, chunk_index,
content_hash, ingested_at, document_version. IDs are deterministic
(`hash(normalized_url + chunk_index)`), so re-ingestion upserts only that URL.

## Retrieval semantics
Cosine distance, lower is better; threshold = maximum allowed distance.

## Dependencies
Each phase adds only the packages it uses. Phase 1: fastapi, uvicorn, pydantic,
pydantic-settings, python-dotenv, pytest, httpx.

## Phase 2: ingestion pipeline
```
URL -> validate_url_syntax -> resolve (all IPs public) -> pinned-IP GET (manual, re-validated redirects)
    -> extract_content (strip noise, keep headings/lists/tables/code) -> clean_text -> chunk_text
    -> ChunkRecord(chunk_id, document_id, source_url, source_title, chunk_index, content, ingested_at, content_hash)
```
- Identity = normalised *final* URL (lower-case host, no fragment/default port/tracking params, sorted query,
  no trailing slash). `content_hash` = SHA-256 of the cleaned text.
- `IngestionService` only reads a `DocumentRegistry`; the store records a document as indexed only after
  a successful write, so a failed run can never look "unchanged".
- Error codes: invalid_url, unsafe_url, timeout, network_error, http_error, redirect_error,
  response_too_large, unsupported_content, empty_content, parsing_error, unexpected_error.

## Phase 3: embeddings and vector store
```
IngestionResult.chunks -> EmbeddingService.embed_documents (batched, retried, dimension-checked)
                       -> ChromaStore.replace_document (upsert by stable id, then delete own stale chunks)
question -> EmbeddingService.embed_query (same model) -> ChromaStore.query -> Retriever (threshold) -> RetrievedChunk
```
- Chunk metadata in Chroma: document_id, source_url, source_title, chunk_index, chunk_total, ingested_at,
  content_hash, embedding_model.
- Registry semantics (`ChromaStore.get_content_hash`): returns the hash only if the number of stored chunks
  equals `chunk_total`; chunk 0 (which carries the hash) is written last. Partial writes are rebuilt.
- Retrieval metric: cosine distance, lower is better; threshold = maximum distance (see README).
- Errors: `embedding_error`, `embedding_auth_error`, `embedding_dimension_error`, `vector_store_error`,
  `embedding_model_mismatch`, `vector_dimension_error`.
- Concurrency: writes to one process are serialised with a lock; multi-process writers are not coordinated.


## Phase 4: answer generation
```
question -> Retriever (threshold) -> build_contexts (dedupe, merge overlap, budget, number per page)
         -> prompt (SYSTEM_PROMPT + <sources> + <question>) -> LLMClient.generate
         -> CitationService.process (validate/renumber/strip) -> QAResult
```
- `context_builder`: sources numbered per page by best distance; identical text within a page and repeated chunk
  ids are dropped; adjacent chunks are merged with their overlap trimmed; chunks beyond `MAX_CONTEXT_CHARS`
  are skipped (least relevant first) and reported as `context_budget`.
- `citation_service`: deterministic guarantees (every `[n]` maps to a sent source; no uncited answers; no
  invented URLs) plus heuristic support warnings (see README limits).
- Errors from retrieval/LLM propagate as typed exceptions; "not found" is a normal result.
- Provider isolation: only `app/llm/gemini_client.py` and `app/providers/gemini.py` import the Google SDK (`[LLM-PROVIDER]`).

## Phase 5: API, sessions, PDF, UI
```
Streamlit (frontend/) --HTTP--> FastAPI routes --> Container (lazy) --> ChatService / IndexingService / SessionService
                                                         |-- ChromaStore (knowledge base)   |-- SQLite (conversations)
```
- `app/api/dependencies.py`: the container is built on first use, so `/health` and app startup never touch
  storage; every collaborator can be injected for tests.
- `ChatService.ask`: verifies the session first (404 before any paid call), answers, then saves question and
  answer atomically only on success. A failed answer is never stored.
- `SessionService` (SQLite, WAL): `sessions` + `messages` (assistant payload as JSON: sources, retrieval,
  warnings, found). Independent of Chroma.
- `pdf_generator`: ReportLab; text XML-escaped; only http(s) URLs linked; optional Unicode font.
- Frontend modules: `api_client` (HTTP), `state` (session-state helpers, backend is the source of truth),
  `rendering` (pure, safe-display helpers), `components/{sidebar,header,chat}`.
- UI ingests one URL per request so the progress bar is real; empty conversations are not listed;
  the PDF is cached per (session, message count).

## Known limits
Single-process write lock for Chroma; no API authentication; the UI has been tested with Streamlit's headless
test harness (behaviour and content), not visually in a browser; the embedding/LLM/web fetch paths are tested
with fakes, not against live services.
