# REST API (v1)

Base URL `http://localhost:8000`. All errors use `{"error": {"code", "message", "details"?}}`.

| Method & path | Purpose |
|---|---|
| `GET /health` | Liveness + dependency/config status (no secrets) |
| `POST /api/v1/ingestion/urls` | Body `{"urls": [...], "force": false}`; per-URL results (`new`, `updated`, `unchanged`, `skipped_duplicate`, `failed` + `error_code`). Always HTTP 200 unless the request is invalid (422) |
| `GET /api/v1/documents` | `{document_count, chunk_count, embedding_model, documents[]}` |
| `POST /api/v1/qa/ask` | Body `{"question", "session_id"?, "top_k"?, "source_urls"?}`. Returns `answer`, `found`, `formatted_answer`, `sources[]`, `retrieval`, `warnings`, `reason`. With `session_id` the exchange is saved (after success only); without it nothing is stored |
| `POST /api/v1/sessions` | Create a conversation (`{"title"?}`) -> 201 |
| `GET /api/v1/sessions` | Conversations, most recently active first |
| `GET /api/v1/sessions/{id}` | Conversation with all messages (assistant messages carry sources/retrieval/warnings) |
| `GET /api/v1/sessions/{id}/export.pdf` | PDF of the complete conversation |

Status codes: 404 `session_not_found`; 422 `validation_error` / `invalid_request`; 502 `embedding_error`,
`embedding_auth_error`, `embedding_quota_exhausted`, `llm_error`, `llm_auth_error`, `llm_quota_exhausted`
(Gemini problems; see `docs/gemini.md`); 503 `vector_store_error`, `session_store_error`;
500 `internal_error` (generic, details only in server logs).

Not-found answers are normal results (`found: false`, answer exactly `Not found in the provided sources.`),
not errors.
