# Using the Gemini API (free tier)

The application uses **one external AI service: the Gemini API**, with a single key (`GEMINI_API_KEY`) for both
answers and embeddings. Nothing else (OpenAI, Anthropic, ...) is needed.

## 1. Get a free key
1. Open <https://aistudio.google.com/apikey> and sign in with a Google account.
2. Create an API key (the free tier needs no payment method).
3. Put it in `.env`: `GEMINI_API_KEY=<your key>`. Never commit it or paste it into chats, issues or screenshots.

## 2. Verify it with one command
```bash
python scripts/gemini_smoke_test.py
```
Makes about 3 embedding and 2 answer requests: embeds text, ingests a built-in sample page into a temporary
database, asks one supported and one unsupported question and checks the cited answer and the exact
`Not found in the provided sources.` reply. Without internet or a key it explains what to do.
`python scripts/gemini_smoke_test.py --offline` runs the same script against a local stand-in (no key needed).

## 3. Models
Defaults (both free of charge on the Gemini API free tier according to Google's pricing page, December 2026):

| Purpose | Setting | Default | Notes |
|---|---|---|---|
| Answers | `LLM_MODEL` | `gemini-3.1-flash-lite` | Cheap, fast, thinking off by default. Other models listed as free that day: `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-2.5-flash-lite` |
| Embeddings | `EMBEDDING_MODEL` | `gemini-embedding-001` | Text only, up to 2048 tokens per text. `gemini-embedding-2` is **not supported** here (no task types; merges a list into one vector) |

Model availability and free-tier eligibility change. If you see "does not know the configured model name", pick a model
that is free on **your** account in AI Studio (<https://aistudio.google.com/>) and set `LLM_MODEL` accordingly.

**Thinking.** Gemini 3 models count "thinking" tokens inside `LLM_MAX_TOKENS`, so the app pins thinking low:
`LLM_THINKING_LEVEL=minimal` (default). `gemini-3.8-flash` does not support `minimal`: use `low`. For Gemini **2.5**
models use `LLM_THINKING_BUDGET=0` instead (set one of the two, never both; the app refuses both).

**Temperature.** Left unset (model default) because Google advises against lowering it for Gemini 3. Set
`LLM_TEMPERATURE` only if you need it.

## 4. Embedding details
* Chunks are embedded as `RETRIEVAL_DOCUMENT` and questions as `RETRIEVAL_QUERY` (Google's asymmetric pairing),
  always with the same model and size.
* `EMBEDDING_DIMENSIONS=768` by default (Google lists 768, 1536 and 3072 as recommended; 768 stores 4x less).
  Vectors shorter than 3072 are L2-normalised by the app because the API does not do it for this model.
* **Changing the model or dimensions changes the vector space.** The database refuses mixed models; use a new
  `CHROMA_COLLECTION_NAME` and re-ingest (or delete the old `storage/chroma_db`).
* **Similarity threshold:** distance values are specific to the embedding model, and no reference values for
  Gemini embeddings were measured here. Leave `SIMILARITY_THRESHOLD` empty at first, look at the distances shown in
  the "Retrieval details" panel for questions you know are covered and not covered, then set a maximum distance
  between the two groups.

## 5. Free-tier limits and what the app does about them
Limits are per project and per model (requests per minute, tokens per minute, requests per day) and are shown in
AI Studio; they are low. Therefore:
* HTTP 429 (rate limit) is retried with exponential backoff, waiting at least the delay Google reports (+1 s),
  up to `EMBEDDING_MAX_RETRIES` / `LLM_MAX_RETRIES`.
* A **daily** quota error is never retried; you get "The Gemini free-tier daily quota is used up. It resets at
  midnight Pacific time ..." (`embedding_quota_exhausted` / `llm_quota_exhausted`).
* Network problems are retried 3 times, then reported as "Could not reach the Gemini API".
* Ingesting many pages quickly can hit the per-minute token limit. Ingest in smaller groups or just wait: the call
  continues after the advised delay. n8n callers should allow for this (see `docs/n8n.md`).

## 6. Privacy (free tier)
On the free tier Google may use submitted content (your questions and the retrieved page text sent to the model, and
the text sent for embedding) to improve its products. Do not ingest confidential or personal documents with a free key.

## 7. Error messages
| Message (shortened) | Code | Meaning / fix |
|---|---|---|
| rejected the API key or its permissions | `embedding_auth_error`, `llm_auth_error` | Wrong, revoked or restricted key: check `GEMINI_API_KEY` |
| does not know the configured model name | `embedding_error`, `llm_error` | Model name wrong or not available to you: see section 3 |
| rate limiting requests | `embedding_error`, `llm_error` (retryable) | Free-tier per-minute limit: wait a minute |
| daily quota is used up | `embedding_quota_exhausted`, `llm_quota_exhausted` | Resets at midnight Pacific time; or choose another free model |
| blocked this response (safety filters) | `llm_malformed_response` | Gemini declined; rephrase |
| ran out of output tokens | `llm_malformed_response` | Raise `LLM_MAX_TOKENS` or lower the thinking level |
| Could not reach the Gemini API | `embedding_error`, `llm_error` (retryable) | No internet / blocked network / proxy |

## 8. What has and has not been verified
Verified by tests: the exact requests the real Google SDK sends (`batchEmbedContents` with task type and
`outputDimensionality`, `generateContent` with system instruction, token limit and thinking configuration), parsing of
answers, thought summaries, token-limit and safety-block responses, classification of real Google error JSON (rate
limit with retry delay, daily quota, invalid key, unknown model, overload) and network failures.
**Not verified:** any call to the real Google servers (the development environment had neither a key nor access), so
the free-tier eligibility of the default models, real rate limits, real answer quality and whether the SDK's default
API version accepts the thinking settings for your model are confirmed only by your first run of
`python scripts/gemini_smoke_test.py`.

## 9. Switching provider again
Everything Gemini-specific is marked `# [LLM-PROVIDER]` / `# [EMBEDDING-PROVIDER]` (`grep -rn "PROVIDER" app`). Write
a class with the same methods as `GeminiClient` (`generate(system=..., user=...)`) and/or `EmbeddingService`
(`embed_documents`, `embed_query`), and swap the two lines in `app/api/dependencies.py`.
