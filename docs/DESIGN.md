# CareerLens design

## Schema

Source of truth: [careerlens/schema.sql](../careerlens/schema.sql). Plain SQL except the FTS5 table, its triggers and `AUTOINCREMENT`
(on Postgres: `SERIAL` + a `tsvector` column with a GIN index).

| Table | Purpose | Notes |
|---|---|---|
| `companies` | One row per company | `name_key` = lowercase alphanumerics of the name, so "Acme, Inc." and "acme inc" are one company |
| `jobs` | One row per HN job post | `UNIQUE(source, source_id)` makes re-ingest idempotent; `content_hash` detects edits; `is_active` hides posts that left the thread; `remote` is NULL when unknown |
| `jobs_fts` | FTS5 keyword index (BM25) | porter stemmer; kept in sync by insert/update/delete triggers |
| `job_embeddings` | 384-dim float32 vector per job | `content_hash` and `model` columns mean only new or changed jobs are re-embedded |
| `sessions`, `messages` | Chat memory | messages are plain text (user text, assistant answer); tool calls are not stored |
| `user_profiles` | What the user told the assistant | skills (JSON array), location, remote preference, experience level; one row per session |
| `ingest_runs` | One row per refresh | counts of inserted / updated / unchanged / deactivated / skipped |

```mermaid
erDiagram
    companies ||--o{ jobs : has
    jobs ||--o| job_embeddings : "has vector"
    sessions ||--o{ messages : has
    sessions ||--o| user_profiles : has
```

## Ingestion

1. Algolia `search_by_date` for stories by `whoishiring` whose title contains "who is hiring" gives the newest N thread ids.
2. `GET /items/{id}` returns the whole comment tree in one request. Top-level comments only.
3. `parse_post` keeps comments whose first line looks like `A | B | ...`; everything else is counted as `skipped`.
4. One transaction: upsert every post, then mark jobs of those threads that were not seen in this run as inactive. An empty download
   raises instead of deactivating everything.
5. Embeddings are built for jobs that have none (or whose hash/model changed).

## Search

`hybrid` = RRF over the top 50 of BM25 and of cosine similarity: `score(d) = sum 1 / (60 + rank)`. Filters are applied in SQL inside
both rankers. Query words are quoted before they reach FTS5, so user text can never be FTS5 syntax. A repost (same company and title
as a newer active post) is hidden at query time.

## Agent contract

- Tools: `search_jobs(query, filters)`, `get_job(id)`, `update_profile(fields)`. Inputs are validated with Pydantic (`extra="forbid"`); a bad
  call goes back to the model as an `is_error` tool result so it can retry.
- Loop: call the model; on `tool_use`, run every tool call and send all results in one user message; stop at `end_turn`; at most 6 rounds.
- Final answer: JSON schema from `RankedAnswer` (`summary`, `picks[{job_id, reason}]`), validated again with Pydantic.
- Grounding (`agent.ground`): drop picks whose id no tool returned in this turn, duplicates, and reasons with a money figure not in the post.
  Cards are built from the DB, not from model text.
- Failure: model error, schema failure or round limit falls back to search only, with a visible note.

## Trade-offs taken on purpose

| Choice | Why | Cost |
|---|---|---|
| SQLite + NumPy cosine, no vector DB | ~700 rows; one file; nothing to host | Does not scale to millions of vectors |
| ONNX embeddings (fastembed), not PyTorch | Fits a 512 MB free host; same model | Quality is that of MiniLM-L6 (small) |
| Heuristic header parser | Simple, free, explainable | Wrong company/title on odd posts |
| Manual tool loop, not a framework | Shows exactly what happens | More code than a framework call |
| Model returns ids only | Prevents invented jobs and links | Reason text can still be wrong (only money is checked) |
| Refresh on container start + daily wake-up | Render free has no cron and no disk | Data is only as fresh as the last wake-up |
