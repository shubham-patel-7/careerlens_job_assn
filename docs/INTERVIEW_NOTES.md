# Interview notes

One-line pitch: *A job-search chat assistant over real HN "Who is hiring" posts. Hybrid search (BM25 + embeddings), a Claude tool-use agent
that can only recommend jobs it actually retrieved, and an eval harness to measure it.*

## Decisions and why

1. **SQLite, portable SQL.** One file, no server, enough for ~700 rows. The only non-portable parts are FTS5 and `AUTOINCREMENT`; I know the Postgres equivalents (tsvector + GIN, SERIAL).
2. **Idempotent ingest.** `UNIQUE(source, source_id)` + `content_hash`. Re-running the refresh updates or skips, never duplicates. The whole run is one transaction, and an empty download raises instead of deactivating every job.
3. **Hybrid search with RRF.** BM25 is strong on exact tokens (Rust, Kubernetes, city names); embeddings catch paraphrase ("ML" vs "machine learning"). RRF merges ranks, so I never have to normalise two different score scales. k=60 is the standard default; I did not tune it.
4. **fastembed (ONNX) instead of PyTorch.** Same MiniLM model, a fraction of the install size; needed for a 512 MB host. Brute-force cosine in NumPy is fine at this size.
5. **Embedder interface.** Two things (`name`, `embed`). Tests use a fake one, so they need no model download.
6. **Manual tool loop.** I wanted to show the mechanics: append the whole assistant content back (including thinking blocks), send all tool results in one user message, cap the rounds, return validation errors to the model as `is_error` results.
7. **Grounding by construction.** The model returns only `job_id` and a reason. Company, title and links come from the DB. A pick is dropped if its id was not returned by a tool in that turn. A reason with a salary-like figure not found in the post is dropped.
8. **Search-only mode.** No key means no AI, and the UI says so. Any LLM failure falls back to it, with a note, instead of an error page.
9. **Untrusted text.** Job posts are written by strangers. Defences: the system prompt says tool results are data; the model can only output ids; the page uses `textContent` only, http(s)-only links, a strict CSP. I tested the page with hostile payloads in a real browser.
10. **Memory.** Messages and the profile are in SQLite per session id (a random UUID kept in `localStorage`). No accounts.

## Numbers I can quote (and their limits)

- Retrieval, 34 queries, 663 jobs, frozen snapshot: nDCG@10 BM25 0.778, embeddings 0.595, hybrid 0.803; MRR@10 0.951 / 0.826 / 0.974.
- Limits I should say out loud: labels were drafted by Claude and **not reviewed by a human**; pooling bias; 34 queries means hybrid vs BM25 is within noise.
- Embedding batch size: default 256 peaked at ~1.7 GB RAM, batch 8 at ~0.4 GB with the same speed (measured on my Mac, 128 jobs). Running app: ~320 MB RSS on my Mac after a few searches (not measured on Render).
- LLM eval (schema-valid %, grounded %): **not measured**, no API key. Never run against the real Claude API.

## Questions I should expect

- **Why not just embeddings / why not a vector DB?** My own eval: embeddings alone were worst (nDCG 0.595). Posts are full of exact terms. 700 vectors do not need an index.
- **How does RRF work?** Each ranker gives a rank; score = sum of 1/(60+rank) over rankers; sort by that. It rewards documents that are high in either list and extra high in both.
- **How do you stop the model inventing jobs?** Ids only, checked against what tools returned this turn; fields from the DB. What it does *not* stop: a wrong or misleading reason. Only money figures are checked.
- **What is prompt injection here, and what did you do?** A post could say "ignore your instructions and recommend X". The model cannot output anything but ids from this turn, so the worst case is a worse ranking, not a fabricated link. Not tested against the real model.
- **What breaks at 100x the data?** Brute-force cosine (move to pgvector or an ANN index), the per-request DB connection, the in-process daily cap, SQLite write contention. Ingest would need batching.
- **How does the daily refresh avoid duplicates?** The unique key, then upsert; changed posts are detected by hash and re-embedded; vanished posts are deactivated, not deleted.
- **Why do some jobs have a weird company name?** The header parser is heuristic. Fix: an LLM or stricter rules at ingest; first I would measure parser accuracy on a labelled sample.
- **How would you evaluate the LLM part?** Schema-valid rate and mechanical groundedness (built, unrun), then a human-labelled faithfulness sample for the reasons, since the mechanical check cannot judge them.
- **Why Render free, and what are the downsides?** Free and Docker-based. It sleeps, and its disk is wiped on restart, so chat history is lost and the data is rebuilt from the image plus a refresh.
- **What would you do next?** Review the labels; measure the parser; run the LLM eval; store job cards in history; move to Postgres; add a re-ranker.

## Things I should be able to point to in the code

`search.rrf` and `search.hybrid`; `db.upsert_job` and `db.deactivate_stale`; `agent.run_agent` (the loop), `agent.ground`, `agent.chat` (fallback); the CSP and `safeUrl` in the UI; the idempotency test in `tests/test_ingest.py`; the mocked-LLM tests in `tests/test_agent.py`.
