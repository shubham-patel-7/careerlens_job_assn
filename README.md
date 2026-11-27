# CareerLens

A chat assistant for job search over real job posts from Hacker News "Ask HN: Who is hiring?" threads.
Ask in plain words ("remote backend role using Python, I'm a junior") and get matching jobs with links to the
original posts. Every job shown comes from a search result in the database. The model never makes one up.

**Live demo:** https://careerlens-1kzm.onrender.com (Render free plan: it sleeps when idle, so the first request after a pause can take about a minute).
**Modes:** with an `ANTHROPIC_API_KEY` the assistant is Claude with tools. Without one the app runs in a clearly
labelled **search only** mode (no AI ranking or chat memory of your profile). The page shows which mode is on.

## Architecture

```mermaid
flowchart LR
    HN[HN Algolia API] -->|daily refresh, idempotent| ING[ingest: parse + upsert]
    ING --> DB[(SQLite<br/>jobs, FTS5, embeddings,<br/>sessions, messages, profiles)]
    UI[Chat page<br/>plain HTML/JS] -->|POST /chat| API[FastAPI]
    API --> AG{Agent}
    AG -->|key set| LLM[Claude, tool loop<br/>search_jobs / get_job / update_profile]
    AG -->|no key / failure| SO[search only]
    LLM --> S[Hybrid search]
    SO --> S
    S -->|BM25 + embeddings, RRF, SQL filters| DB
    API --> DB
```

- **Ingest** ([hn.py](careerlens/hn.py), [refresh.py](careerlens/refresh.py)): finds the 3 newest monthly threads,
  parses each top-level comment with header heuristics, upserts on `(source, source_id)`, marks posts that vanished as
  inactive. Re-running never duplicates (checked: second run on the same data = 0 inserted, 662 unchanged).
- **Search** ([search.py](careerlens/search.py), [embed.py](careerlens/embed.py)): SQLite FTS5 BM25 plus
  `all-MiniLM-L6-v2` embeddings (ONNX via fastembed, behind a small `Embedder` interface), merged with Reciprocal Rank
  Fusion (k=60), then SQL filters for remote, seniority and location.
- **Agent** ([agent.py](careerlens/agent.py)): Anthropic Messages API, manual tool loop (max 6 rounds), Pydantic
  validation of tool inputs and of the final structured answer. The model only returns `job_id` + a reason; company, title and
  links are filled in from the database, and picks whose id was not returned by a tool in that turn are dropped.
- **API + UI** ([api.py](careerlens/api.py), [static/](careerlens/static/)): `/chat`, `/search`, `/health`,
  `/sessions/{id}`. Job text is untrusted, so the page only uses `textContent` and a strict CSP.

Schema and decisions: [docs/DESIGN.md](docs/DESIGN.md). Interview prep: [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md).

## Run it

Needs Python 3.11+.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m careerlens.refresh        # downloads the model (~90 MB) and the HN threads, builds data/careerlens.db
.venv/bin/uvicorn --factory careerlens.api:create_app   # http://localhost:8000
```

AI mode: `export ANTHROPIC_API_KEY=...` before starting (see [.env.example](.env.example)). The model id is
`CAREERLENS_MODEL` (default `claude-opus-5-5`).

Docker: `docker compose up --build` (then http://localhost:8000). The image contains the model and a first copy of the data;
at every start it refreshes the data, then serves.

Tests: `python -m pytest` (34 tests; no network, no API key, no model download: fake embedder and a scripted fake LLM client).

## Evaluation

All numbers below were measured by the scripts in [evals/](evals/) on a frozen snapshot of 663 active jobs
(HN threads 50338728, 49922569, 49522897) and **34 hand-written queries**. Metrics: hit@5, MRR@10, nDCG@10 with binary relevance.

| Method | hit@5 | MRR@10 | nDCG@10 |
|---|---|---|---|
| BM25 | 1.000 | 0.951 | 0.778 |
| Embeddings | 0.971 | 0.826 | 0.595 |
| Hybrid (RRF) | 0.971 | 0.974 | 0.803 |

How to read this honestly:

- **The labels are unreviewed.** Claude proposed them by reading each pooled post; no human has checked them. Treat the
  table as a smoke test of the method, not a benchmark.
- **Pooling bias.** Only the top 8 of each of these three methods were labelled, so a relevant job none of them found is counted as not relevant.
- **Small sample.** With 34 queries, the gap between hybrid and BM25 (0.803 vs 0.778 nDCG) is within noise. What is clear is that pure
  embeddings are worse than keyword search on this data (job posts are full of exact names: "Rust", "Kubernetes", "Bangalore").
  Per-query numbers are in [evals/results.md](evals/results.md).
- The snapshot itself is not committed (it contains third-party HN text). Rebuild one with `refresh` and
  `VACUUM INTO 'data/eval.db'`; labels are keyed by HN comment id, so they carry over to the same threads.

**LLM-output eval: NOT MEASURED.** [evals/run_llm.py](evals/run_llm.py) measures the share of final answers that pass schema validation
and the share of picks that pass the groundedness check, but it needs an API key and I had none. The agent code path is tested with a
mocked client only; **it has never been run against the real Claude API.** The groundedness check is mechanical
(id came from a tool result; any money figure in the reason appears in the post). It does not judge whether a reason is a fair summary.

## Data and terms

Data comes from the public [HN Algolia API](https://hn.algolia.com/api), read-only, 4 requests per refresh, with an identifying
User-Agent. The official page states no rate limit and no usage terms (I looked); third-party write-ups quote 10,000 requests/hour per IP,
which this stays far below. If terms are published later, they win. Every job links back to its original HN post. The posts are public comments by their authors; the app does not
republish them as its own, and the live site should not be treated as a replacement for the source.

## Limitations

- **Parser quality is unmeasured and visibly imperfect.** Headers are parsed with heuristics ("Company | Role | Location | ..."). Some
  posts come out with a wrong company or title (for example a location glued onto the company name).
- **Free hosting is ephemeral.** On Render's free plan the disk is wiped on each deploy/restart and the app sleeps after 15 minutes idle, so chat history and saved profiles
  do not last. The job data is rebuilt (baked into the image, refreshed on start). A paid disk or Postgres fixes it.
- Search is brute-force cosine over all vectors in NumPy: fine for ~700 jobs, not for millions.
- The daily AI-chat cap is per process and resets on restart.
- Restoring an old chat after a reload shows the text only, not the job cards.
- Only one source (HN), English text, no user accounts.

## Deploy

[render.yaml](render.yaml) is a Render Blueprint (Docker, free plan, health check on `/health`).
[.github/workflows/daily-refresh.yml](.github/workflows/daily-refresh.yml) wakes the sleeping instance once a day so it
refreshes its data (set the repo variable `LIVE_URL`). CI ([ci.yml](.github/workflows/ci.yml)) runs the tests and builds the image.
