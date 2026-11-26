"""Hybrid job search: BM25 (FTS5) + embeddings, merged with reciprocal rank fusion, plus SQL filters.

filters = {"remote": True/False, "seniority": "intern"|"junior"|"senior", "location": "berlin"} (all optional)
Every function returns job ids, best first.
"""
import re

import numpy as np

STOP = set("a an and the for in of on or to with using use at is are i me my want looking job jobs role roles".split())

# Active jobs only, and hide a repost when a newer active post has the same company + title.
BASE = """jobs.is_active = 1 AND NOT EXISTS (
    SELECT 1 FROM jobs n WHERE n.company_id = jobs.company_id AND n.title = jobs.title
      AND n.is_active = 1 AND n.posted_at > jobs.posted_at)"""


def _where(filters: dict | None) -> tuple[str, list]:
    f, sql, args = filters or {}, BASE, []
    if f.get("remote") is not None:
        sql += " AND jobs.remote = ?"
        args.append(int(f["remote"]))
    if f.get("seniority"):
        sql += " AND jobs.seniority = ?"
        args.append(f["seniority"])
    if f.get("location"):
        sql += " AND jobs.location LIKE ?"
        args.append(f"%{f['location']}%")
    return sql, args


def bm25(conn, query: str, filters=None, limit=50) -> list[int]:
    words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOP]
    if not words:
        return []
    match = " OR ".join(f'"{w}"' for w in words)  # quoted: user text never becomes FTS5 syntax
    where, args = _where(filters)
    rows = conn.execute(
        f"""SELECT jobs.id FROM jobs_fts JOIN jobs ON jobs.id = jobs_fts.rowid
            WHERE jobs_fts MATCH ? AND {where} ORDER BY bm25(jobs_fts) LIMIT ?""",
        (match, *args, limit),
    ).fetchall()
    return [r[0] for r in rows]


def semantic(conn, query: str, embedder, filters=None, limit=50) -> list[int]:
    # shortcut: brute-force cosine over all vectors, fine for a few thousand jobs; use pgvector/ANN past ~50k.
    where, args = _where(filters)
    rows = conn.execute(
        f"SELECT jobs.id, e.vector FROM jobs JOIN job_embeddings e ON e.job_id = jobs.id WHERE {where}", args
    ).fetchall()
    if not rows:
        return []
    mat = np.stack([np.frombuffer(r["vector"], dtype="float32") for r in rows])
    scores = mat @ embedder.embed([query])[0]
    order = np.argsort(-scores)[:limit]
    return [rows[i]["id"] for i in order]


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: score = sum of 1/(k + rank). Uses ranks only, so BM25 and cosine scores need no scaling."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, job_id in enumerate(ranking, start=1):
            score[job_id] = score.get(job_id, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda j: (-score[j], j))


def hybrid(conn, query: str, embedder, filters=None, limit=10, depth=50) -> list[int]:
    lists = [bm25(conn, query, filters, depth), semantic(conn, query, embedder, filters, depth)]
    return rrf(lists)[:limit]


def get_jobs(conn, ids: list[int]) -> list[dict]:
    """Full rows for ids, in the order given."""
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        f"""SELECT jobs.id, c.name AS company, jobs.title, jobs.location, jobs.remote, jobs.seniority,
                   jobs.url, jobs.apply_url, jobs.posted_at, jobs.description
            FROM jobs JOIN companies c ON c.id = jobs.company_id WHERE jobs.id IN ({marks})""",
        ids,
    ).fetchall()
    by_id = {r["id"]: dict(r) for r in rows}
    return [by_id[i] for i in ids if i in by_id]
