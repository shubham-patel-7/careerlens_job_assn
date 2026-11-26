"""Retrieval eval: python -m evals.run_retrieval

Reads evals/labels.json ({"status": ..., "queries": [{"q": str, "relevant": [HN comment ids]}]}) and the frozen
corpus data/eval.db, then reports hit@5, MRR@10 and nDCG@10 (binary relevance) for BM25, embeddings and hybrid.
"""
import json
import math
import os
from pathlib import Path

from careerlens import db, search
from careerlens.embed import FastEmbedEmbedder

HERE = Path(__file__).parent


def score(ranked: list[str], relevant: set[str]) -> tuple[float, float, float]:
    top = ranked[:10]
    hit5 = float(any(s in relevant for s in top[:5]))
    mrr = next((1 / i for i, s in enumerate(top, 1) if s in relevant), 0.0)
    dcg = sum(1 / math.log2(i + 1) for i, s in enumerate(top, 1) if s in relevant)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), 10) + 1))
    return hit5, mrr, dcg / idcg


def main():
    labels = json.loads((HERE / "labels.json").read_text())
    conn = db.connect(os.environ.get("EVAL_DB", "data/eval.db"))
    emb = FastEmbedEmbedder()
    methods = {
        "BM25": lambda q: search.bm25(conn, q, limit=10),
        "Embeddings": lambda q: search.semantic(conn, q, emb, limit=10),
        "Hybrid (RRF)": lambda q: search.hybrid(conn, q, emb, limit=10),
    }
    total = {m: [0.0, 0.0, 0.0] for m in methods}
    per_query = []
    for item in labels["queries"]:
        rel = set(item["relevant"])
        row = [item["q"], len(rel)]
        for m, fn in methods.items():
            ids = fn(item["q"])
            src = [j["url"].rsplit("=", 1)[1] for j in search.get_jobs(conn, ids)]
            s = score(src, rel)
            total[m] = [a + b for a, b in zip(total[m], s)]
            row.append(round(s[2], 2))
        per_query.append(row)
    n = len(labels["queries"])
    jobs = conn.execute("SELECT COUNT(*) FROM jobs WHERE is_active = 1").fetchone()[0]
    lines = [f"Labels status: **{labels['status']}** | queries: {n} | corpus: {jobs} active jobs (frozen snapshot)\n",
             "| Method | hit@5 | MRR@10 | nDCG@10 |", "|---|---|---|---|"]
    for m, t in total.items():
        lines.append(f"| {m} | {t[0] / n:.3f} | {t[1] / n:.3f} | {t[2] / n:.3f} |")
    lines += ["", "Per-query nDCG@10 (relevant count, BM25, Embeddings, Hybrid):", ""]
    lines += [f"- {r[0]} ({r[1]} relevant): {r[2]}, {r[3]}, {r[4]}" for r in per_query]
    text = "\n".join(lines) + "\n"
    (HERE / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
