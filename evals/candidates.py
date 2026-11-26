"""Build the label review sheet: python -m evals.candidates

For each query, pool the top-8 of BM25, embeddings and hybrid (standard "pooling"), hide which method
found what, and print one line per candidate so a human can judge relevance.
Pooling note: jobs that none of the three methods surface are never judged, which slightly favours these methods.
"""
import json
import os
from pathlib import Path

from careerlens import db, search
from careerlens.embed import FastEmbedEmbedder

HERE = Path(__file__).parent
DEPTH = 8


def main():
    conn = db.connect(os.environ.get("EVAL_DB", "data/eval.db"))
    emb = FastEmbedEmbedder()
    out = ["# Label review sheet (generated; HN post excerpts, not committed)\n",
           "Marks: **[R]** = labelled relevant, **[?]** = relevant but borderline (check these first), **[ ]** = not relevant\n"]
    labels = {i["q"]: i for i in json.loads(lab.read_text())["queries"]} if (lab := HERE / "labels.json").exists() else {}
    for n, q in enumerate((HERE / "queries.txt").read_text().splitlines(), 1):
        mine = labels.get(q, {"relevant": [], "borderline": []})
        ids = set(search.bm25(conn, q, limit=DEPTH)) | set(search.semantic(conn, q, emb, limit=DEPTH)) \
            | set(search.hybrid(conn, q, emb, limit=DEPTH))
        jobs = sorted(search.get_jobs(conn, list(ids)), key=lambda j: j["url"])
        out.append(f"\n## Q{n}: {q}\n")
        for j in jobs:
            sid = j["url"].rsplit("=", 1)[1]
            body = " ".join(j["description"].split("\n", 1)[-1].split())[:170]
            mark = "[?]" if sid in mine["borderline"] else "[R]" if sid in mine["relevant"] else "[ ]"
            out.append(f"- {mark} `{sid}` **{j['company']}** | {j['title']} | {j['location'] or '-'} "
                       f"| remote={j['remote']} {j['seniority']} — {body}")
    (HERE / "label_sheet.md").write_text("\n".join(out) + "\n")
    print("wrote evals/label_sheet.md")


if __name__ == "__main__":
    main()
