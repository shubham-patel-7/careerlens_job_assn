"""Daily refresh: python -m careerlens.refresh [--threads 3]

Safe to run repeatedly: jobs are keyed on (source, source_id), so re-runs update or skip, never duplicate.
Everything happens in one transaction; if a download fails nothing is changed.
"""
import argparse
from collections import Counter

from . import db, embed, hn


def refresh(conn, threads: dict[str, list[dict]]) -> Counter:
    """threads: {thread_id: [top-level comment dicts]} -> stats. Pure DB work, no network."""
    if not threads:  # an empty list would make deactivate_stale hide every job
        raise RuntimeError("no HN threads found; refusing to deactivate everything")
    run_start = db.now()
    stats = Counter(inserted=0, updated=0, unchanged=0, skipped=0)
    for tid, comments in threads.items():
        for c in comments:
            job = hn.parse_post(c, tid)
            if job is None:
                stats["skipped"] += 1
            else:
                stats[db.upsert_job(conn, job)] += 1
    stats["deactivated"] = db.deactivate_stale(conn, "hn", list(threads), run_start)
    conn.execute(
        "INSERT INTO ingest_runs(source, started_at, inserted, updated, unchanged, deactivated, skipped)"
        " VALUES ('hn', ?, ?, ?, ?, ?, ?)",
        (run_start, stats["inserted"], stats["updated"], stats["unchanged"],
         stats["deactivated"], stats["skipped"]),
    )
    conn.commit()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3, help="how many recent monthly threads to index")
    n = ap.parse_args().threads
    conn = db.connect()
    db.init_db(conn)
    with hn.client() as c:
        ids = hn.find_threads(c, n)
        threads = {tid: hn.fetch_thread(c, tid) for tid in ids}
    stats = refresh(conn, threads)
    active = conn.execute("SELECT COUNT(*) FROM jobs WHERE is_active = 1").fetchone()[0]
    embedded = embed.index_embeddings(conn, embed.FastEmbedEmbedder())  # only new/changed jobs
    print(f"threads={list(threads)} {dict(stats)} active_jobs={active} newly_embedded={embedded}")


if __name__ == "__main__":
    main()
