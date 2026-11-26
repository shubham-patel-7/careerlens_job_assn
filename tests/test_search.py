"""Search tests with a fake embedder (hashed bag of words) so no model is needed. Jobs are synthetic."""
import re
import zlib

import numpy as np
import pytest

from careerlens import db, embed, search
from careerlens.refresh import refresh


class FakeEmbedder:
    name = "fake-bow"

    def embed(self, texts):
        out = np.zeros((len(texts), 64), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, zlib.crc32(w.encode()) % 64] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def post(i, text):
    return {"id": i, "text": text, "created_at_i": 1_760_000_000 + i}


POSTS = [
    post(1, "PyCo | Backend Intern | Remote<p>Python, Flask and SQL"),
    post(2, "RustCo | Systems Engineer | Berlin | ONSITE<p>Rust and kernels"),
    post(3, "WebCo | Senior Frontend Engineer | Remote<p>React and TypeScript"),
    post(4, "CppCo | C++ Engineer | London<p>C++ trading systems"),
]


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.init_db(c)
    refresh(c, {"t1": POSTS})
    embed.index_embeddings(c, FakeEmbedder())
    return c


def titles(conn, ids):
    return [j["title"] for j in search.get_jobs(conn, ids)]


def test_bm25_finds_keyword_and_survives_punctuation(conn):
    assert titles(conn, search.bm25(conn, "python backend")[:1]) == ["Backend Intern"]
    assert titles(conn, search.bm25(conn, 'C++ "engineer" (remote)?! AND OR NOT *'))  # no FTS5 syntax error


def test_filters(conn):
    assert titles(conn, search.bm25(conn, "engineer", {"remote": False})) == ["Systems Engineer"]
    assert titles(conn, search.bm25(conn, "engineer", {"seniority": "senior"})) == ["Senior Frontend Engineer"]
    assert titles(conn, search.bm25(conn, "engineer", {"location": "lond"})) == ["C++ Engineer"]


def test_semantic_ranks_closest_first(conn):
    ids = search.semantic(conn, "rust kernels berlin", FakeEmbedder())
    assert titles(conn, ids[:1]) == ["Systems Engineer"]
    assert len(ids) == 4


def test_rrf_prefers_items_ranked_well_by_both():
    # 3 and 2 appear in both lists and beat 1 and 9, which appear in one; 3 edges 2 (ranks 3+1 beat 2+2)
    assert search.rrf([[1, 2, 3], [3, 2, 9]]) == [3, 2, 1, 9]


def test_hybrid_returns_deduped_limit(conn):
    assert len(search.hybrid(conn, "engineer", FakeEmbedder(), limit=2)) == 2


def test_repost_is_hidden_when_newer_same_title_exists(conn):
    refresh(conn, {"t1": POSTS, "t2": [post(9, "PyCo | Backend Intern | Remote<p>Python again, reposted")]})
    jobs = search.get_jobs(conn, search.bm25(conn, "backend intern"))
    assert len(jobs) == 1 and "reposted" in jobs[0]["description"]  # only the newer post survives


def test_index_embeddings_is_incremental(conn):
    assert embed.index_embeddings(conn, FakeEmbedder()) == 0  # nothing changed
    refresh(conn, {"t1": [post(1, "PyCo | Backend Intern | Remote<p>Now Go and gRPC"), *POSTS[1:]]})
    assert embed.index_embeddings(conn, FakeEmbedder()) == 1  # only the edited job
