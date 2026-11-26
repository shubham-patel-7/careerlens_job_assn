"""Tests use small SYNTHETIC fixtures (clearly fake companies); real data is only fetched by refresh.py."""
import pytest

from careerlens import db, hn
from careerlens.refresh import refresh


def comment(cid, text):
    return {"id": cid, "text": text, "created_at_i": 1_760_000_000}


JOB = comment(1, 'FakeCo | Backend Intern | Bangalore, India | REMOTE<p>Python and SQL. '
                 '<a href="https://fakeco.example/jobs/1" rel="nofollow">https://fakeco.example/jo...</a>')
SENIOR = comment(2, "Acme Labs, Inc. | Senior ML Engineer | ONSITE in Berlin | $150k<p>We train models.")
CHATTER = comment(3, "Is this still open?")
DELETED = {"id": 4, "text": None, "created_at_i": 1_760_000_000}


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.init_db(c)
    return c


def test_parse_post():
    j = hn.parse_post(JOB, "t1")
    assert (j["company"], j["title"], j["location"]) == ("FakeCo", "Backend Intern", "Bangalore, India")
    assert (j["remote"], j["seniority"]) == (1, "intern")
    assert j["apply_url"] == "https://fakeco.example/jobs/1"  # real href, not the truncated link text
    s = hn.parse_post(SENIOR, "t1")
    assert (s["remote"], s["seniority"]) == (0, "senior")


def test_negated_remote_is_not_remote():
    j = hn.parse_post(comment(5, "Foo | Engineer | Berlin | Not remote, onsite only<p>x"), "t1")
    assert j["remote"] == 0
    assert hn.parse_post(comment(6, "Foo | Engineer<p>Remote friendly team"), "t1")["remote"] is None


def test_empty_thread_list_refuses_to_deactivate(conn):
    refresh(conn, {"t1": [JOB]})
    with pytest.raises(RuntimeError):
        refresh(conn, {})
    assert conn.execute("SELECT COUNT(*) FROM jobs WHERE is_active = 1").fetchone()[0] == 1


def test_parser_change_rewrites_existing_row(conn, monkeypatch):
    refresh(conn, {"t1": [JOB]})
    real = hn.parse_post
    monkeypatch.setattr(hn, "parse_post", lambda *a: {**real(*a), "remote": 0})  # simulate a parser fix
    assert refresh(conn, {"t1": [JOB]})["updated"] == 1
    assert conn.execute("SELECT remote FROM jobs").fetchone()[0] == 0


def test_non_job_comments_are_skipped():
    assert hn.parse_post(CHATTER, "t1") is None
    assert hn.parse_post(DELETED, "t1") is None


def test_refresh_is_idempotent(conn):
    threads = {"t1": [JOB, SENIOR, CHATTER, DELETED]}
    s1 = refresh(conn, threads)
    assert (s1["inserted"], s1["skipped"]) == (2, 2)
    s2 = refresh(conn, threads)
    assert (s2["inserted"], s2["unchanged"]) == (0, 2)
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 2


def test_edit_updates_and_fts_follows(conn):
    refresh(conn, {"t1": [JOB]})
    edited = comment(1, "FakeCo | Backend Intern | Pune | REMOTE<p>Now using Rust.")
    assert refresh(conn, {"t1": [edited]})["updated"] == 1
    hits = lambda q: conn.execute("SELECT rowid FROM jobs_fts WHERE jobs_fts MATCH ?", (q,)).fetchall()
    assert len(hits("rust")) == 1 and len(hits("python")) == 0


def test_deleted_post_and_old_thread_are_deactivated(conn):
    refresh(conn, {"t1": [JOB, SENIOR]})
    s = refresh(conn, {"t1": [JOB]})  # SENIOR deleted from the thread
    assert s["deactivated"] == 1
    s = refresh(conn, {"t2": [comment(9, "NewCo | Engineer | Remote<p>hi")]})  # t1 left the window
    assert s["deactivated"] == 1
    active = conn.execute("SELECT source_id FROM jobs WHERE is_active = 1").fetchall()
    assert [r[0] for r in active] == ["9"]


def test_companies_dedupe_by_normalized_name(conn):
    a = db.upsert_company(conn, "Acme, Inc.")
    assert db.upsert_company(conn, "ACME Inc") == a


def test_constraints_reject_bad_rows(conn):
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO messages(session_id, role, content, created_at) VALUES ('nope','user','x','t')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO sessions(id, created_at) VALUES ('s','t')")
        conn.execute("INSERT INTO messages(session_id, role, content, created_at) VALUES ('s','bot','x','t')")
