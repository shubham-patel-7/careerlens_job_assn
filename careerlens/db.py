import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = Path(__file__).with_name("schema.sql")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")  # staleness check compares these


def connect(path: str | None = None) -> sqlite3.Connection:
    path = path or os.environ.get("CAREERLENS_DB", "data/careerlens.db")
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite ignores FKs unless asked
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA.read_text())


def upsert_company(conn: sqlite3.Connection, name: str) -> int:
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    conn.execute(
        "INSERT INTO companies(name, name_key) VALUES (?, ?) ON CONFLICT(name_key) DO NOTHING",
        (name, key),
    )
    return conn.execute("SELECT id FROM companies WHERE name_key = ?", (key,)).fetchone()["id"]


def upsert_job(conn: sqlite3.Connection, j: dict) -> str:
    """Insert or refresh one job. Returns 'inserted', 'updated' or 'unchanged'."""
    t = now()
    h = hashlib.sha256(
        # every parsed field, so a parser fix re-writes old rows instead of being skipped as "unchanged"
        "\x1f".join(str(j[k]) for k in ("company", "title", "description", "location", "remote",
                                         "seniority", "apply_url")).encode()
    ).hexdigest()
    row = conn.execute(
        "SELECT id, content_hash FROM jobs WHERE source = ? AND source_id = ?",
        (j["source"], j["source_id"]),
    ).fetchone()

    if row and row["content_hash"] == h:
        conn.execute("UPDATE jobs SET last_seen_at = ?, is_active = 1, thread_id = ? WHERE id = ?",
                     (t, j["thread_id"], row["id"]))
        return "unchanged"

    cid = upsert_company(conn, j["company"])
    fields = (cid, j["thread_id"], j["title"], j["description"], j["location"], j["remote"],
              j["seniority"], j["url"], j["apply_url"], j["posted_at"], h, t)
    if row is None:
        conn.execute(
            """INSERT INTO jobs(company_id, thread_id, title, description, location, remote, seniority,
                                url, apply_url, posted_at, content_hash, last_seen_at,
                                source, source_id, first_seen_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            fields + (j["source"], j["source_id"], t),
        )
        return "inserted"
    conn.execute(
        """UPDATE jobs SET company_id=?, thread_id=?, title=?, description=?, location=?, remote=?,
                           seniority=?, url=?, apply_url=?, posted_at=?, content_hash=?,
                           last_seen_at=?, is_active=1 WHERE id=?""",
        fields + (row["id"],),
    )
    return "updated"


def deactivate_stale(conn: sqlite3.Connection, source: str, live_threads: list[str], run_start: str) -> int:
    """Hide jobs that were deleted from a live thread, or whose thread left the refresh window."""
    marks = ",".join("?" * len(live_threads))
    cur = conn.execute(
        f"""UPDATE jobs SET is_active = 0
            WHERE source = ? AND is_active = 1
              AND (thread_id NOT IN ({marks}) OR last_seen_at < ?)""",
        (source, *live_threads, run_start),
    )
    return cur.rowcount


# ---- chat memory: sessions, messages, user_profiles ----

def ensure_session(conn: sqlite3.Connection, session_id: str) -> None:
    conn.execute("INSERT OR IGNORE INTO sessions(id, created_at) VALUES (?, ?)", (session_id, now()))


def add_messages(conn: sqlite3.Connection, session_id: str, pairs: list[tuple[str, str]]) -> None:
    conn.executemany(
        "INSERT INTO messages(session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        [(session_id, role, content, now()) for role, content in pairs],
    )
    conn.commit()


def get_history(conn: sqlite3.Connection, session_id: str, limit: int = 20) -> list[dict]:
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?", (session_id, limit)
    ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_profile(conn: sqlite3.Connection, session_id: str) -> dict:
    r = conn.execute(
        "SELECT skills, location, remote_pref, experience_level FROM user_profiles WHERE session_id = ?", (session_id,)
    ).fetchone()
    if r is None:
        return {}
    p = dict(r)
    p["skills"] = json.loads(p["skills"])
    return {k: v for k, v in p.items() if v not in (None, [])}


def save_profile(conn: sqlite3.Connection, session_id: str, fields: dict) -> dict:
    """Merge already-validated fields into the profile: provided fields overwrite, the rest are kept."""
    ensure_session(conn, session_id)
    p = {"skills": [], "location": None, "remote_pref": None, "experience_level": None}
    p.update(get_profile(conn, session_id))
    p.update(fields)
    conn.execute(
        """INSERT INTO user_profiles(session_id, skills, location, remote_pref, experience_level, updated_at)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(session_id) DO UPDATE SET skills = excluded.skills, location = excluded.location,
             remote_pref = excluded.remote_pref, experience_level = excluded.experience_level,
             updated_at = excluded.updated_at""",
        (session_id, json.dumps(p["skills"]), p["location"], p["remote_pref"], p["experience_level"], now()),
    )
    conn.commit()
    return get_profile(conn, session_id)
