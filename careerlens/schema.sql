-- CareerLens schema (SQLite). Timestamps are ISO-8601 UTC text.
-- Portability: everything is plain SQL except the FTS5 table + triggers at the bottom
-- and AUTOINCREMENT; on Postgres use SERIAL/IDENTITY and a tsvector column + GIN index.

CREATE TABLE IF NOT EXISTS companies (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    name      TEXT NOT NULL,
    name_key  TEXT NOT NULL UNIQUE          -- lowercase alphanumerics of name: "Acme, Inc." == "acme inc"
);

CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id    INTEGER NOT NULL REFERENCES companies(id),
    source        TEXT NOT NULL,            -- 'hn'
    source_id     TEXT NOT NULL,            -- HN comment id; (source, source_id) makes re-ingest idempotent
    thread_id     TEXT,                     -- which monthly HN thread it came from
    title         TEXT NOT NULL,
    description   TEXT NOT NULL,
    location      TEXT,
    remote        INTEGER CHECK (remote IN (0, 1)),   -- NULL = unknown
    seniority     TEXT NOT NULL DEFAULT 'unknown'
                  CHECK (seniority IN ('intern', 'junior', 'senior', 'unknown')),
    url           TEXT NOT NULL,            -- permalink to the original post
    apply_url     TEXT,                     -- first link found in the post, if any
    posted_at     TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    last_seen_at  TEXT NOT NULL,
    is_active     INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    content_hash  TEXT NOT NULL,            -- change detection (and later: re-embed only when changed)
    UNIQUE (source, source_id)
);
CREATE INDEX IF NOT EXISTS idx_jobs_company ON jobs(company_id);
CREATE INDEX IF NOT EXISTS idx_jobs_filter  ON jobs(is_active, remote, seniority);

-- Chat memory
CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,            -- random UUID handed to the browser
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,               -- plain text: user message / assistant final answer (tool calls are not stored)
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS user_profiles (
    session_id       TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    skills           TEXT NOT NULL DEFAULT '[]',    -- JSON array
    location         TEXT,
    remote_pref      TEXT CHECK (remote_pref IN ('remote', 'onsite', 'any')),
    experience_level TEXT CHECK (experience_level IN ('intern', 'junior', 'senior')),
    updated_at       TEXT NOT NULL
);

-- One row per refresh run: shows the index changing over time.
CREATE TABLE IF NOT EXISTS ingest_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    inserted    INTEGER NOT NULL,
    updated     INTEGER NOT NULL,
    unchanged   INTEGER NOT NULL,
    deactivated INTEGER NOT NULL,
    skipped     INTEGER NOT NULL            -- top-level comments that were not job posts
);

-- Keyword search (BM25 via FTS5). rowid == jobs.id. Kept in sync by triggers.
CREATE VIRTUAL TABLE IF NOT EXISTS jobs_fts USING fts5(
    title, company, location, description, tokenize = 'porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS jobs_ai AFTER INSERT ON jobs BEGIN
    INSERT INTO jobs_fts(rowid, title, company, location, description)
    VALUES (new.id, new.title, (SELECT name FROM companies WHERE id = new.company_id),
            COALESCE(new.location, ''), new.description);
END;

CREATE TRIGGER IF NOT EXISTS jobs_ad AFTER DELETE ON jobs BEGIN
    DELETE FROM jobs_fts WHERE rowid = old.id;
END;

CREATE TRIGGER IF NOT EXISTS jobs_au AFTER UPDATE OF title, description, location, company_id ON jobs BEGIN
    DELETE FROM jobs_fts WHERE rowid = old.id;
    INSERT INTO jobs_fts(rowid, title, company, location, description)
    VALUES (new.id, new.title, (SELECT name FROM companies WHERE id = new.company_id),
            COALESCE(new.location, ''), new.description);
END;

-- Sentence embeddings. content_hash lets the indexer re-embed only jobs that changed.
CREATE TABLE IF NOT EXISTS job_embeddings (
    job_id       INTEGER PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    model        TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    vector       BLOB NOT NULL            -- float32, L2-normalized, so dot product == cosine
);
