-- RoleRadar relational schema (SQLite; portable to Postgres with minor type changes).
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS companies (
    id            INTEGER PRIMARY KEY,
    slug          TEXT NOT NULL,
    ats           TEXT NOT NULL CHECK (ats IN ('greenhouse', 'lever', 'ashby')),
    name          TEXT NOT NULL,
    last_fetch_at TEXT,
    last_status   TEXT,
    UNIQUE (ats, slug)
);

-- One row per posting ever seen. Closed postings are kept (closed_at set) so the
-- index has history: that history powers repost / ghost-job detection.
CREATE TABLE IF NOT EXISTS jobs (
    id              INTEGER PRIMARY KEY,
    company_id      INTEGER NOT NULL REFERENCES companies(id),
    external_id     TEXT NOT NULL,
    title           TEXT NOT NULL,
    title_norm      TEXT NOT NULL,
    department      TEXT,
    location_raw    TEXT,
    city            TEXT,
    country         TEXT,
    workplace       TEXT CHECK (workplace IN ('remote', 'hybrid', 'onsite', 'unknown')),
    seniority       TEXT,
    employment_type TEXT,
    salary_min      REAL,
    salary_max      REAL,
    salary_currency TEXT,
    skills          TEXT,          -- JSON array of normalised skill tags
    description     TEXT NOT NULL, -- plain text
    url             TEXT NOT NULL,
    posted_at       TEXT,          -- as reported by the ATS
    first_seen_at   TEXT NOT NULL,
    last_seen_at    TEXT NOT NULL,
    closed_at       TEXT,
    content_hash    TEXT NOT NULL,
    n_versions      INTEGER NOT NULL DEFAULT 1,
    ghost_score     REAL,
    ghost_reasons   TEXT,          -- JSON array of human-readable reasons
    embedding       BLOB,          -- float32 vector
    UNIQUE (company_id, external_id)
);
CREATE INDEX IF NOT EXISTS ix_jobs_open     ON jobs (closed_at, country, workplace);
CREATE INDEX IF NOT EXISTS ix_jobs_titlekey ON jobs (company_id, title_norm);

-- Full-text index for lexical (BM25) retrieval. External-content FTS5 kept in sync
-- incrementally by triggers, so the cost of a refresh scales with what changed rather than
-- with index size. The UPDATE trigger only fires when searchable text actually changed.
-- (At 17k jobs a full rebuild takes ~4 s; incremental matters as the index grows.)
CREATE VIRTUAL TABLE IF NOT EXISTS jobs_fts USING fts5 (
    title, department, location_raw, skills, description,
    content = 'jobs', content_rowid = 'id', tokenize = 'porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS jobs_fts_ai AFTER INSERT ON jobs BEGIN
    INSERT INTO jobs_fts (rowid, title, department, location_raw, skills, description)
    VALUES (new.id, new.title, new.department, new.location_raw, new.skills, new.description);
END;
CREATE TRIGGER IF NOT EXISTS jobs_fts_ad AFTER DELETE ON jobs BEGIN
    INSERT INTO jobs_fts (jobs_fts, rowid, title, department, location_raw, skills, description)
    VALUES ('delete', old.id, old.title, old.department, old.location_raw, old.skills, old.description);
END;
CREATE TRIGGER IF NOT EXISTS jobs_fts_au AFTER UPDATE OF title, department, location_raw, skills, description ON jobs
WHEN old.title IS NOT new.title OR old.department IS NOT new.department
  OR old.location_raw IS NOT new.location_raw OR old.skills IS NOT new.skills
  OR old.description IS NOT new.description
BEGIN
    INSERT INTO jobs_fts (jobs_fts, rowid, title, department, location_raw, skills, description)
    VALUES ('delete', old.id, old.title, old.department, old.location_raw, old.skills, old.description);
    INSERT INTO jobs_fts (rowid, title, department, location_raw, skills, description)
    VALUES (new.id, new.title, new.department, new.location_raw, new.skills, new.description);
END;

CREATE TABLE IF NOT EXISTS refresh_runs (
    id          INTEGER PRIMARY KEY,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    companies   INTEGER,
    new_jobs    INTEGER,
    updated     INTEGER,
    closed      INTEGER,
    open_total  INTEGER
);

-- Long-term user memory: one structured profile per user.
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id    TEXT PRIMARY KEY,
    profile    TEXT NOT NULL,      -- JSON (see memory.Profile)
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id    TEXT NOT NULL,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_messages_session ON messages (session_id, id);

CREATE TABLE IF NOT EXISTS tool_calls (
    id          INTEGER PRIMARY KEY,
    session_id  TEXT NOT NULL,
    tool        TEXT NOT NULL,
    arguments   TEXT NOT NULL,
    ok          INTEGER NOT NULL,
    latency_ms  INTEGER,
    created_at  TEXT NOT NULL
);

-- Explicit feedback on recommended jobs (thumbs up/down + optional reason).
CREATE TABLE IF NOT EXISTS feedback (
    id         INTEGER PRIMARY KEY,
    user_id    TEXT NOT NULL,
    job_id     INTEGER NOT NULL REFERENCES jobs(id),
    signal     INTEGER NOT NULL CHECK (signal IN (-1, 1)),
    reason     TEXT,
    created_at TEXT NOT NULL
);
