-- LLM Spelling Phase Transitions — Human Experiment DB
-- Run via: npx wrangler d1 execute llm-spelling-responses --file=migrations/0001_init.sql

CREATE TABLE IF NOT EXISTS sessions (
    session_id    TEXT    PRIMARY KEY,
    started_at    INTEGER NOT NULL,
    completed_at  INTEGER,
    user_agent    TEXT
);

-- Pre-computed question plan for each session (server-side, tamper-resistant)
CREATE TABLE IF NOT EXISTS session_questions (
    session_id         TEXT    NOT NULL REFERENCES sessions(session_id),
    question_index     INTEGER NOT NULL,   -- 0..18
    qid                INTEGER NOT NULL,   -- 1..50 (index into QUESTIONS array)
    orig_question      TEXT    NOT NULL,
    corrupted_question TEXT    NOT NULL,
    eps                REAL    NOT NULL,
    gold               INTEGER NOT NULL,
    edit_dist          INTEGER NOT NULL,
    edit_dist_norm     REAL    NOT NULL,
    PRIMARY KEY (session_id, question_index)
);

CREATE TABLE IF NOT EXISTS responses (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       TEXT    NOT NULL REFERENCES sessions(session_id),
    question_index   INTEGER NOT NULL,
    pred             INTEGER,             -- NULL if skipped
    is_correct       INTEGER NOT NULL,    -- 0 or 1
    response_time_ms INTEGER,
    submitted_at     INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sq_session ON session_questions(session_id);
CREATE INDEX IF NOT EXISTS idx_resp_session ON responses(session_id);
CREATE INDEX IF NOT EXISTS idx_sq_eps ON session_questions(eps);
CREATE INDEX IF NOT EXISTS idx_sq_qid ON session_questions(qid);
