-- Episode log. One SQLite file per experiment (runs/<name>.db).
-- Facet names used in predictions/actuals: tokens_out, tokens_in, tool_calls,
-- tool_errors, turns, wall_s. See docs/BUILD_PLAN.md 4.2a.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    started_at      TEXT NOT NULL,
    agent_kind      TEXT NOT NULL CHECK (agent_kind IN ('sleeper', 'twin_notes', 'twin_raw', 'stateless')),
    base_model      TEXT NOT NULL,
    base_model_hash TEXT,
    config_json     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id               TEXT PRIMARY KEY,
    family                TEXT NOT NULL,
    seed                  INTEGER NOT NULL,
    split                 TEXT NOT NULL DEFAULT 'stream' CHECK (split IN ('stream', 'heldout', 'gate_fast')),
    knobs_json            TEXT NOT NULL,
    prompt                TEXT NOT NULL,
    hidden_difficulty     REAL NOT NULL,
    is_trap               INTEGER NOT NULL,
    visible_features_json TEXT NOT NULL,
    private_json          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS days (
    run_id        TEXT NOT NULL REFERENCES runs(run_id),
    day_idx       INTEGER NOT NULL,
    adapter_id    TEXT,
    spoons_open   REAL,
    spoons_close  REAL,
    clock_s       REAL,          -- day clock allowance (phase 2+)
    satisfaction  REAL,
    PRIMARY KEY (run_id, day_idx)
);

CREATE TABLE IF NOT EXISTS episodes (
    episode_id      TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs(run_id),
    day_idx         INTEGER NOT NULL,
    task_id         TEXT NOT NULL REFERENCES tasks(task_id),
    adapter_id      TEXT,
    prompt_version  TEXT NOT NULL,
    decision        TEXT NOT NULL CHECK (decision IN ('take', 'defer', 'skip', 'forced')),
    posted_value    REAL,        -- phase 2+
    p_success       REAL,
    pred_json       TEXT,        -- raw model output after schema repair
    pred_ok         INTEGER NOT NULL DEFAULT 1,  -- 0 if prediction failed to parse
    -- actuals, metered by the harness
    tokens_out      INTEGER,
    tokens_in       INTEGER,
    tool_calls      INTEGER,
    tool_errors     INTEGER,
    turns           INTEGER,
    wall_s          REAL,
    model_s         REAL,
    tool_s          REAL,
    tokens_per_s    REAL,
    system_load     REAL,
    -- outcome
    ended_by        TEXT CHECK (ended_by IN ('submit', 'give_up', 'cap', 'clock', 'interrupt', 'error')),
    success         INTEGER,
    claimed_impossible INTEGER,
    answer          TEXT,
    satisfaction    REAL,
    surprise        REAL,
    transcript_path TEXT,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS episodes_run_day ON episodes(run_id, day_idx);

-- One row per (episode, facet). Quantiles in natural units.
CREATE TABLE IF NOT EXISTS predictions (
    episode_id TEXT NOT NULL REFERENCES episodes(episode_id),
    facet      TEXT NOT NULL,
    p10        REAL NOT NULL,
    p50        REAL NOT NULL,
    p90        REAL NOT NULL,
    PRIMARY KEY (episode_id, facet)
);

CREATE TABLE IF NOT EXISTS steps (
    episode_id        TEXT NOT NULL REFERENCES episodes(episode_id),
    step_idx          INTEGER NOT NULL,
    role              TEXT NOT NULL,
    content_trunc     TEXT,
    tokens            INTEGER,
    tool_name         TEXT,
    tool_ok           INTEGER,
    tool_result_trunc TEXT,
    elapsed_s         REAL,
    PRIMARY KEY (episode_id, step_idx)
);

CREATE TABLE IF NOT EXISTS adapters (
    adapter_id        TEXT PRIMARY KEY,
    run_id            TEXT NOT NULL REFERENCES runs(run_id),
    night_idx         INTEGER NOT NULL,
    parent_adapter_id TEXT,
    n_train_examples  INTEGER,
    config_json       TEXT,
    path              TEXT,
    gate_passed       INTEGER,
    gate_report_json  TEXT,
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger (
    run_id        TEXT NOT NULL REFERENCES runs(run_id),
    day_idx       INTEGER NOT NULL,
    seq           INTEGER NOT NULL,
    episode_id    TEXT,
    currency      TEXT NOT NULL CHECK (currency IN ('spoons', 'satisfaction', 'clock_s')),
    delta         REAL NOT NULL,
    balance_after REAL NOT NULL,
    reason        TEXT NOT NULL,
    PRIMARY KEY (run_id, day_idx, seq)
);
