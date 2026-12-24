-- migrate:up
-- Tables of the affine answers side tournament (tournaments.tournament_type = 'affine_answers', a VARCHAR, so no enum change).
--   side_submissions  one row per entrant: the hash committed before the deadline, then the revealed answers file and the
--                     row counts kept and dropped by the pool, smuggling and cleaning passes.
--   side_pool         the question ids drawn for the tournament and the split each belongs to.
--   side_evals        the per-round score of each entrant with the per-example vector (one row per eval shard).
--   side_benchmarks   benchmark runs of the final models.
CREATE TABLE IF NOT EXISTS side_submissions (
    tournament_id TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    hotkey TEXT NOT NULL,
    repo TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    answers_sha256 TEXT NOT NULL,
    committed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    answers_object_key TEXT,
    revealed_at TIMESTAMPTZ,
    rows_submitted INTEGER,
    rows_dropped_pool INTEGER,
    rows_dropped_scan INTEGER,
    rows_dropped_clean INTEGER,
    PRIMARY KEY (tournament_id, hotkey)
);
CREATE INDEX IF NOT EXISTS idx_side_submissions_hotkey ON side_submissions (hotkey);

CREATE TABLE IF NOT EXISTS side_pool (
    tournament_id TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    seed TEXT NOT NULL,
    build_id INTEGER NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('r1', 'r2', 'r3', 'final', 'spare')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tournament_id, question_id)
);
CREATE INDEX IF NOT EXISTS idx_side_pool_split ON side_pool (tournament_id, split);

CREATE TABLE IF NOT EXISTS side_evals (
    tournament_id TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    round_number INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    shard INTEGER NOT NULL DEFAULT 0,
    score DOUBLE PRECISION NOT NULL,
    example_scores DOUBLE PRECISION[] NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tournament_id, round_number, hotkey, shard)
);
CREATE INDEX IF NOT EXISTS idx_side_evals_hotkey ON side_evals (hotkey);

CREATE TABLE IF NOT EXISTS side_benchmarks (
    tournament_id TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    hotkey TEXT NOT NULL,
    benchmark TEXT NOT NULL,
    run_index INTEGER NOT NULL DEFAULT 0,
    score DOUBLE PRECISION NOT NULL,
    item_scores DOUBLE PRECISION[],
    details JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tournament_id, hotkey, benchmark, run_index)
);
CREATE INDEX IF NOT EXISTS idx_side_benchmarks_hotkey ON side_benchmarks (hotkey);

-- migrate:down
DROP TABLE IF EXISTS side_benchmarks;
DROP TABLE IF EXISTS side_evals;
DROP TABLE IF EXISTS side_pool;
DROP TABLE IF EXISTS side_submissions;
