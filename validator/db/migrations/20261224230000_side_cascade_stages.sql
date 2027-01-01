-- migrate:up
-- Affine answers side tournament cascade (build plan C1, decisions of 2027-01-01): R1 IF, R2 maths, final code; one upfront
-- submission per miner (one repo, one answers file per stage); a hidden pool per stage; a round result per round.
--
--   side_submission_answers  one row per (entrant, stage) of a cascade entry: the stage's committed hash and url, then that
--                            file's reveal, clean, scan and copy check state and row counts (the per-stage copy of what
--                            side_submissions holds for the single-stage path). Wrong answers are kept and scored, never
--                            dropped: rows_scored / mean_row_score summarise the per-row grader score that the cleaned
--                            file holds; only pool-id rows (rows_dropped_pool), rows clean rejects (rows_dropped_clean) and
--                            smuggling rows (rows_dropped_scan) are dropped. rejected_* rejects the stage's file only.
--   side_submissions         stays one row per (tournament, hotkey): repo, commit, code review, entry-level rejection.
--                            answers_sha256 may be NULL now: a cascade entry's hashes are in side_submission_answers. A
--                            single-stage entry keeps using the columns of side_submissions.
--   side_pool                gains stage (default 'maths': every existing row is the single-stage maths pool) and
--                            source_ref (the frozen stage file set an IF or code pool was drawn from); build_id is the
--                            Affine build (maths) and NULL for IF and code. A question id is unique within a stage's pool.
--   side_round_results       one row per cascade round: its start model (the same for every player), then, once published,
--                            the winner (the boss may win: winner_is_boss) or carried_forward (nobody passed the gates: the
--                            next round starts from this round's start model), the advancers, and the gate results.
ALTER TABLE side_submissions ALTER COLUMN answers_sha256 DROP NOT NULL;

CREATE TABLE IF NOT EXISTS side_submission_answers (
    tournament_id TEXT NOT NULL,
    hotkey TEXT NOT NULL,
    stage TEXT NOT NULL CHECK (stage IN ('if', 'maths', 'code')),
    answers_sha256 TEXT NOT NULL,
    answers_url TEXT,
    committed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    answers_object_key TEXT,
    revealed_at TIMESTAMPTZ,
    rows_submitted INTEGER,
    rows_dropped_pool INTEGER,
    rows_dropped_clean INTEGER,
    rows_dropped_scan INTEGER,
    rows_scored INTEGER,
    mean_row_score DOUBLE PRECISION,
    cleaned_at TIMESTAMPTZ,
    scanned_at TIMESTAMPTZ,
    copy_checked_at TIMESTAMPTZ,
    copy_check JSONB,
    rejected_reason TEXT,
    rejected_at TIMESTAMPTZ,
    PRIMARY KEY (tournament_id, hotkey, stage),
    FOREIGN KEY (tournament_id, hotkey) REFERENCES side_submissions (tournament_id, hotkey) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_side_submission_answers_stage ON side_submission_answers (tournament_id, stage);

ALTER TABLE side_pool ADD COLUMN IF NOT EXISTS stage TEXT NOT NULL DEFAULT 'maths';
ALTER TABLE side_pool DROP CONSTRAINT IF EXISTS side_pool_stage_check;
ALTER TABLE side_pool ADD CONSTRAINT side_pool_stage_check CHECK (stage IN ('if', 'maths', 'code'));
ALTER TABLE side_pool ADD COLUMN IF NOT EXISTS source_ref TEXT;
ALTER TABLE side_pool ALTER COLUMN build_id DROP NOT NULL;
ALTER TABLE side_pool DROP CONSTRAINT IF EXISTS side_pool_pkey;
ALTER TABLE side_pool ADD PRIMARY KEY (tournament_id, stage, question_id);
DROP INDEX IF EXISTS idx_side_pool_split;
CREATE INDEX IF NOT EXISTS idx_side_pool_stage_split ON side_pool (tournament_id, stage, split);

CREATE TABLE IF NOT EXISTS side_round_results (
    tournament_id TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    round_number SMALLINT NOT NULL,
    stage TEXT NOT NULL CHECK (stage IN ('if', 'maths', 'code')),
    start_model_repo TEXT NOT NULL,
    start_model_revision TEXT,
    winner_hotkey TEXT,
    winner_repo TEXT,
    winner_revision TEXT,
    winner_is_boss BOOLEAN NOT NULL DEFAULT FALSE,
    carried_forward BOOLEAN NOT NULL DEFAULT FALSE,
    advanced_hotkeys TEXT[],
    gates JSONB,
    gates_passed BOOLEAN,
    candidates_tried JSONB,
    published_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tournament_id, round_number),
    UNIQUE (tournament_id, stage),
    -- once published: either a winner (with its repo) or carried forward (no winner at all)
    CONSTRAINT side_round_results_outcome CHECK (
        published_at IS NULL
        OR (carried_forward AND winner_hotkey IS NULL AND winner_repo IS NULL AND NOT winner_is_boss)
        OR (NOT carried_forward AND winner_hotkey IS NOT NULL AND winner_repo IS NOT NULL)
    )
);

-- migrate:down
DROP TABLE IF EXISTS side_round_results;

DELETE FROM side_pool WHERE stage <> 'maths' OR build_id IS NULL;
DROP INDEX IF EXISTS idx_side_pool_stage_split;
ALTER TABLE side_pool DROP CONSTRAINT IF EXISTS side_pool_pkey;
ALTER TABLE side_pool ADD PRIMARY KEY (tournament_id, question_id);
CREATE INDEX IF NOT EXISTS idx_side_pool_split ON side_pool (tournament_id, split);
ALTER TABLE side_pool ALTER COLUMN build_id SET NOT NULL;
ALTER TABLE side_pool DROP CONSTRAINT IF EXISTS side_pool_stage_check;
ALTER TABLE side_pool DROP COLUMN IF EXISTS source_ref;
ALTER TABLE side_pool DROP COLUMN IF EXISTS stage;

DROP TABLE IF EXISTS side_submission_answers;
DELETE FROM side_submissions WHERE answers_sha256 IS NULL;
ALTER TABLE side_submissions ALTER COLUMN answers_sha256 SET NOT NULL;
