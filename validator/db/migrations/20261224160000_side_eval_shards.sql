-- migrate:up

-- Eval sets of the affine answers side tournament and the question ids behind every stored per-question vector.
--   side_eval_sets   one row per shard of a round's (or the final's) eval set: its question ids in file order, the task
--                    whose test file they came from, and the sha256 of the whole set (every shard's ids, in shard order).
--                    A round has one shard (its task's 500-question test file); the final has N shards of at most 500.
--   side_evals       gains the question ids its vector is in, the GRPO eval-set fingerprint of the shard (model
--                    independent: reward functions, generation settings, system prompt, chat template, rows), the sha256
--                    of the whole set, and the run fingerprint (model, revision, decoding, set hash) shared by every shard
--                    of one model's sharded eval (NULL when the vector was read from an unsharded task eval).
CREATE TABLE IF NOT EXISTS side_eval_sets (
    tournament_id TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    round_number INTEGER NOT NULL,
    shard INTEGER NOT NULL,
    task_id UUID,
    question_ids TEXT[] NOT NULL,
    test_set_sha256 TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tournament_id, round_number, shard)
);

ALTER TABLE side_evals
    ADD COLUMN IF NOT EXISTS question_ids TEXT[],
    ADD COLUMN IF NOT EXISTS eval_set_fingerprint TEXT,
    ADD COLUMN IF NOT EXISTS test_set_sha256 TEXT,
    ADD COLUMN IF NOT EXISTS run_fingerprint TEXT;

-- migrate:down

ALTER TABLE side_evals
    DROP COLUMN IF EXISTS run_fingerprint,
    DROP COLUMN IF EXISTS test_set_sha256,
    DROP COLUMN IF EXISTS eval_set_fingerprint,
    DROP COLUMN IF EXISTS question_ids;
DROP TABLE IF EXISTS side_eval_sets;
