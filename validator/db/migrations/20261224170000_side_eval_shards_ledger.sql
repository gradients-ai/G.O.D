-- migrate:up

-- One row per (entrant, shard) of a side tournament sharded eval: the shard job's GPU reservation, its deployment id
-- (to re-attach after a validator restart) and, once it finished, its result.
--   status      running (a job was started and may still be live) or done (result holds the ShardResult).
--   gpu_count   GPUs held against the EVAL_MAX_GPUS cap while the job runs; NULL once released.
--   revision    the model's hub revision and set_hash the plan's hash the job was started for; a done row is reused
--               only for the same pair.
CREATE TABLE IF NOT EXISTS side_eval_shards (
    tournament_id TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    round_number INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    shard INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    gpu_count INTEGER,
    deployment_id TEXT,
    dataset_url TEXT,
    revision TEXT NOT NULL,
    set_hash TEXT NOT NULL,
    result JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tournament_id, round_number, hotkey, shard)
);

-- migrate:down

DROP TABLE IF EXISTS side_eval_shards;
