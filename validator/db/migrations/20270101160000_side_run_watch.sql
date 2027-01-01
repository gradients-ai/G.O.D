-- migrate:up
-- Cascade tournament, watching runs that have no duration cap (they are never stopped for time; these only alert):
--   side_eval_shards.started_at       when the shard's current job was started (reserve), kept across re-attach.
--   side_eval_shards.long_run_alerts  how many "live far past its estimate" alerts were sent for the current job.
--   side_lium_rentals                 one row per Cascade Lium pod name: the rental's pod, node, price at rent, rent time,
--                                     last progress and alert counts, and the nodes whose runs failed (not rented again).
ALTER TABLE side_eval_shards ADD COLUMN IF NOT EXISTS started_at TIMESTAMPTZ;
ALTER TABLE side_eval_shards ADD COLUMN IF NOT EXISTS long_run_alerts INTEGER NOT NULL DEFAULT 0;

CREATE TABLE IF NOT EXISTS side_lium_rentals (
    pod_name TEXT PRIMARY KEY,
    record JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- migrate:down
DROP TABLE IF EXISTS side_lium_rentals;
ALTER TABLE side_eval_shards DROP COLUMN IF EXISTS long_run_alerts;
ALTER TABLE side_eval_shards DROP COLUMN IF EXISTS started_at;
