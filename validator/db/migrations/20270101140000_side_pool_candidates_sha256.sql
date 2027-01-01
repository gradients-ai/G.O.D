-- migrate:up
-- Cascade tournament: the sha256 of the candidate ids a stage pool was drawn from (pool.candidate_ids_sha256 of the
-- source's candidates: every question of the stage's train and test file), stored with the draw. Published with the stage
-- seeds once the tournament is completed (GET /v1/cascade/pool-seeds), so a recomputed draw can show it used the same set.
ALTER TABLE side_pool ADD COLUMN IF NOT EXISTS candidates_sha256 TEXT;

-- migrate:down
ALTER TABLE side_pool DROP COLUMN IF EXISTS candidates_sha256;
