-- migrate:up
-- Cascade tournament: the sha256 of the ids a stage pool's draw left out (pool.excluded_ids_sha256 of the source's
-- pool_excluded: the code audit's exclusions and the benchmark overlaps), stored with the draw. Published with the stage
-- seeds once the tournament is completed (GET /v1/cascade/pool-seeds), so the draw can be recomputed and checked.
ALTER TABLE side_pool ADD COLUMN IF NOT EXISTS pool_excluded_sha256 TEXT;

-- migrate:down
ALTER TABLE side_pool DROP COLUMN IF EXISTS pool_excluded_sha256;
