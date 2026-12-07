-- migrate:up
-- The unit a freeform task's penalty constants (bar_cap, penalty_knee, penalty_curvature) are set in, pinned at
-- creation. 'ratio': the excess is the served loss over the same-SKU bf16 reference, minus 1. 'nats': the excess is
-- the served loss minus the reference, in nats per token. Existing rows, and the fixed track, hold 'ratio'.
ALTER TABLE quant_tasks ADD COLUMN IF NOT EXISTS penalty_unit TEXT NOT NULL DEFAULT 'ratio'
    CHECK (penalty_unit IN ('ratio', 'nats'));

-- migrate:down
ALTER TABLE quant_tasks DROP COLUMN IF EXISTS penalty_unit;
