-- migrate:up
-- Affine answers side tournament cascade (WanderingWeights, 2027-01-01): later rounds are gated on held-out slices of the
-- earlier stages' pools. side_pool.split also accepts gate_r2 (the IF pool's round 2 gate) and gate_final (the IF and maths
-- pools' final gate).
ALTER TABLE side_pool DROP CONSTRAINT IF EXISTS side_pool_split_check;
ALTER TABLE side_pool ADD CONSTRAINT side_pool_split_check
    CHECK (split IN ('r1', 'r2', 'r3', 'final', 'spare', 'gate_r2', 'gate_final'));

-- migrate:down
DELETE FROM side_pool WHERE split IN ('gate_r2', 'gate_final');
ALTER TABLE side_pool DROP CONSTRAINT IF EXISTS side_pool_split_check;
ALTER TABLE side_pool ADD CONSTRAINT side_pool_split_check CHECK (split IN ('r1', 'r2', 'r3', 'final', 'spare'));
