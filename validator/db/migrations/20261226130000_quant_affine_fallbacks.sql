-- migrate:up
-- The Affine slot of a compression tournament that fell back to its normal compression task (seed_tasks.draw_affine_or_fall_back):
-- one row per quant tournament and slot, written when the fallback is decided, so the slot stays normal for the rest of the
-- tournament even if its normal task is discarded before it is recorded anywhere else.
--   reason   why the slot fell back: 'prep_failures' (its Affine tasks kept failing prep) or 'draw_failures' (its Affine
--            task kept failing to be created).
CREATE TABLE IF NOT EXISTS quant_affine_fallbacks (
    quant_tournament_id TEXT NOT NULL REFERENCES tournaments(tournament_id),
    slot TEXT NOT NULL,
    reason TEXT NOT NULL CHECK (reason IN ('prep_failures', 'draw_failures')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (quant_tournament_id, slot)
);

-- migrate:down
DROP TABLE IF EXISTS quant_affine_fallbacks;
