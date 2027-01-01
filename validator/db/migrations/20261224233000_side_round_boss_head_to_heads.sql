-- migrate:up
-- Affine answers side tournament cascade (build plan C3): each round's head-to-heads against the boss, stored when the round
-- is published. The boss plays every round as an entrant; the overall challenger (the finalist) earns the main tournaments'
-- 2nd-place bonus for each round it won against the boss (final.place_payouts). One JSON object per round:
-- {hotkey: {"beats_boss": bool | null, "lower_bound": float | null, "mean_gap": float | null, "n_questions": int, "reason": str}}
-- for every challenger of the round (never the boss); beats_boss is null when the boss has no result on the round.
ALTER TABLE side_round_results ADD COLUMN IF NOT EXISTS boss_head_to_heads JSONB;

-- migrate:down
ALTER TABLE side_round_results DROP COLUMN IF EXISTS boss_head_to_heads;
