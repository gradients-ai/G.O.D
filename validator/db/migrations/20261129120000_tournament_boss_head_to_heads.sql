-- migrate:up
-- One row per task a miner in a paid place (2nd, 3rd) played head-to-head against the boss, in a tournament that plays the
-- round plan. Written once, when the tournament completes, and read by the weight setter: each win adds a bonus to that
-- place's share of the pool.
--   hotkey           the miner.
--   final_position   its place (2 or 3).
--   task_id          the task: the task of a round 1-3, or a boss-round task (2nd only, when it played the boss round).
--   round_number     the round the task belongs to.
--   outcome          how the task went for the miner against the boss: win, within_smaller, within_larger or beyond.
CREATE TABLE IF NOT EXISTS tournament_boss_head_to_heads (
    tournament_id TEXT NOT NULL REFERENCES tournaments(tournament_id),
    hotkey TEXT NOT NULL,
    final_position INTEGER NOT NULL,
    task_id UUID NOT NULL,
    round_number INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tournament_id, hotkey, task_id)
);

-- migrate:down
DROP TABLE IF EXISTS tournament_boss_head_to_heads;
