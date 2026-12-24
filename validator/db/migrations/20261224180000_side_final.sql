-- migrate:up
-- Final of the affine answers side tournament.
--   side_final_candidates  one row per finalist: its 99% lower bound against the boss on the final question set, whether it
--                          beat the boss, and (once run, only for those that did) the benchmark gates and their detail.
--   side_final_verdicts    the verdict, once: the winner (NULL: the boss holds), its text (lower bounds and gates only).
--   side_payouts           a recorded payout of a verdict (a row only: no transfer, no weights change).
CREATE TABLE IF NOT EXISTS side_final_candidates (
    tournament_id TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    hotkey TEXT NOT NULL,
    repo TEXT NOT NULL,
    lower_bound DOUBLE PRECISION NOT NULL,
    beats_boss BOOLEAN NOT NULL,
    gates_passed BOOLEAN,
    gates JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tournament_id, hotkey)
);

CREATE TABLE IF NOT EXISTS side_final_verdicts (
    tournament_id TEXT PRIMARY KEY REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    winner_hotkey TEXT,
    boss_holds BOOLEAN NOT NULL,
    verdict_text TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS side_payouts (
    tournament_id TEXT PRIMARY KEY REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    hotkey TEXT NOT NULL,
    amount DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- migrate:down
DROP TABLE IF EXISTS side_payouts;
DROP TABLE IF EXISTS side_final_verdicts;
DROP TABLE IF EXISTS side_final_candidates;
