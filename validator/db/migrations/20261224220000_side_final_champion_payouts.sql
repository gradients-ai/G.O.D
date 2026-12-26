-- migrate:up
-- Affine answers side tournament final, D4 and D7 (WanderingWeights 2026-12-26).
--   side_final_verdicts  week_one: there was no previous champion, so the boss was a baseline only and the round 3 winner won.
--                        champion_hotkey / champion_tournament_id: the champion after this edition, the next edition's boss
--                        (its script is that hotkey's participant row in champion_tournament_id).
--   side_payouts         two rows per verdict, place 1 and place 2, each with its share of miner emissions (amount).
ALTER TABLE side_final_verdicts ADD COLUMN IF NOT EXISTS week_one BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE side_final_verdicts ADD COLUMN IF NOT EXISTS champion_hotkey TEXT;
ALTER TABLE side_final_verdicts ADD COLUMN IF NOT EXISTS champion_tournament_id TEXT;

ALTER TABLE side_payouts ADD COLUMN IF NOT EXISTS place SMALLINT NOT NULL DEFAULT 1 CHECK (place IN (1, 2));
ALTER TABLE side_payouts DROP CONSTRAINT IF EXISTS side_payouts_pkey;
ALTER TABLE side_payouts ADD PRIMARY KEY (tournament_id, place);

-- migrate:down
DELETE FROM side_payouts WHERE place <> 1;
ALTER TABLE side_payouts DROP CONSTRAINT IF EXISTS side_payouts_pkey;
ALTER TABLE side_payouts DROP COLUMN IF EXISTS place;
ALTER TABLE side_payouts ADD PRIMARY KEY (tournament_id);

ALTER TABLE side_final_verdicts DROP COLUMN IF EXISTS champion_tournament_id;
ALTER TABLE side_final_verdicts DROP COLUMN IF EXISTS champion_hotkey;
ALTER TABLE side_final_verdicts DROP COLUMN IF EXISTS week_one;
