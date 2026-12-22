-- migrate:up
-- The Affine task prize (validator/scoring/tournaments.py place_share), decided when the rows are written at tournament
-- completion (validator/tournament/boss_head_to_heads.py). Rows written before this migration hold false for both flags,
-- so a tournament already stored keeps paying what it paid.
--   is_affine_task     the task is an Affine task (validator/tournament/affine_tasks.py).
--   affine_top_scorer  the miner has the best score on that Affine task among the miners other than the boss.
-- The top scorer of an Affine task outside the top three gets a row of its own for that task, with final_position NULL
-- (a top scorer in 2nd or 3rd is marked on its place row; one in 1st gets no prize).
ALTER TABLE tournament_boss_head_to_heads ADD COLUMN IF NOT EXISTS is_affine_task BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE tournament_boss_head_to_heads ADD COLUMN IF NOT EXISTS affine_top_scorer BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE tournament_boss_head_to_heads ALTER COLUMN final_position DROP NOT NULL;

-- migrate:down
DELETE FROM tournament_boss_head_to_heads WHERE final_position IS NULL;
ALTER TABLE tournament_boss_head_to_heads ALTER COLUMN final_position SET NOT NULL;
ALTER TABLE tournament_boss_head_to_heads DROP COLUMN IF EXISTS affine_top_scorer;
ALTER TABLE tournament_boss_head_to_heads DROP COLUMN IF EXISTS is_affine_task;
