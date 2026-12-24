-- migrate:up

-- The copy check of the affine answers side tournament runs once per tournament, after the scan and the code review. A live
-- submission's copy_checked_at is set (all of them in one transaction) when it has run, so it is not repeated each cycle or after a
-- restart. copy_check holds that miner's result: the pair flags it is in, its public rollout flag, and whether it was held.
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS copy_checked_at TIMESTAMPTZ;
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS copy_check JSONB;

-- migrate:down

ALTER TABLE side_submissions DROP COLUMN IF EXISTS copy_check;
ALTER TABLE side_submissions DROP COLUMN IF EXISTS copy_checked_at;
