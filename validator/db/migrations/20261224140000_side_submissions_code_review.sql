-- migrate:up

-- Code review of an affine answers side tournament entrant, run before round 1: the verdict status (same values as
-- tournament_participants.code_review: clean, pending, needs_review, error, accepted, rejected) and the reason for an operator.
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS code_review TEXT;
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS code_review_reason TEXT;

-- migrate:down

ALTER TABLE side_submissions DROP COLUMN IF EXISTS code_review_reason;
ALTER TABLE side_submissions DROP COLUMN IF EXISTS code_review;
