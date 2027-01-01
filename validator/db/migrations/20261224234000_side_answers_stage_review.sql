-- migrate:up
-- Affine answers side tournament cascade (build plan C10): the code review per stage. Each stage's answers file may come
-- with its own commit of the miner's repo (the stage's script); NULL means the entry's commit (side_submissions).
-- A stage's commit is reviewed only when no review of the same miner has covered that commit yet (the entry's commit or
-- another stage's); otherwise the stage row takes that review's status. code_review_commit is the commit the stored
-- status is for; code_review and code_review_reason use the statuses of side_submissions.code_review.
ALTER TABLE side_submission_answers ADD COLUMN IF NOT EXISTS commit_hash TEXT;
ALTER TABLE side_submission_answers ADD COLUMN IF NOT EXISTS code_review TEXT;
ALTER TABLE side_submission_answers ADD COLUMN IF NOT EXISTS code_review_reason TEXT;
ALTER TABLE side_submission_answers ADD COLUMN IF NOT EXISTS code_review_commit TEXT;

-- migrate:down
ALTER TABLE side_submission_answers DROP COLUMN IF EXISTS code_review_commit;
ALTER TABLE side_submission_answers DROP COLUMN IF EXISTS code_review_reason;
ALTER TABLE side_submission_answers DROP COLUMN IF EXISTS code_review;
ALTER TABLE side_submission_answers DROP COLUMN IF EXISTS commit_hash;
