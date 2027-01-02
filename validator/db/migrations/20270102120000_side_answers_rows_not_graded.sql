-- migrate:up
-- Cascade tournament: code answers rows kept without a score because the file's grading time was used up
-- (validator/side_tournament/grade.py, CODE_FILE_GRADE_BUDGET_S). NULL for files cleaned before this column.
ALTER TABLE side_submission_answers ADD COLUMN IF NOT EXISTS rows_not_graded INTEGER;

-- migrate:down
ALTER TABLE side_submission_answers DROP COLUMN IF EXISTS rows_not_graded;
