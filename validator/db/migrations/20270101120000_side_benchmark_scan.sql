-- migrate:up
-- Cascade tournament: the benchmark contamination scan (validator/side_tournament/contamination.py). side_submissions:
-- the repo files of the entry's commit matching crown benchmark items; side_submission_answers: the stage file's answers
-- rows matching them (dropped, counted in rows_dropped_scan).
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS benchmark_scan JSONB;
ALTER TABLE side_submission_answers ADD COLUMN IF NOT EXISTS benchmark_scan JSONB;

-- migrate:down
ALTER TABLE side_submission_answers DROP COLUMN IF EXISTS benchmark_scan;
ALTER TABLE side_submissions DROP COLUMN IF EXISTS benchmark_scan;
