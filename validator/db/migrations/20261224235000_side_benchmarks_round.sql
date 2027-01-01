-- migrate:up
-- Affine answers side tournament cascade (build plan C8): a benchmark run belongs to a round. side_benchmarks gains
-- round_number (default 4: every existing row is a final's run, SIDE_FINAL_ROUND_NUMBER) and its primary key includes it,
-- so a model's TB2 runs of a round's gate and of the final are separate rows. hotkey holds the model label of the gates
-- ("gate:<repo>@<revision>") for gate runs.
ALTER TABLE side_benchmarks ADD COLUMN IF NOT EXISTS round_number SMALLINT NOT NULL DEFAULT 4;
ALTER TABLE side_benchmarks DROP CONSTRAINT IF EXISTS side_benchmarks_pkey;
ALTER TABLE side_benchmarks ADD PRIMARY KEY (tournament_id, round_number, hotkey, benchmark, run_index);

-- migrate:down
DELETE FROM side_benchmarks WHERE round_number <> 4;
ALTER TABLE side_benchmarks DROP CONSTRAINT IF EXISTS side_benchmarks_pkey;
ALTER TABLE side_benchmarks ADD PRIMARY KEY (tournament_id, hotkey, benchmark, run_index);
ALTER TABLE side_benchmarks DROP COLUMN IF EXISTS round_number;
