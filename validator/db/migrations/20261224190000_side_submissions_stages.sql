-- migrate:up

-- Stage markers of the affine answers side tournament driver, so each stage is derived from the database and survives a restart:
-- cleaned_at is set once the cleaned answers are stored, scanned_at once the smuggling scan has dropped its rows and the
-- scanned answers are stored. rows_dropped_pool / rows_dropped_clean are filled at the first, rows_dropped_scan at the second.
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS cleaned_at TIMESTAMPTZ;
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS scanned_at TIMESTAMPTZ;

-- migrate:down

ALTER TABLE side_submissions DROP COLUMN IF EXISTS scanned_at;
ALTER TABLE side_submissions DROP COLUMN IF EXISTS cleaned_at;
