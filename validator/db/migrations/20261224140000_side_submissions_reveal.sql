-- migrate:up

-- Where the committed answers file is downloaded from at reveal, and why a submission was rejected (at enrolment or reveal).
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS answers_url TEXT;
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS rejected_reason TEXT;
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS rejected_at TIMESTAMPTZ;

-- migrate:down

ALTER TABLE side_submissions DROP COLUMN IF EXISTS rejected_at;
ALTER TABLE side_submissions DROP COLUMN IF EXISTS rejected_reason;
ALTER TABLE side_submissions DROP COLUMN IF EXISTS answers_url;
