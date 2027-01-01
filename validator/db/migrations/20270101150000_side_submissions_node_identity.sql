-- migrate:up
-- Cascade tournament: the entrant's coldkey and IP address as the metagraph had them when its commit was stored. Enrolment
-- deduplicates later responders against these (one entry per coldkey, IP and GitHub account over the whole window), so
-- an entrant whose node later changes IP or leaves the metagraph still blocks a second entry.
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS coldkey TEXT;
ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS ip TEXT;

-- migrate:down
ALTER TABLE side_submissions DROP COLUMN IF EXISTS ip;
ALTER TABLE side_submissions DROP COLUMN IF EXISTS coldkey;
