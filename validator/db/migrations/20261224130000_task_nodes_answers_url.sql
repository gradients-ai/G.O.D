-- migrate:up

-- Per-miner answers file of an affine answers side tournament round: the S3 url of that miner's cleaned answers, which the
-- trainer places in the miner's own job only. NULL (every other task) leaves the training request unchanged.
ALTER TABLE task_nodes ADD COLUMN IF NOT EXISTS answers_url TEXT;

-- migrate:down

ALTER TABLE task_nodes DROP COLUMN IF EXISTS answers_url;
