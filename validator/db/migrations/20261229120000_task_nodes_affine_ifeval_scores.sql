-- migrate:up

-- Nullable, no default: catalog-only. Fail fast instead of queueing task_nodes traffic behind a blocked ALTER.
SET LOCAL lock_timeout = '5s';
ALTER TABLE task_nodes ADD COLUMN IF NOT EXISTS affine_score FLOAT;
ALTER TABLE task_nodes ADD COLUMN IF NOT EXISTS ifeval_prompt_strict FLOAT;

-- migrate:down

ALTER TABLE task_nodes DROP COLUMN IF EXISTS ifeval_prompt_strict;
ALTER TABLE task_nodes DROP COLUMN IF EXISTS affine_score;
