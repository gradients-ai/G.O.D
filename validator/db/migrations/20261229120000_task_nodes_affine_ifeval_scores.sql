-- migrate:up

ALTER TABLE task_nodes ADD COLUMN IF NOT EXISTS affine_score FLOAT;
ALTER TABLE task_nodes ADD COLUMN IF NOT EXISTS ifeval_prompt_strict FLOAT;

-- migrate:down

ALTER TABLE task_nodes DROP COLUMN ifeval_prompt_strict;
ALTER TABLE task_nodes DROP COLUMN affine_score;
