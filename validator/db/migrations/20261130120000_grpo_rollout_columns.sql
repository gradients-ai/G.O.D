-- migrate:up

ALTER TABLE grpo_tasks ADD COLUMN field_rollouts TEXT;
ALTER TABLE grpo_tasks ADD COLUMN field_sft TEXT;
ALTER TABLE grpo_tasks ADD COLUMN system_prompt TEXT;

-- migrate:down

ALTER TABLE grpo_tasks DROP COLUMN system_prompt;
ALTER TABLE grpo_tasks DROP COLUMN field_sft;
ALTER TABLE grpo_tasks DROP COLUMN field_rollouts;
