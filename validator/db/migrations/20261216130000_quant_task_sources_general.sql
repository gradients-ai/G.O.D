-- migrate:up
-- A general compression task (a public base model on general web text) fills a slot of a quant tournament without a text
-- seed behind it. source_kind says which a row is:
--   text_seed  the task compresses the text boss's model on a text seed task (every existing row); the text tournament,
--              role and task are set.
--   general    no text tournament, role or task; source_model_repo is the base model the task was created on.
ALTER TABLE quant_task_sources ADD COLUMN IF NOT EXISTS source_kind TEXT NOT NULL DEFAULT 'text_seed'
    CHECK (source_kind IN ('text_seed', 'general'));
ALTER TABLE quant_task_sources ALTER COLUMN source_tournament_id DROP NOT NULL;
ALTER TABLE quant_task_sources ALTER COLUMN source_role DROP NOT NULL;
ALTER TABLE quant_task_sources ALTER COLUMN source_task_id DROP NOT NULL;
-- A re-apply after a down: the rows of general tasks came back as the default kind. A row with no text task is general.
UPDATE quant_task_sources SET source_kind = 'general' WHERE source_task_id IS NULL AND source_kind = 'text_seed';
ALTER TABLE quant_task_sources DROP CONSTRAINT IF EXISTS quant_task_sources_text_seed_has_source;
ALTER TABLE quant_task_sources ADD CONSTRAINT quant_task_sources_text_seed_has_source CHECK (
    source_kind <> 'text_seed'
    OR (source_tournament_id IS NOT NULL AND source_role IS NOT NULL AND source_task_id IS NOT NULL)
);

-- migrate:down
-- The three columns stay nullable: rows of general tasks would fail a restored NOT NULL.
ALTER TABLE quant_task_sources DROP CONSTRAINT IF EXISTS quant_task_sources_text_seed_has_source;
ALTER TABLE quant_task_sources DROP COLUMN IF EXISTS source_kind;
