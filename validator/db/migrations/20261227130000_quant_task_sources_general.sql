-- migrate:up
-- A general compression task (a public base model on general web text) fills a slot of a quant tournament without a text
-- seed behind it, like an Affine task (20261226120000_quant_task_sources_affine.sql, which added source_kind and made the
-- text seed columns nullable). This only admits the third kind:
--   general    no text tournament, role or task; source_model_repo is the base model the task was created on.
ALTER TABLE quant_task_sources DROP CONSTRAINT IF EXISTS quant_task_sources_source_kind_check;
ALTER TABLE quant_task_sources ADD CONSTRAINT quant_task_sources_source_kind_check
    CHECK (source_kind IN ('text_seed', 'affine', 'general'));
-- A re-apply after a down: the Affine migration marked every row with no text task as affine. Rows of the general slots
-- (QUANT_GENERAL_SLOTS; never an Affine slot) are general.
UPDATE quant_task_sources SET source_kind = 'general'
    WHERE source_kind = 'affine' AND source_task_id IS NULL AND slot IN ('r2', 'boss_r2_freeform');

-- migrate:down
-- NOT VALID: rows of general tasks stay as they are; only new rows are held to the two older kinds.
ALTER TABLE quant_task_sources DROP CONSTRAINT IF EXISTS quant_task_sources_source_kind_check;
ALTER TABLE quant_task_sources ADD CONSTRAINT quant_task_sources_source_kind_check
    CHECK (source_kind IN ('text_seed', 'affine')) NOT VALID;
