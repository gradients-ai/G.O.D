-- migrate:up
-- A general compression task (a public base model on general web text) fills a slot of a quant tournament without a text
-- seed behind it, like an Affine task (20261220120000_quant_task_sources_affine.sql, which added source_kind and made the
-- text seed columns nullable). This only admits the third kind:
--   general    no text tournament, role or task; source_model_repo is the base model the task was created on.
ALTER TABLE quant_task_sources DROP CONSTRAINT IF EXISTS quant_task_sources_source_kind_check;
ALTER TABLE quant_task_sources ADD CONSTRAINT quant_task_sources_source_kind_check
    CHECK (source_kind IN ('text_seed', 'affine', 'general'));

-- migrate:down
-- NOT VALID: rows of general tasks stay as they are; only new rows are held to the two older kinds.
ALTER TABLE quant_task_sources DROP CONSTRAINT IF EXISTS quant_task_sources_source_kind_check;
ALTER TABLE quant_task_sources ADD CONSTRAINT quant_task_sources_source_kind_check
    CHECK (source_kind IN ('text_seed', 'affine')) NOT VALID;
