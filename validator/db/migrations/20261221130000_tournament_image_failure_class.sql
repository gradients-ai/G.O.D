-- migrate:up
-- Image build failures. dockerfile: the Dockerfile path chosen at snapshot time, so a failed build can be rebuilt from the
-- same snapshot. rebuild_attempts: pipelines started after a failed one. failure_class: set when the image fails, infra
-- (our side), code (the submission) or unknown; NULL otherwise and on rows failed before this column existed.
ALTER TABLE tournament_images ADD COLUMN IF NOT EXISTS dockerfile TEXT;
ALTER TABLE tournament_images ADD COLUMN IF NOT EXISTS rebuild_attempts INTEGER NOT NULL DEFAULT 0;
ALTER TABLE tournament_images ADD COLUMN IF NOT EXISTS failure_class TEXT
    CHECK (failure_class IN ('infra', 'code', 'unknown'));

-- migrate:down
ALTER TABLE tournament_images DROP COLUMN IF EXISTS failure_class;
ALTER TABLE tournament_images DROP COLUMN IF EXISTS rebuild_attempts;
ALTER TABLE tournament_images DROP COLUMN IF EXISTS dockerfile;
