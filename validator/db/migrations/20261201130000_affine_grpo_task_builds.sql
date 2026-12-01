-- migrate:up
-- One row per Affine GRPO task: the content service build it was created from.
--   build_id, ds         the build (ds is also the task's ds label).
--   built_at, checked_at when the service built it and last confirmed it as the newest build possible.
--   check_age_hours      hours from checked_at to the task's creation.
--   stale                true when check_age_hours was over AFFINE_GRPO_MAX_CHECK_AGE_HOURS: the task was created from the
--                        last good build during an Affine outage.
CREATE TABLE IF NOT EXISTS affine_grpo_task_builds (
    task_id UUID PRIMARY KEY REFERENCES tasks(task_id) ON DELETE CASCADE,
    build_id INTEGER NOT NULL,
    ds TEXT NOT NULL,
    built_at TIMESTAMPTZ NOT NULL,
    checked_at TIMESTAMPTZ NOT NULL,
    check_age_hours DOUBLE PRECISION NOT NULL,
    stale BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- migrate:down
DROP TABLE IF EXISTS affine_grpo_task_builds;
