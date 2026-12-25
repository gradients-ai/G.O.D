-- migrate:up
-- The corpus documents each general compression task drew (validator/tasks/general_corpus.py): one row per task.
--   task_id           the compression task (deleting the task keeps the row: its documents stay used).
--   ds                the task's ds label (corpora, tournament, slot, attempt).
--   document_hashes   hash of every document the draw took, train and held-out alike. A later draw skips them all,
--                     so a past train row is never a later test row.
CREATE TABLE IF NOT EXISTS quant_general_draws (
    task_id UUID PRIMARY KEY,
    ds TEXT NOT NULL,
    document_hashes TEXT[] NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- migrate:down
DROP TABLE IF EXISTS quant_general_draws;
