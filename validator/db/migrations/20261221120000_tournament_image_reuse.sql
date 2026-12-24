-- migrate:up
-- An image built for one scope can serve another with the same source (repo and commit) and variant, while it is recent:
-- the other scope gets its own row, ready at once with the same image_ref, and reused_from_scope names the scope that
-- built it (NULL: built for this scope). The index serves the lookup of such a donor by source and variant.
ALTER TABLE tournament_images ADD COLUMN IF NOT EXISTS reused_from_scope TEXT;

CREATE INDEX IF NOT EXISTS idx_tournament_images_source_variant ON tournament_images (source, variant);

-- migrate:down
DROP INDEX IF EXISTS idx_tournament_images_source_variant;
ALTER TABLE tournament_images DROP COLUMN IF EXISTS reused_from_scope;
