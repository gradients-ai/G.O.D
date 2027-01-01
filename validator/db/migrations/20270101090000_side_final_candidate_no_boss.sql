-- migrate:up
-- Cascade tournament (WanderingWeights, 2027-01-01): the boss no longer trains in the final, so a finalist has no lower
-- bound against it on the code set. lower_bound and beats_boss are NULL for such a row; the crown's result is gates_passed
-- and gates.
ALTER TABLE side_final_candidates ALTER COLUMN lower_bound DROP NOT NULL;
ALTER TABLE side_final_candidates ALTER COLUMN beats_boss DROP NOT NULL;

-- migrate:down
DELETE FROM side_final_candidates WHERE lower_bound IS NULL OR beats_boss IS NULL;
ALTER TABLE side_final_candidates ALTER COLUMN lower_bound SET NOT NULL;
ALTER TABLE side_final_candidates ALTER COLUMN beats_boss SET NOT NULL;
