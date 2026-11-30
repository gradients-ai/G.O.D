-- migrate:up
-- Seed role of the text tournament's GRPO task (text_r3_grpo): trained by the text boss at tournament start and played in
-- round 3 or in the boss round. The role CHECK is replaced with the existing list plus this one.
ALTER TABLE tournament_seed_tasks DROP CONSTRAINT IF EXISTS tournament_seed_tasks_role_check;
ALTER TABLE tournament_seed_tasks ADD CONSTRAINT tournament_seed_tasks_role_check CHECK (role IN (
    'input_small', 'input_large', 'boss_instruct', 'boss_chained_freeform', 'boss_chained_fixed',
    'boss_continuous_instruct', 'boss_continuous_freeform', 'boss_continuous_fixed',
    'text_r1', 'text_r2', 'text_r3', 'text_r3_grpo', 'text_continuous',
    'boss_r2_freeform', 'boss_r2_fixed', 'boss_r3_freeform', 'boss_r3_fixed',
    'quant_r1', 'quant_r2', 'quant_r3'
));

-- migrate:down
-- The previous constraint is restored NOT VALID: rows with the new role are kept and not checked (they are never deleted here);
-- the constraint only applies to rows written or updated from now on.
ALTER TABLE tournament_seed_tasks DROP CONSTRAINT IF EXISTS tournament_seed_tasks_role_check;
ALTER TABLE tournament_seed_tasks ADD CONSTRAINT tournament_seed_tasks_role_check CHECK (role IN (
    'input_small', 'input_large', 'boss_instruct', 'boss_chained_freeform', 'boss_chained_fixed',
    'boss_continuous_instruct', 'boss_continuous_freeform', 'boss_continuous_fixed',
    'text_r1', 'text_r2', 'text_r3', 'text_continuous',
    'boss_r2_freeform', 'boss_r2_fixed', 'boss_r3_freeform', 'boss_r3_fixed',
    'quant_r1', 'quant_r2', 'quant_r3'
)) NOT VALID;
