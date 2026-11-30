"""TEXT_ROUND_THREE_TASK: which of the text_r3_grpo and text_r3 seeds round 3 plays, the boss round playing the other.

Both values build the seven crown tasks of a seeded text tournament from the same five seeds. A tournament with no
text_r3_grpo seed row (it started before that seed existed) keeps the layout it started with whatever the constant says, and
the boss round follows what round 3 actually played, so a constant changed mid-tournament cannot unbalance the crown. Drives
the real seed creation and round/boss-round task creation over the `world` fixture of test_text_seed_rounds.py.
"""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskType
from tests.validator.tournament.test_seed_tasks import TID
from tests.validator.tournament.test_seed_tasks import env  # noqa: F401  (fixture)
from tests.validator.tournament.test_text_seed_rounds import TextWorld
from validator.tournament import constants as t_cst
from validator.tournament import seed_tasks
from validator.tournament import task_creator
from validator.tournament.models import SeedRole


BOSS_ROUND_ID = "round_boss"

# What each crown task is: a seed's role, or the kind of task a round drew.
GRPO_LAYOUT = [
    SeedRole.TEXT_R1,
    SeedRole.TEXT_R2,
    SeedRole.TEXT_R3_GRPO,
    SeedRole.TEXT_CONTINUOUS,
    SeedRole.TEXT_R3,
    "drawn DpoTask",
    "big task",
]
ROLLBACK_LAYOUT = [
    SeedRole.TEXT_R1,
    SeedRole.TEXT_R2,
    SeedRole.TEXT_R3,
    SeedRole.TEXT_CONTINUOUS,
    SeedRole.TEXT_R3_GRPO,
    "drawn DpoTask",
    "big task",
]
LEGACY_LAYOUT = [
    SeedRole.TEXT_R1,
    SeedRole.TEXT_R2,
    SeedRole.TEXT_R3,
    SeedRole.TEXT_CONTINUOUS,
    "drawn GrpoTask",
    "drawn DpoTask",
    "big task",
]


@pytest.fixture
def world(env, monkeypatch) -> TextWorld:  # noqa: F811
    world = TextWorld(env, monkeypatch)
    world.drawn: list[tuple[TaskType, object]] = []

    async def make_continuous(config, lineage, seed_model):
        task = SimpleNamespace(
            task_id=uuid4(),
            task_type=TaskType.CHATTASK,
            training_start_point=TrainingStartPoint.CONTINUOUS_SFT,
            model_id=seed_model,
            model_params_count=8_000_000_000,
        )
        env.tasks[task.task_id] = task
        return task

    async def make_by_type(task_type, config, models, instruct_datasets, dpo_datasets, **kwargs):
        world.drawn.append((task_type, models))
        big = models == ("pool", t_cst.BOSS_ROUND_LARGE_INSTRUCT_MIN_SIZE_B, t_cst.BOSS_ROUND_LARGE_INSTRUCT_MAX_SIZE_B)
        task = SimpleNamespace(
            task_id=uuid4(),
            task_type=task_type,
            training_start_point=TrainingStartPoint.DEFAULT,
            model_id="org/drawn",
            model_params_count=(40 if big else 4) * 1_000_000_000,
        )
        env.tasks[task.task_id] = task
        return task

    monkeypatch.setattr(seed_tasks, "create_continuous_sft_task", make_continuous)
    monkeypatch.setattr(task_creator, "_create_task_by_type", make_by_type)
    monkeypatch.setattr(
        task_creator,
        "_get_text_models",
        lambda _keypair, smallest_size_b=None, largest_size_b=None: ("pool", smallest_size_b, largest_size_b),
    )
    monkeypatch.setattr(task_creator, "_get_instruct_text_datasets", lambda _keypair: "datasets")
    monkeypatch.setattr(task_creator, "_get_dpo_datasets", lambda _keypair: "dpo")
    return world


def _kind(world: TextWorld, task) -> SeedRole | str:
    seed = next((row for row in world.env.store.rows if str(row.task_id) == str(task.task_id)), None)
    if seed is not None:
        return seed.role
    return "big task" if task_creator.is_text_big_task(task) else f"drawn {task.task_type.value}"


async def _play_rounds(world: TextWorld) -> list:
    tasks = []
    for number in (1, 2, 3):
        (task_id,) = await task_creator.create_text_tournament_tasks(world.round_of(number), TID, world.env.config)
        tasks.append(world.env.tasks[next(key for key in world.env.tasks if str(key) == task_id)])
    return tasks


async def _boss_round(world: TextWorld) -> list:
    stage_one = await task_creator._create_seeded_text_boss_round_tasks(TID, BOSS_ROUND_ID, world.env.config)
    big = await task_creator.create_seeded_text_big_task(TID, BOSS_ROUND_ID, world.env.config)
    return [*stage_one, big]


async def _crown_tasks(world: TextWorld) -> list[SeedRole | str]:
    rounds = await _play_rounds(world)
    return [_kind(world, task) for task in [*rounds, *await _boss_round(world)]]


def _attached_round(world: TextWorld, role: SeedRole) -> str | None:
    return next(row for row in world.env.store.rows if row.role == role).attached_round_id


class TestBothValues:
    async def test_launch_value_round_three_plays_grpo_and_the_boss_round_text_r3(self, world, monkeypatch):
        monkeypatch.setattr(t_cst, "TEXT_ROUND_THREE_TASK", SeedRole.TEXT_R3_GRPO)
        await world.create_seeds()

        crown = await _crown_tasks(world)

        assert crown == GRPO_LAYOUT and len(crown) == t_cst.CROWN_TASKS
        assert _attached_round(world, SeedRole.TEXT_R3_GRPO).endswith("_3")
        assert _attached_round(world, SeedRole.TEXT_R3) == BOSS_ROUND_ID
        # the boss round drew only the DPO task (capped pool) and the big task: neither seed is drawn again
        assert [task_type for task_type, _ in world.drawn] == [TaskType.DPOTASK, TaskType.INSTRUCTTEXTTASK]

    async def test_rollback_value_round_three_plays_text_r3_and_the_boss_round_the_grpo_seed(self, world, monkeypatch):
        monkeypatch.setattr(t_cst, "TEXT_ROUND_THREE_TASK", SeedRole.TEXT_R3)
        await world.create_seeds()

        crown = await _crown_tasks(world)

        assert crown == ROLLBACK_LAYOUT and len(crown) == t_cst.CROWN_TASKS
        assert _attached_round(world, SeedRole.TEXT_R3).endswith("_3")
        assert _attached_round(world, SeedRole.TEXT_R3_GRPO) == BOSS_ROUND_ID
        assert [task_type for task_type, _ in world.drawn] == [TaskType.DPOTASK, TaskType.INSTRUCTTEXTTASK]

    @pytest.mark.parametrize("value", [SeedRole.TEXT_R3_GRPO, SeedRole.TEXT_R3])
    async def test_both_seeds_are_created_whatever_the_value(self, world, monkeypatch, value):
        monkeypatch.setattr(t_cst, "TEXT_ROUND_THREE_TASK", value)

        seeds = await world.create_seeds()

        assert {SeedRole.TEXT_R3, SeedRole.TEXT_R3_GRPO} <= set(seeds)


class TestATournamentWithoutTheGrpoSeed:
    """Started before the GRPO seed existed: four seed rows, and the layout it started with."""

    @pytest.fixture
    async def legacy(self, world, monkeypatch):
        monkeypatch.setattr(
            seed_tasks,
            "TEXT_SEED_CREATION_ORDER",
            tuple(role for role in seed_tasks.TEXT_SEED_CREATION_ORDER if role != SeedRole.TEXT_R3_GRPO),
        )
        await world.create_seeds()
        assert not any(row.role == SeedRole.TEXT_R3_GRPO for row in world.env.store.rows)
        return world

    @pytest.mark.parametrize("value", [SeedRole.TEXT_R3_GRPO, SeedRole.TEXT_R3])
    async def test_keeps_its_layout_in_round_three_and_the_boss_round_whatever_the_value(self, legacy, monkeypatch, value):
        monkeypatch.setattr(t_cst, "TEXT_ROUND_THREE_TASK", value)

        crown = await _crown_tasks(legacy)

        assert crown == LEGACY_LAYOUT
        # its GRPO task is drawn like before, from the capped pool
        grpo_pool = next(models for task_type, models in legacy.drawn if task_type == TaskType.GRPOTASK)
        assert grpo_pool == ("pool", None, t_cst.PREFERENCE_TASK_MAX_SIZE_B)
        assert legacy.grpo_calls == []


class TestAConstantChangedMidTournament:
    async def test_flipped_to_text_r3_after_round_three_the_boss_round_still_plays_text_r3(self, world, monkeypatch):
        monkeypatch.setattr(t_cst, "TEXT_ROUND_THREE_TASK", SeedRole.TEXT_R3_GRPO)
        await world.create_seeds()
        rounds = await _play_rounds(world)

        monkeypatch.setattr(t_cst, "TEXT_ROUND_THREE_TASK", SeedRole.TEXT_R3)
        boss_round = await _boss_round(world)

        assert [_kind(world, task) for task in [*rounds, *boss_round]] == GRPO_LAYOUT

    async def test_flipped_to_grpo_after_round_three_the_boss_round_still_plays_the_grpo_seed(self, world, monkeypatch):
        monkeypatch.setattr(t_cst, "TEXT_ROUND_THREE_TASK", SeedRole.TEXT_R3)
        await world.create_seeds()
        rounds = await _play_rounds(world)

        monkeypatch.setattr(t_cst, "TEXT_ROUND_THREE_TASK", SeedRole.TEXT_R3_GRPO)
        boss_round = await _boss_round(world)

        assert [_kind(world, task) for task in [*rounds, *boss_round]] == ROLLBACK_LAYOUT

    async def test_a_restarted_round_three_keeps_the_task_it_holds(self, world, monkeypatch):
        monkeypatch.setattr(t_cst, "TEXT_ROUND_THREE_TASK", SeedRole.TEXT_R3_GRPO)
        await world.create_seeds()
        first = await task_creator.create_text_tournament_tasks(world.round_of(3), TID, world.env.config)

        monkeypatch.setattr(t_cst, "TEXT_ROUND_THREE_TASK", SeedRole.TEXT_R3)
        again = await task_creator.create_text_tournament_tasks(world.round_of(3), TID, world.env.config)

        assert again == first and len(world.registry) == 1
        assert _attached_round(world, SeedRole.TEXT_R3) is None
