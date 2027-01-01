"""Round 3 of a seeded text tournament: the task the round creates, which is not a seed, and the crown it leads to.

Round 3 creates the classification lineage's task; the boss round then attaches the text_r3 seed. After a round 3 that
played the text_r3 seed the boss round draws its own GRPO task instead. A round-3 GRPO task (of a tournament that plays
the Affine GRPO task there) is still boss-trained: the boss is assigned to it with the round's miners, gets its training
row with its pinned repo like any of them, and has its per-prompt vector stored, so the crown's head-to-head on the task
pairs. Drives the real task creation, node assignment, training-row creation and result persistence; the layout tests run
over the `world` fixture of test_text_seed_rounds.py, the vector-storage gate against a real Postgres.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID
from uuid import uuid4

import numpy as np
import pytest

from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from tests.validator.tournament.test_compression_rounds import _Db
from tests.validator.tournament.test_compression_rounds import cluster  # noqa: F401  (fixture)
from tests.validator.tournament.test_seed_tasks import TID
from tests.validator.tournament.test_seed_tasks import env  # noqa: F401  (fixture)
from tests.validator.tournament.test_text_seed_rounds import MINERS
from tests.validator.tournament.test_text_seed_rounds import TextWorld
from tests.validator.tournament.test_text_seed_rounds import _grpo
from validator.db.sql import tournament_performance
from validator.db.sql.submissions_and_scoring import StoredLosses
from validator.scoring import tasks as scoring_tasks
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.models import MinerResultsText
from validator.tasks.models import is_absolutely_scored_grpo
from validator.tournament import classification as cls_cst
from validator.tournament import constants as t_cst
from validator.tournament import orchestrator
from validator.tournament import round_results
from validator.tournament import seed_tasks
from validator.tournament import task_creator
from validator.tournament import tournament_manager as tm
from validator.tournament.crown import HeadToHeadOutcome
from validator.tournament.models import SeedRole
from validator.tournament.models import TextRoundSpec
from validator.tournament.models import TournamentTask
from validator.tournament.models import TrainingRepoInfo
from validator.tournament.task_reads import TaskReads


BOSS = EMISSION_BURN_HOTKEY
BOSS_ROUND_ID = "round_boss"
PROMPTS = 500

# What each crown task is: a seed's role, or the kind of task a round made.
PLANNED_LAYOUT = [
    SeedRole.TEXT_R1,
    SeedRole.TEXT_R2,
    "classification task",
    SeedRole.TEXT_CONTINUOUS,
    SeedRole.TEXT_R3,
    "created DpoTask",
    "big task",
]
INSTRUCT_ROUND_THREE_LAYOUT = [
    SeedRole.TEXT_R1,
    SeedRole.TEXT_R2,
    SeedRole.TEXT_R3,
    SeedRole.TEXT_CONTINUOUS,
    "created GrpoTask",
    "created DpoTask",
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
    if cls_cst.is_classification_task(task):
        return "classification task"
    return "big task" if task_creator.is_text_big_task(task) else f"created {task.task_type.value}"


async def _play_rounds(world: TextWorld) -> list:
    tasks = []
    for number in (1, 2, 3):
        (task_id,) = await task_creator.create_text_tournament_tasks(world.round_of(number), TID, world.env.config)
        tasks.append(world.env.tasks[UUID(task_id)])
    return tasks


async def _boss_round(world: TextWorld) -> list:
    stage_one = await task_creator._create_seeded_text_boss_round_tasks(TID, BOSS_ROUND_ID, world.env.config)
    big = await task_creator.create_seeded_text_big_task(TID, BOSS_ROUND_ID, world.env.config)
    return [*stage_one, big]


def _attached_round(world: TextWorld, role: SeedRole) -> str | None:
    return next(row for row in world.env.store.rows if row.role == role).attached_round_id


class TestTheCrownTasks:
    async def test_round_three_plays_the_classification_task_and_the_boss_round_attaches_text_r3(self, world):
        seeds = await world.create_seeds()
        assert SeedRole.TEXT_R3 in seeds and world.classification_calls == []  # text_r3 is seeded at start, round 3's not

        rounds = await _play_rounds(world)
        crown = [_kind(world, task) for task in [*rounds, *await _boss_round(world)]]

        assert crown == PLANNED_LAYOUT and len(crown) == t_cst.CROWN_TASKS
        # one classification task per tournament, created by round 3; no Affine GRPO task
        assert world.classification_calls == [cls_cst.round_three_lineage()] and world.grpo_calls == []
        assert _attached_round(world, SeedRole.TEXT_R3) == BOSS_ROUND_ID  # the boss's upfront run is its entry there
        # the boss round drew only the DPO task (capped pool) and the big task
        assert [task_type for task_type, _ in world.drawn] == [TaskType.DPOTASK, TaskType.INSTRUCTTEXTTASK]

    async def test_a_round_three_given_the_text_r3_seed_leaves_the_grpo_task_to_the_boss_round(self, world, monkeypatch):
        plan = (*t_cst.TEXT_ROUND_PLAN[:2], TextRoundSpec(round_number=3, seed_role=SeedRole.TEXT_R3, advance=1))
        monkeypatch.setattr(t_cst, "TEXT_ROUND_PLAN", plan)
        await world.create_seeds()

        rounds = await _play_rounds(world)
        crown = [_kind(world, task) for task in [*rounds, *await _boss_round(world)]]

        assert crown == INSTRUCT_ROUND_THREE_LAYOUT and len(crown) == t_cst.CROWN_TASKS
        assert _attached_round(world, SeedRole.TEXT_R3).endswith("_3")
        # the boss round draws its GRPO task from the capped pool, and both players train it there
        grpo_pool = next(models for task_type, models in world.drawn if task_type == TaskType.GRPOTASK)
        assert grpo_pool == ("pool", None, t_cst.PREFERENCE_TASK_MAX_SIZE_B)
        assert world.grpo_calls == []

    async def test_the_boss_round_follows_what_round_three_played_not_the_plan(self, world, monkeypatch):
        await world.create_seeds()
        rounds = await _play_rounds(world)  # round 3 played the classification task

        plan = (*t_cst.TEXT_ROUND_PLAN[:2], TextRoundSpec(round_number=3, seed_role=SeedRole.TEXT_R3, advance=1))
        monkeypatch.setattr(t_cst, "TEXT_ROUND_PLAN", plan)
        boss_round = await _boss_round(world)

        assert [_kind(world, task) for task in [*rounds, *boss_round]] == PLANNED_LAYOUT

    async def test_a_restarted_round_three_keeps_the_task_it_holds(self, world):
        await world.create_seeds()
        first = await task_creator.create_text_tournament_tasks(world.round_of(3), TID, world.env.config)

        again = await task_creator.create_text_tournament_tasks(world.round_of(3), TID, world.env.config)

        assert again == first and len(world.registry) == 1 and len(world.classification_calls) == 1
        assert _attached_round(world, SeedRole.TEXT_R3) is None


PINNED_BOSS = TrainingRepoInfo("https://github.com/boss/repo", "b055c0de", None, None)


class TestTheBossTrainsWithTheRound:
    """The boss on round 3's GRPO task: assigned by the round, trained with its pinned repo, scored like the miners."""

    @pytest.fixture
    def assignment(self, monkeypatch):
        """The node-assignment fakes of tournament_manager: the round holds the one task in `state.task`."""
        state = SimpleNamespace(assigned={}, expected={}, task=None, seeded=True)

        async def round_tasks(round_id, _db):
            group_id = f"{round_id}_group_001"
            return [TournamentTask(tournament_id=TID, round_id=round_id, task_id=state.task.task_id, group_id=group_id)]

        async def assigned_nodes(task_id, _db):
            return [SimpleNamespace(hotkey=hotkey) for hotkey in state.assigned.get(str(task_id), [])]

        async def assign(task_id, node, _db):
            state.assigned.setdefault(str(task_id), []).append(node.hotkey)

        async def expect(task_id, node, _db, name):
            state.expected[node.hotkey] = name

        monkeypatch.setattr(tm, "get_tournament_tasks", round_tasks)
        monkeypatch.setattr(tm.task_sql, "get_nodes_assigned_to_task", assigned_nodes)
        monkeypatch.setattr(tm.task_sql, "get_task", AsyncMock(side_effect=lambda *_: state.task))
        monkeypatch.setattr(tm.task_sql, "assign_node_to_task", assign)
        monkeypatch.setattr(tm.task_sql, "set_expected_repo_name", expect)
        monkeypatch.setattr(tm, "get_node_by_hotkey", AsyncMock(side_effect=lambda hotkey, _db: SimpleNamespace(hotkey=hotkey)))
        monkeypatch.setattr(tm, "is_planned_image_tournament", AsyncMock(return_value=False))
        monkeypatch.setattr(tm.seeds_sql, "is_seeded_text_tournament", AsyncMock(side_effect=lambda *_: state.seeded))
        return state

    async def test_the_boss_is_assigned_to_the_rounds_grpo_task_without_being_a_group_member(self, world, assignment):
        assignment.task = _grpo()
        round_three = world.round_of(3)
        assert BOSS not in round_three.groups[0].member_ids

        await tm.assign_nodes_to_tournament_tasks(TID, round_three, None)
        await tm.assign_nodes_to_tournament_tasks(TID, round_three, None)  # a second pass assigns nobody twice

        task_id = str(assignment.task.task_id)
        assert assignment.assigned[task_id] == [*MINERS[:4], BOSS]
        assert assignment.expected[BOSS] == f"tournament-{TID}-{task_id}-{BOSS[:8]}"

    async def test_the_boss_is_not_added_to_an_instruct_round_task_or_outside_a_seeded_text_tournament(self, world, assignment):
        assignment.task = SimpleNamespace(task_id=uuid4(), task_type=TaskType.INSTRUCTTEXTTASK, training_start_point=None)
        await tm.assign_nodes_to_tournament_tasks(TID, world.round_of(1), None)
        assert BOSS not in assignment.assigned[str(assignment.task.task_id)]  # a seed's boss entry is its upfront run

        assignment.task, assignment.seeded = _grpo(), False
        await tm.assign_nodes_to_tournament_tasks(TID, world.round_of(3), None)
        assert BOSS not in assignment.assigned[str(assignment.task.task_id)]

    async def test_the_boss_gets_its_training_row_with_its_pinned_repo(self, monkeypatch):
        task = _grpo(status=TaskStatus.LOOKING_FOR_NODES.value)
        rows: list = []

        async def repo_of(hotkey, tournament_id, _db):
            assert tournament_id == TID
            return PINNED_BOSS if hotkey == BOSS else TrainingRepoInfo(f"https://github.com/{hotkey}/repo", "c0ffee", None, None)

        async def add_rows(assignments, _db):
            rows.extend(assignments)

        nodes = [SimpleNamespace(hotkey=hotkey) for hotkey in (*MINERS[:4], BOSS)]
        monkeypatch.setattr(orchestrator.seeds_sql, "is_unattached_quant_seed", AsyncMock(return_value=False))
        monkeypatch.setattr(orchestrator.task_sql, "get_nodes_assigned_to_task", AsyncMock(return_value=nodes))
        monkeypatch.setattr(orchestrator.task_sql, "update_task", AsyncMock())
        monkeypatch.setattr(orchestrator.tournament_sql, "get_tournament_id_by_task_id", AsyncMock(return_value=TID))
        monkeypatch.setattr(orchestrator.tournament_sql, "get_tournament_training_repo_and_commit", repo_of)
        monkeypatch.setattr(orchestrator.tournament_sql, "add_tournament_task_hotkey_pairs_for_training", add_rows)

        await orchestrator._process_tasks_for_training([task], SimpleNamespace(psql_db=None), priority=2)

        assert [row.hotkey for row in rows] == [*MINERS[:4], BOSS]  # one pass: the boss trains in the round's window
        boss_row = rows[-1]
        assert (boss_row.training_repo, boss_row.training_commit_hash) == PINNED_BOSS[:2]
        assert boss_row.task_id == str(task.task_id) and boss_row.priority == 2
        assert task.status == TaskStatus.TRAINING

    async def test_the_per_prompt_vectors_are_stored_and_the_head_to_head_pairs(self, cluster, monkeypatch):  # noqa: F811
        grpo, instruct = _grpo(), uuid4()
        assert is_absolutely_scored_grpo(grpo)
        connection = await cluster.connect()
        stored: dict[str, StoredLosses] = {}

        async def keep(task_id, hotkey, test_loss, synth_loss, psql_db, per_example_losses=None, eval_set_fingerprint=None, **_):
            if per_example_losses is not None:
                stored[hotkey] = StoredLosses(losses=list(per_example_losses), fingerprint=eval_set_fingerprint)

        monkeypatch.setattr(scoring_tasks, "set_task_node_losses", keep)
        rng = np.random.default_rng(7)
        results = [
            MinerResultsText(
                hotkey=hotkey,
                test_loss=float(scores.mean()),
                synth_loss=float(scores.mean()),
                is_finetune=True,
                task_type=TaskType.GRPOTASK,
                per_example_losses=list(1.0 - scores),
                eval_set_fingerprint="affine-build-fingerprint",
            )
            for hotkey, scores in ((BOSS, rng.uniform(0.2, 0.4, PROMPTS)), (MINERS[0], rng.uniform(0.5, 0.7, PROMPTS)))
        ]
        try:
            await connection.execute(_GATE_SCHEMA)
            await connection.execute("INSERT INTO tournaments VALUES ('t', 'text')")
            await connection.execute("INSERT INTO tournament_rounds VALUES ('r3', 't', 'group', FALSE)")
            await connection.execute(
                "INSERT INTO tasks VALUES ($1, $2), ($3, $4)",
                grpo.task_id, TaskType.GRPOTASK.value, instruct, TaskType.INSTRUCTTEXTTASK.value,
            )  # fmt: skip
            await connection.execute("INSERT INTO tournament_tasks VALUES ($1, 'r3'), ($2, 'r3')", grpo.task_id, instruct)
            db = _Db(connection)

            # No seed row, no boss round, no knockout: the round's GRPO task still counts, another group task the boss does
            # not train does not.
            assert await tournament_performance.is_paired_comparison_task(grpo.task_id, db) is True
            assert await tournament_performance.is_paired_comparison_task(instruct, db) is False
            assert await tournament_performance.is_paired_comparison_task(uuid4(), db) is False  # an organic GRPO task

            await scoring_tasks._persist_raw_task_results(grpo, results, db)
        finally:
            await connection.close()

        assert set(stored) == {BOSS, MINERS[0]} and all(len(row.losses) == PROMPTS for row in stored.values())
        reads = TaskReads(results=results, statuses={}, losses=stored, eval_gpus={}, references={})
        head_to_head = await round_results.text_task_head_to_head(grpo.task_id, "round 3", grpo, MINERS[0], None, reads)

        assert head_to_head.paired is not None and head_to_head.paired.n_examples == PROMPTS
        assert head_to_head.paired.unit == "pass_rate" and head_to_head.outcome == HeadToHeadOutcome.WIN
        assert head_to_head.boss_score is not None and head_to_head.challenger_score is not None


_GATE_SCHEMA = """
DROP TABLE IF EXISTS tournaments, tournament_rounds, tournament_tasks, tournament_seed_tasks, tasks, task_nodes;
CREATE TABLE tournaments (tournament_id text PRIMARY KEY, tournament_type text);
CREATE TABLE tournament_rounds (round_id text PRIMARY KEY, tournament_id text, round_type text, is_final_round boolean);
CREATE TABLE tasks (task_id uuid PRIMARY KEY, task_type text);
CREATE TABLE tournament_tasks (task_id uuid, round_id text);
CREATE TABLE tournament_seed_tasks (task_id uuid, role text);
CREATE TABLE task_nodes (task_id uuid, hotkey text);
"""
