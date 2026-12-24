"""Side tournament boss, final and verdict (validator/side_tournament/final.py) and the final's GPU tier.

- The boss is the text champion's script entered under EMISSION_BURN_HOTKEY and starts from the base model.
- The verdict: the best finalist that beats the boss on the question set and passes every gate wins; one that beats the
  boss but fails a gate does not; a tie, or a boss that is better, leaves the boss holding.
- run_final_step advances one step per call and a recorded verdict is final (a second call changes nothing).
- Only the final task (the Affine GRPO task on OWN_PREVIOUS_ROUND for 4 h) gets 8xH100; a 2 h round task keeps 2xH100.
- The verdict text lists lower bounds and gates, never a point estimate.
"""

import random
import sys
import uuid
from types import ModuleType
from types import SimpleNamespace

import pytest

from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskType
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.side_tournament import final
from validator.tournament import gpu_requirements
from validator.tournament.constants import AFFINE_GRPO_MODEL_ID
from validator.tournament.models import GpuRequirement
from validator.tournament.models import TournamentParticipant


TID = "tourn_side_20261224"
A, B = "5Aaaaaaaaaaaaaaaa", "5Bbbbbbbbbbbbbbbb"
TASK_ID = str(uuid.uuid4())
N = 400
POINT = 0.123456


def _vec(rate: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [1.0 if rng.random() < rate else 0.0 for _ in range(N)]


class World:
    """In-memory stand-ins for every database and eval call run_final_step makes."""

    def __init__(self, vectors: dict[str, list[float]], gates: dict[str, bool]):
        self.vectors = vectors
        self.gates = gates
        self.gate_calls: list[str] = []
        self.created = 0
        self.participants: dict = {}
        self.task_created = False
        self.statuses: dict[str, str] = {}
        self.evals: dict[str, list[float]] = {}
        self.candidates: dict[str, dict] = {}
        self.verdict: dict | None = None
        self.payout: dict | None = None
        self.evaluated: list[str] = []
        self.ledgers: list[tuple] = []

    def install(self, monkeypatch):
        db = SimpleNamespace()
        ids = [f"q{i}" for i in range(N)]
        world = self

        async def get_verdict(tid, _):
            return world.verdict

        async def get_participant(tid, hotkey, _):
            return world.participants.get(hotkey)

        async def add_participants(rows, _):
            for row in rows:
                world.participants[row.hotkey] = row

        async def base_contestant(_db, _type, _config):
            return TournamentParticipant(tournament_id="", hotkey=EMISSION_BURN_HOTKEY, training_repo="champ/repo")

        async def tournament_tasks(round_id, _):
            return [SimpleNamespace(task_id=TASK_ID)] if world.task_created else []

        async def create_task(tid, number, hotkeys, config, hours, fresh_start_hotkeys):
            world.created += 1
            world.task_created = True
            world.create_args = (number, list(hotkeys), hours, fresh_start_hotkeys)
            world.statuses = {}

        async def nodes(task_id, _):
            return [SimpleNamespace(hotkey=h) for h in (A, B, EMISSION_BURN_HOTKEY)]

        async def statuses(task_id, _):
            return dict(world.statuses)

        async def get_evals(tid, number, _):
            return [{"hotkey": h} for h in world.evals]

        async def get_task(task_id, _):
            return SimpleNamespace(test_data="https://x/test.json")

        async def fetch(url):
            return [{"id": q} for q in ids]

        async def pool(tid, _, split=None):
            return [{"question_id": q} for q in ids]

        async def eval_sets(tid, number, _):
            return [{"question_ids": ids}]

        async def run_eval(task, repo, plan, records, seed_key, ledger=None):
            world.ledgers.append((ledger.tournament_id, ledger.round_number, ledger.hotkey))
            hotkey = next(h for h in world.vectors if repo.endswith(h[:8]))
            world.evaluated.append(hotkey)
            return hotkey

        async def store_eval(tid, number, hotkey, combined, _):
            world.evals[hotkey] = world.vectors[hotkey]

        async def repo_name(task_id, hotkey, _):
            return f"tournament-{TID}-{task_id}-{hotkey[:8]}"

        async def round_vectors(tid, number, _):
            return dict(world.evals)

        async def get_candidates(tid, _):
            return sorted(world.candidates.values(), key=lambda c: -c["lower_bound"])

        async def insert_candidates(tid, rows, _):
            for row in rows:
                world.candidates.setdefault(row["hotkey"], {**row, "gates_passed": None, "gates": None})

        async def update_gates(tid, hotkey, passed, gates, _):
            world.candidates[hotkey].update(gates_passed=passed, gates=gates)

        async def record(tid, winner, text, amount, _):
            if world.verdict:
                return False
            world.verdict = dict(winner_hotkey=winner, verdict_text=text)
            if winner:
                world.payout = dict(hotkey=winner, amount=amount)
            return True

        side = final.side_sql
        monkeypatch.setattr(side, "get_side_final_verdict", get_verdict)
        monkeypatch.setattr(side, "get_side_evals", get_evals)
        monkeypatch.setattr(side, "get_side_pool", pool)
        monkeypatch.setattr(side, "get_side_eval_sets", eval_sets)
        monkeypatch.setattr(side, "get_side_final_candidates", get_candidates)
        monkeypatch.setattr(side, "insert_side_final_candidates", insert_candidates)
        monkeypatch.setattr(side, "update_side_final_gates", update_gates)
        monkeypatch.setattr(side, "record_side_final_verdict", record)
        monkeypatch.setattr(final.tournament_sql, "get_tournament_participant", get_participant)
        monkeypatch.setattr(final.tournament_sql, "add_tournament_participants", add_participants)
        monkeypatch.setattr(final.tournament_sql, "get_tournament_tasks", tournament_tasks)
        monkeypatch.setattr(final.tournament_sql, "get_training_status_for_task", statuses)
        monkeypatch.setattr(final, "get_base_contestant", base_contestant)
        monkeypatch.setattr(final.rounds, "create_side_round_task", create_task)
        monkeypatch.setattr(final.task_sql, "get_nodes_assigned_to_task", nodes)
        monkeypatch.setattr(final.task_sql, "get_task", get_task)
        monkeypatch.setattr(final.task_sql, "get_expected_repo_name", repo_name)
        monkeypatch.setattr(final.sharded_eval, "fetch_test_records", fetch)
        monkeypatch.setattr(final.sharded_eval, "record_question_id", lambda record: record["id"])
        monkeypatch.setattr(final.sharded_eval, "run_sharded_grpo_eval", run_eval)
        monkeypatch.setattr(
            final.sharded_eval,
            "ShardLedger",
            lambda tid, number, hotkey, db: SimpleNamespace(tournament_id=tid, round_number=number, hotkey=hotkey),
            raising=False,
        )
        monkeypatch.setattr(final.sharded_eval, "store_sharded_eval", store_eval)
        monkeypatch.setattr(final.evals, "get_round_vectors", round_vectors)

        async def run_gates(challenger_repo, boss_repo, config):
            hotkey = next(h for h in world.gates if challenger_repo.endswith(h[:8]))
            world.gate_calls.append(hotkey)
            ok = world.gates[hotkey]
            return SimpleNamespace(
                passed=ok,
                per_benchmark={"ifeval": {"lower_bound": -0.01, "margin": 0.02, "passed": ok, "mean": POINT}},
            )

        module = ModuleType("ops.tools.benchmarks.gates")
        module.run_benchmark_gates = run_gates
        for name in ("ops", "ops.tools", "ops.tools.benchmarks"):
            monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or ModuleType(name))
        monkeypatch.setitem(sys.modules, "ops.tools.benchmarks.gates", module)
        return SimpleNamespace(psql_db=db)

    def settle(self, **status):
        self.statuses = {h: status.get(h, "success") for h in (A, B, EMISSION_BURN_HOTKEY)}


async def _drive(world: World, config, calls: int = 12) -> list[bool]:
    results = []
    for _ in range(calls):
        results.append(await final.run_final_step(TID, [A, B], config))
        if results[-1]:
            break
        if world.task_created and not world.statuses:
            world.settle()
    return results


def _world(rates: dict[str, float], gates: dict[str, bool]) -> World:
    vectors = {A: _vec(rates[A], 1), B: _vec(rates[B], 2), EMISSION_BURN_HOTKEY: _vec(rates[EMISSION_BURN_HOTKEY], 3)}
    return World(vectors, gates)


@pytest.mark.asyncio
async def test_challenger_beating_the_boss_and_the_gates_wins_with_a_payout(monkeypatch):
    world = _world({A: 0.9, B: 0.5, EMISSION_BURN_HOTKEY: 0.5}, {A: True, B: True})
    config = world.install(monkeypatch)
    results = await _drive(world, config)
    assert results[-1] is True
    assert world.verdict["winner_hotkey"] == A
    assert world.payout == {"hotkey": A, "amount": final.PRIZE}
    assert world.gate_calls == [A]  # the best one passed: no other gate run is spent


@pytest.mark.asyncio
async def test_boss_boots_from_the_base_model_on_the_final_task_and_runs_the_champions_script(monkeypatch):
    world = _world({A: 0.9, B: 0.5, EMISSION_BURN_HOTKEY: 0.5}, {A: True, B: True})
    config = world.install(monkeypatch)
    assert await final.run_final_step(TID, [A, B], config) is False
    number, hotkeys, hours, fresh = world.create_args
    assert (number, hours, fresh) == (4, 4.0, frozenset({EMISSION_BURN_HOTKEY}))
    assert hotkeys == [A, B, EMISSION_BURN_HOTKEY]
    assert world.participants[EMISSION_BURN_HOTKEY].training_repo == "champ/repo"
    assert world.participants[EMISSION_BURN_HOTKEY].tournament_id == TID


@pytest.mark.asyncio
async def test_boss_holds_when_it_is_better(monkeypatch):
    world = _world({A: 0.3, B: 0.4, EMISSION_BURN_HOTKEY: 0.8}, {A: True, B: True})
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] is None
    assert world.payout is None
    assert world.gate_calls == []


@pytest.mark.asyncio
async def test_a_challenger_that_beats_the_boss_but_fails_a_gate_does_not_win(monkeypatch):
    world = _world({A: 0.9, B: 0.5, EMISSION_BURN_HOTKEY: 0.5}, {A: False, B: True})
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] is None
    assert world.payout is None
    assert "failed" in world.verdict["verdict_text"]


@pytest.mark.asyncio
async def test_the_next_finalist_wins_when_the_best_fails_a_gate(monkeypatch):
    world = _world({A: 0.95, B: 0.8, EMISSION_BURN_HOTKEY: 0.4}, {A: False, B: True})
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.gate_calls == [A, B]
    assert world.verdict["winner_hotkey"] == B


@pytest.mark.asyncio
async def test_a_tie_leaves_the_boss_holding(monkeypatch):
    world = _world({A: 0.5, B: 0.5, EMISSION_BURN_HOTKEY: 0.5}, {A: True, B: True})
    world.vectors[A] = list(world.vectors[EMISSION_BURN_HOTKEY])  # identical to the boss, question by question
    world.vectors[B] = list(world.vectors[EMISSION_BURN_HOTKEY])
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] is None
    assert world.gate_calls == []


@pytest.mark.asyncio
async def test_the_verdict_text_has_lower_bounds_and_gates_and_no_point_estimate(monkeypatch):
    world = _world({A: 0.9, B: 0.5, EMISSION_BURN_HOTKEY: 0.5}, {A: True, B: True})
    config = world.install(monkeypatch)
    await _drive(world, config)
    text = world.verdict["verdict_text"]
    assert "lower bound" in text and "ifeval" in text and "margin" in text
    assert str(POINT) not in text
    assert "mean" not in text


@pytest.mark.asyncio
async def test_each_call_is_one_step_and_a_recorded_verdict_is_final(monkeypatch):
    world = _world({A: 0.9, B: 0.5, EMISSION_BURN_HOTKEY: 0.5}, {A: True, B: True})
    config = world.install(monkeypatch)
    assert await final.run_final_step(TID, [A, B], config) is False  # creates the task
    assert await final.run_final_step(TID, [A, B], config) is False  # trains: nothing settled yet
    assert world.created == 1 and world.evaluated == []
    world.settle()
    assert await final.run_final_step(TID, [A, B], config) is False
    assert len(world.evaluated) == 1  # one model per call
    results = await _drive(world, config)
    assert results[-1] is True
    first = dict(world.verdict)
    gate_calls, created, evaluated = list(world.gate_calls), world.created, list(world.evaluated)
    assert await final.run_final_step(TID, [A, B], config) is True
    assert (world.verdict, world.gate_calls, world.created, world.evaluated) == (first, gate_calls, created, evaluated)
    assert sorted(world.ledgers) == sorted((TID, 4, h) for h in world.evaluated)  # one ledger per model, round 4
    assert len(set(world.evaluated)) == 3  # the boss and both finalists, each once


@pytest.mark.asyncio
async def test_a_boss_that_did_not_train_gives_no_verdict(monkeypatch):
    world = _world({A: 0.9, B: 0.5, EMISSION_BURN_HOTKEY: 0.5}, {A: True, B: True})
    config = world.install(monkeypatch)
    await final.run_final_step(TID, [A, B], config)
    world.settle(**{EMISSION_BURN_HOTKEY: "failure"})
    assert await final.run_final_step(TID, [A, B], config) is False
    assert world.verdict is None


def test_only_the_final_task_gets_eight_gpus():
    kwargs = dict(model_id=AFFINE_GRPO_MODEL_ID, training_start_point=TrainingStartPoint.OWN_PREVIOUS_ROUND)
    final_req = gpu_requirements.get_tournament_gpu_requirement(TaskType.GRPOTASK, 0, hours_to_complete=4.0, **kwargs)
    assert final_req == GpuRequirement.H100_8X
    round_req = gpu_requirements.get_tournament_gpu_requirement(TaskType.GRPOTASK, 0, hours_to_complete=2.0, **kwargs)
    assert round_req == GpuRequirement.H100_2X
    plain = gpu_requirements.get_tournament_gpu_requirement(
        TaskType.GRPOTASK, 0, model_id=AFFINE_GRPO_MODEL_ID, hours_to_complete=4.0
    )
    assert plain == GpuRequirement.H100_2X  # a 4 h Affine task that is not on OWN_PREVIOUS_ROUND keeps 2xH100
    no_hours = gpu_requirements.get_tournament_gpu_requirement(TaskType.GRPOTASK, 0, **kwargs)
    assert no_hours == GpuRequirement.H100_2X
