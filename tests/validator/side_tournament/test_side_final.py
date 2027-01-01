"""Side tournament boss, final and verdict (validator/side_tournament/final.py) and the final's GPU tier.

- The final is the cascade's code round: the challenger (round 2's winner of the cut) and the boss, both from the relay's
  start model, the challenger with its code-stage answers file.
- Week 1 (no previous champion): the boss is the text champion's script, a baseline only; the challenger wins whatever
  the final shows, is paid 1st (the runner-up 2nd) and becomes the champion.
- Week 2+: the boss is the previous champion's script at its commit; the challenger must beat it on the code set and
  pass the uplift gate (D6). If it does, it is 1st and the old boss's owner 2nd at the base share. If not, the boss holds:
  the boss's owner is 1st, the challenger 2nd with +5 points per task it won against the boss (rounds 1, 2 and the final,
  decision of 2027-01-01, the main tournaments' rule), out of 1st's share.
- The payout rows are shares of SIDE_PRIZE_SHARE (the Cascade pool, EMISSION_CASCADE_SHARE).
- run_final_step advances one step per call and a recorded verdict is final (a second call changes nothing).
- Only the final task (the Affine GRPO task on OWN_PREVIOUS_ROUND for 4 h) gets 8xH100; a 2 h round task keeps 2xH100.
- The verdict text lists lower bounds and uplifts, never a model's own score.
"""

import random
import uuid
from types import SimpleNamespace

import pytest

from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskType
from ops.tools.benchmarks.constants import BENCHMARK_ALLOWANCES
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.constants import EMISSION_CASCADE_SHARE
from validator.side_tournament import final
from validator.tournament import gpu_requirements
from validator.tournament.constants import AFFINE_GRPO_MODEL_ID
from validator.tournament.models import GpuRequirement
from validator.tournament.models import TournamentParticipant


TID = "tourn_side_20261231"
PREV_TID = "tourn_side_20261224"
A, B, C = "5Aaaaaaaaaaaaaaaa", "5Bbbbbbbbbbbbbbbb", "5Ccccccccccccccc"  # C: the previous champion
BOSS = EMISSION_BURN_HOTKEY
TASK_ID = str(uuid.uuid4())
N = 400
POINT = 0.123456
PREVIOUS = {"tournament_id": PREV_TID, "champion_hotkey": C, "champion_tournament_id": PREV_TID}
GOOD = {"tb2": 0.02, "lcb": 0.01, "maths": 0.03, "ifeval": 0.0}
TWO_REGRESS = {"tb2": 0.1, "lcb": -0.01, "maths": -0.01, "ifeval": 0.0}


def _vec(rate: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [1.0 if rng.random() < rate else 0.0 for _ in range(N)]


class World:
    """In-memory stand-ins for every database and eval call run_final_step makes."""

    def __init__(self, vectors: dict[str, list[float]], previous: dict | None, uplifts: dict[str, float] | None = None):
        self.vectors = vectors
        self.previous = previous
        self.uplifts = uplifts or GOOD
        self.gate_calls: list[tuple[str, str]] = []
        self.regression_calls: list[tuple[str, str]] = []
        self.regression_regress: dict[str, float] = {}  # benchmark -> drop of the challenger against the start model
        self.previous_candidates: list[dict] = [{"hotkey": C, "repo": "org/c-crowned-final", "lower_bound": 0.1}]
        self.created = 0
        self.participants: dict = {}
        self.task_created = False
        self.statuses: dict[str, str] = {}
        self.evals: dict[str, list[float]] = {}
        self.candidates: dict[str, dict] = {}
        self.verdict: dict | None = None
        self.payouts: list | None = None
        self.evaluated: list[str] = []
        self.ledgers: list[tuple] = []
        self.round_results: list[dict] = []
        self.pool_stages: list = []

    def install(self, monkeypatch):
        db = SimpleNamespace()
        ids = [f"q{i}" for i in range(N)]
        world = self

        async def get_verdict(tid, _):
            return world.verdict

        async def previous_champion(tid, _):
            return world.previous

        async def get_participant(tid, hotkey, _):
            if tid == PREV_TID and hotkey == C:
                return TournamentParticipant(
                    tournament_id=PREV_TID, hotkey=C, training_repo="c/script", training_commit_hash="abc123", github_token="t"
                )
            return world.participants.get(hotkey) if tid == TID else None

        async def add_participants(rows, _):
            for row in rows:
                world.participants[row.hotkey] = row

        async def base_contestant(_db, _type, _config):
            return TournamentParticipant(tournament_id="", hotkey=BOSS, training_repo="champ/repo")

        async def tournament_tasks(round_id, _):
            return [SimpleNamespace(task_id=TASK_ID)] if world.task_created else []

        async def create_task(tid, number, hotkeys, config, start_model_repo=None, hours=None, answers_urls=None):
            world.created += 1
            world.task_created = True
            world.create_args = (number, list(hotkeys), hours, start_model_repo, dict(answers_urls or {}))
            world.statuses = {}

        async def nodes(task_id, _):
            return [SimpleNamespace(hotkey=h) for h in world.create_args[1]]

        async def statuses(task_id, _):
            return dict(world.statuses)

        async def get_evals(tid, number, _):
            return [{"hotkey": h} for h in world.evals]

        async def get_task(task_id, _):
            return SimpleNamespace(test_data="https://x/test.json")

        async def fetch(url):
            return [{"id": q} for q in ids]

        async def pool(tid, _, split=None, stage=None):
            world.pool_stages.append((split, stage))
            return [{"question_id": q} for q in ids]

        async def round_results(tid, _):
            return list(world.round_results)

        async def eval_sets(tid, number, _):
            return [{"question_ids": ids}]

        async def run_eval(task, repo, plan, records, seed_key, ledger=None, eval_key=None):
            assert eval_key == final.SIDE_FINAL_ROUND_NUMBER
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
            if tid != TID:
                won = world.previous and tid == world.previous["champion_tournament_id"]
                return list(world.previous_candidates) if won else []
            return sorted(world.candidates.values(), key=lambda c: -c["lower_bound"])

        async def insert_candidates(tid, rows, _):
            for row in rows:
                world.candidates.setdefault(row["hotkey"], {**row, "gates_passed": None, "gates": None})

        async def update_gates(tid, hotkey, passed, gates, _):
            world.candidates[hotkey].update(gates_passed=passed, gates=gates)

        async def record(tid, winner, text, payouts, champion, champion_tid, week_one, _):
            if world.verdict:
                return False
            world.verdict = dict(
                winner_hotkey=winner,
                verdict_text=text,
                champion_hotkey=champion,
                champion_tournament_id=champion_tid,
                week_one=week_one,
            )
            world.payouts = list(payouts)
            return True

        async def scores(tid, challenger_repo, boss_repo, config):
            world.gate_calls.append((challenger_repo, boss_repo))
            return final.gates.GateRun(
                round_number=final.SIDE_FINAL_ROUND_NUMBER,
                benchmarks=list(world.uplifts),
                per_benchmark={name: {"challenger_mean": POINT + up, "boss_mean": POINT} for name, up in world.uplifts.items()},
                allowances={name: BENCHMARK_ALLOWANCES[name] for name in world.uplifts},
            )

        async def regression(tid, challenger_repo, start_repo, config):
            world.regression_calls.append((challenger_repo, start_repo))
            names = ["heldout:if", "maths"]
            return final.gates.GateRun(
                round_number=final.SIDE_FINAL_ROUND_NUMBER,
                benchmarks=names,
                per_benchmark={
                    name: {"challenger_mean": POINT - world.regression_regress.get(name, 0.0), "boss_mean": POINT}
                    for name in names
                },
                allowances={name: 0.02 for name in names},
            )

        side = final.side_sql
        monkeypatch.setattr(side, "get_side_final_verdict", get_verdict)
        monkeypatch.setattr(side, "get_previous_side_champion", previous_champion)
        monkeypatch.setattr(side, "get_side_evals", get_evals)
        monkeypatch.setattr(side, "get_side_pool", pool)
        monkeypatch.setattr(side, "get_side_round_results", round_results)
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
        monkeypatch.setattr(final, "_benchmark_scores", scores)
        monkeypatch.setattr(final, "_regression_scores", regression)
        monkeypatch.setattr(final.rounds, "create_side_round_task", create_task)
        monkeypatch.setattr(final.task_sql, "get_nodes_assigned_to_task", nodes)
        monkeypatch.setattr(final.task_sql, "get_task", get_task)
        monkeypatch.setattr(final.task_sql, "get_expected_repo_name", repo_name)
        monkeypatch.setattr(final.sharded_eval, "fetch_test_records", fetch)
        monkeypatch.setattr(final.sharded_eval, "record_question_id", lambda record, eval_key=None: record["id"])
        monkeypatch.setattr(final.sharded_eval, "run_sharded_grpo_eval", run_eval)
        monkeypatch.setattr(
            final.sharded_eval,
            "ShardLedger",
            lambda tid, number, hotkey, db: SimpleNamespace(tournament_id=tid, round_number=number, hotkey=hotkey),
            raising=False,
        )
        monkeypatch.setattr(final.sharded_eval, "store_sharded_eval", store_eval)
        monkeypatch.setattr(final.evals, "get_round_vectors", round_vectors)
        return SimpleNamespace(psql_db=db)

    def settle(self, **status):
        self.statuses = {h: status.get(h, "success") for h in self.create_args[1]}


START = "gradients-io-tournaments/r2-winner"
URLS = {A: "https://s3/side/t/code/a/cleaned.json", B: "https://s3/side/t/code/b/cleaned.json"}


async def _step(config, finalists=(A, B)):
    return await final.run_final_step(TID, list(finalists), config, start_model_repo=START, answers_urls=URLS)


def _h2h(**wins):
    """Round results whose boss_head_to_heads record A's win or loss in rounds 1 and 2."""
    return [
        {"round_number": n, "boss_head_to_heads": {A: {"beats_boss": won}, B: {"beats_boss": True}}}
        for n, won in ((1, wins.get("r1", False)), (2, wins.get("r2", False)))
    ]


async def _drive(world: World, config, calls: int = 12) -> list[bool]:
    results = []
    for _ in range(calls):
        results.append(await _step(config))
        if results[-1]:
            break
        if world.task_created and not world.statuses:
            world.settle()
    return results


def test_challenger_head_to_heads_count_only_its_own_rounds():
    import asyncio

    async def results(tid, db):
        return _h2h(r1=True) + [{"round_number": 4, "boss_head_to_heads": {A: {"beats_boss": True}}}]

    side = final.side_sql
    original = side.get_side_round_results
    side.get_side_round_results = results
    try:
        out = asyncio.run(final.challenger_head_to_heads(TID, A, False, SimpleNamespace(psql_db=None)))
    finally:
        side.get_side_round_results = original
    assert out == {1: True, 2: False, 4: False}  # the final's own comparison decides round 4


def _world(rates: dict[str, float], previous: dict | None = PREVIOUS, uplifts: dict | None = None) -> World:
    vectors = {A: _vec(rates[A], 1), BOSS: _vec(rates[BOSS], 3)}
    return World(vectors, previous, uplifts)


FIRST, SECOND = EMISSION_CASCADE_SHARE * 0.95, EMISSION_CASCADE_SHARE * 0.05


@pytest.mark.parametrize(
    "week_one,won,wins,expected",
    [
        (True, False, 0, [(1, A, 0.95), (2, B, 0.05)]),  # week 1: the challenger 1st, the runner-up 2nd, no bonus
        (True, False, 3, [(1, A, 0.95), (2, B, 0.05)]),  # the bonus is for a 2nd-placed challenger only
        (False, True, 2, [(1, A, 0.95), (2, C, 0.05)]),  # crown taken: the old boss's owner 2nd at the base share
        (False, False, 0, [(1, C, 0.95), (2, A, 0.05)]),  # boss holds, no task won against it
        (False, False, 1, [(1, C, 0.90), (2, A, 0.10)]),  # +5 points per task won, out of 1st's share
        (False, False, 2, [(1, C, 0.85), (2, A, 0.15)]),
        (False, False, 3, [(1, C, 0.80), (2, A, 0.20)]),  # rounds 1, 2 and the final: at most 20%
        (False, False, 7, [(1, C, 0.80), (2, A, 0.20)]),  # capped at the tasks that count
    ],
)
def test_place_payouts_follow_the_main_tournaments_bonus_table(week_one, won, wins, expected):
    assert final.SIDE_PRIZE_SHARE == pytest.approx(0.20)
    rows = final.place_payouts(A, B, week_one, won, None if week_one else C, challenger_boss_wins=wins)
    assert [(p, h) for p, h, _ in rows] == [(p, h) for p, h, _ in expected]
    assert [amount for _, _, amount in rows] == pytest.approx([final.SIDE_PRIZE_SHARE * share for _, _, share in expected])
    assert sum(amount for _, _, amount in rows) == pytest.approx(final.SIDE_PRIZE_SHARE)


def test_an_unfilled_place_is_not_paid():
    assert [(p, h) for p, h, _ in final.place_payouts(A, None, True, False, None)] == [(1, A)]
    assert final.SIDE_BONUS_ROUND_NUMBERS == (1, 2, 4) and final.SIDE_SECOND_PLACE_MAX_SHARE == pytest.approx(0.20)


@pytest.mark.asyncio
async def test_week_two_challenger_beating_the_boss_and_the_gate_wins(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5})
    config = world.install(monkeypatch)
    results = await _drive(world, config)
    assert results[-1] is True
    assert world.verdict["winner_hotkey"] == A and world.verdict["week_one"] is False
    assert (world.verdict["champion_hotkey"], world.verdict["champion_tournament_id"]) == (A, TID)
    assert world.payouts == [(1, A, pytest.approx(FIRST)), (2, C, pytest.approx(SECOND))]  # the old boss's owner 2nd
    assert len(world.gate_calls) == 1
    # the regression checks against the final's start model, then the boss benchmarks against the champion's crowned
    # model (its stored first scores), not the boss retrained this week
    assert world.regression_calls == [(f"gradients-io-tournaments/tournament-{TID}-{TASK_ID}-{A[:8]}", START)]
    assert world.gate_calls == [(world.regression_calls[0][0], "org/c-crowned-final")]
    assert world.candidates[A]["gates"]["regression"]["passed"] is True


@pytest.mark.asyncio
async def test_week_two_challenger_that_regresses_against_the_start_model_does_not_win(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5})
    world.regression_regress = {"maths": 0.2}
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] is None and world.verdict["champion_hotkey"] == C
    assert world.gate_calls == []  # the boss benchmarks never run after a failed regression check
    gates_row = world.candidates[A]["gates"]
    assert gates_row["passed"] is False and gates_row["regression"]["regressed"] == ["maths"]
    assert "regression check" in world.verdict["verdict_text"]


@pytest.mark.asyncio
async def test_the_boss_reference_falls_back_to_this_weeks_boss_without_a_crowned_model(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5})
    world.previous_candidates = []  # e.g. a week-1 champion whose baseline boss did not train: no candidate row
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.gate_calls[0][1] == f"gradients-io-tournaments/tournament-{TID}-{TASK_ID}-{BOSS[:8]}"


@pytest.mark.asyncio
async def test_week_two_boss_is_the_previous_champions_script_and_only_the_winner_plays(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5})
    config = world.install(monkeypatch)
    assert await _step(config) is False
    number, hotkeys, hours, start, answers = world.create_args
    assert (number, hours, start) == (4, 4.0, START)  # the boss and the challenger both from the relay's start model
    assert hotkeys == [A, BOSS]  # the runner-up does not play the final
    assert answers == {A: URLS[A]}  # only the challenger's code answers; the boss has none
    boss = world.participants[BOSS]
    assert (boss.training_repo, boss.training_commit_hash, boss.github_token, boss.tournament_id) == (
        "c/script",
        "abc123",
        "t",
        TID,
    )


@pytest.mark.asyncio
async def test_week_two_boss_holds_when_it_is_better_and_its_owner_is_paid_first(monkeypatch):
    world = _world({A: 0.3, BOSS: 0.8})
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] is None
    assert (world.verdict["champion_hotkey"], world.verdict["champion_tournament_id"]) == (C, PREV_TID)
    assert [(p, h) for p, h, _ in world.payouts] == [(1, C), (2, A)]  # boss owner 1st, the challenger 2nd
    assert [amount for _, _, amount in world.payouts] == pytest.approx([FIRST, SECOND])  # no task won against the boss
    assert world.gate_calls == []


@pytest.mark.asyncio
async def test_a_holding_boss_pays_the_challenger_a_bonus_per_round_it_won_against_the_boss(monkeypatch):
    world = _world({A: 0.3, BOSS: 0.8})
    world.round_results = _h2h(r1=True, r2=True)  # A beat the boss in rounds 1 and 2, lost the final
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    share = final.SIDE_PRIZE_SHARE
    assert world.payouts == [(1, C, pytest.approx(share * 0.85)), (2, A, pytest.approx(share * 0.15))]
    text = world.verdict["verdict_text"]
    assert "round 1 won" in text and "round 2 won" in text and "final not won" in text
    assert ("final", "code") in world.pool_stages  # the final is evaluated on the code pool's final split


@pytest.mark.asyncio
async def test_week_two_challenger_that_fails_the_uplift_gate_does_not_win(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5}, uplifts=TWO_REGRESS)
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] is None and world.verdict["champion_hotkey"] == C
    assert "2 benchmarks regress" in world.verdict["verdict_text"]
    assert world.candidates[A]["gates_passed"] is False
    assert world.candidates[A]["gates"]["regressed"] == ["lcb", "maths"]


@pytest.mark.asyncio
async def test_week_two_gate_that_cannot_run_is_retried_not_a_verdict(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5})
    config = world.install(monkeypatch)

    async def not_built(*_):
        raise NotImplementedError("pod")

    monkeypatch.setattr(final, "_benchmark_scores", not_built)
    results = await _drive(world, config)
    assert results[-1] is False and world.verdict is None and world.candidates[A]["gates_passed"] is None


@pytest.mark.asyncio
async def test_week_two_gates_still_running_hold_the_final(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5})
    config = world.install(monkeypatch)

    async def running(*_):
        world.gate_calls.append("running")

    monkeypatch.setattr(final, "_benchmark_scores", running)
    results = await _drive(world, config)
    assert results[-1] is False and world.verdict is None and world.candidates[A]["gates_passed"] is None
    assert world.gate_calls  # asked again every step, never a verdict while pending


@pytest.mark.asyncio
async def test_the_final_gates_are_the_gates_module_challenger_against_the_boss(monkeypatch):
    calls = []

    async def run_round_gates(tid, round_number, start_repo, candidate_repo, config, benchmarks=None):
        calls.append((tid, round_number, start_repo, candidate_repo, benchmarks))
        if benchmarks is None:  # the regression pass: passes
            return final.gates.GateRun(
                round_number=round_number,
                benchmarks=["heldout:if", "maths"],
                per_benchmark={n: {"challenger_mean": 0.5, "boss_mean": 0.5} for n in ("heldout:if", "maths")},
                allowances={"heldout:if": 0.02, "maths": 0.02},
            )
        return None

    monkeypatch.setattr(final.gates, "run_round_gates", run_round_gates)
    assert await final._benchmark_scores(TID, "challenger", "boss", SimpleNamespace()) is None
    assert await final._run_gates(TID, "challenger", "start", "boss", SimpleNamespace()) is None
    boss = (TID, final.SIDE_FINAL_ROUND_NUMBER, "boss", "challenger", ("ifeval", "mmlu_pro", "lcb"))
    assert calls == [boss, (TID, final.SIDE_FINAL_ROUND_NUMBER, "start", "challenger", None), boss]


@pytest.mark.asyncio
async def test_the_final_gate_fails_closed_on_a_benchmark_without_an_allowance(monkeypatch):
    async def scores(*_):
        return final.gates.GateRun(
            round_number=final.SIDE_FINAL_ROUND_NUMBER,
            benchmarks=["maths", "mmlu_pro"],
            per_benchmark={name: {"challenger_mean": 0.6, "boss_mean": 0.5} for name in ("maths", "mmlu_pro")},
            allowances={"maths": 0.02, "mmlu_pro": None},
        )

    async def no_regression(*_):
        return final.gates.GateRun(
            round_number=final.SIDE_FINAL_ROUND_NUMBER,
            benchmarks=["maths"],
            per_benchmark={"maths": {"challenger_mean": 0.5, "boss_mean": 0.5}},
            allowances={"maths": 0.02},
        )

    monkeypatch.setattr(final, "_benchmark_scores", scores)
    monkeypatch.setattr(final, "_regression_scores", no_regression)
    passed, view = await final._run_gates(TID, "challenger", "start", "boss", SimpleNamespace())
    assert passed is False and view["reason"] == "mmlu_pro has no allowance"


@pytest.mark.asyncio
async def test_week_two_a_tie_leaves_the_boss_holding(monkeypatch):
    world = _world({A: 0.5, BOSS: 0.5})
    world.vectors[A] = list(world.vectors[BOSS])  # identical to the boss, question by question
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] is None
    assert world.gate_calls == []


@pytest.mark.asyncio
async def test_week_two_challenger_whose_final_training_failed_leaves_the_boss_holding(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5})
    config = world.install(monkeypatch)
    await _step(config)
    world.settle(**{A: "failure"})
    assert await _step(config) is True
    assert world.verdict["winner_hotkey"] is None and [h for _, h, _ in world.payouts] == [C, A]
    assert world.evaluated == []


@pytest.mark.asyncio
async def test_week_two_boss_that_did_not_train_gives_no_verdict(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5})
    config = world.install(monkeypatch)
    await _step(config)
    world.settle(**{BOSS: "failure"})
    assert await _step(config) is False
    assert world.verdict is None


@pytest.mark.asyncio
async def test_week_one_boss_is_a_baseline_and_the_round_three_winner_wins_even_when_worse(monkeypatch):
    world = _world({A: 0.3, BOSS: 0.8}, previous=None)
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.participants[BOSS].training_repo == "champ/repo"  # the text champion's script
    assert world.verdict["week_one"] is True and world.verdict["winner_hotkey"] == A
    assert (world.verdict["champion_hotkey"], world.verdict["champion_tournament_id"]) == (A, TID)
    assert [(p, h) for p, h, _ in world.payouts] == [(1, A), (2, B)]
    assert world.gate_calls == []  # no gate in week 1
    assert not world.candidates[A]["beats_boss"]  # the baseline is still recorded
    assert sorted(world.evaluated) == sorted([A, BOSS])
    assert "Week 1" in world.verdict["verdict_text"]


@pytest.mark.asyncio
async def test_week_one_a_baseline_boss_that_did_not_train_does_not_block_the_verdict(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5}, previous=None)
    config = world.install(monkeypatch)
    await _step(config)
    world.settle(**{BOSS: "failure"})
    assert await _step(config) is True
    assert world.verdict["winner_hotkey"] == A and world.evaluated == []


@pytest.mark.asyncio
async def test_the_verdict_text_has_lower_bounds_and_uplifts_and_no_point_estimate(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5})
    config = world.install(monkeypatch)
    await _drive(world, config)
    text = world.verdict["verdict_text"]
    assert "lower bound" in text and "ifeval" in text and "allowance" in text and "average uplift" in text
    assert str(POINT) not in text
    assert "mean" not in text


@pytest.mark.asyncio
async def test_each_call_is_one_step_and_a_recorded_verdict_is_final(monkeypatch):
    world = _world({A: 0.9, BOSS: 0.5})
    config = world.install(monkeypatch)
    assert await _step(config) is False  # creates the task
    assert await _step(config) is False  # trains: nothing settled yet
    assert world.created == 1 and world.evaluated == []
    world.settle()
    assert await _step(config) is False
    assert len(world.evaluated) == 1  # one model per call
    results = await _drive(world, config)
    assert results[-1] is True
    first = dict(world.verdict)
    gate_calls, created, evaluated = list(world.gate_calls), world.created, list(world.evaluated)
    assert await _step(config) is True
    assert (world.verdict, world.gate_calls, world.created, world.evaluated) == (first, gate_calls, created, evaluated)
    assert sorted(world.ledgers) == sorted((TID, 4, h) for h in world.evaluated)  # one ledger per model, round 4
    assert sorted(world.evaluated) == sorted([A, BOSS])  # the boss and the challenger, each once


@pytest.mark.asyncio
@pytest.mark.parametrize("previous,expected", [(None, [(1, A)]), (PREVIOUS, [(1, A), (2, C)])])
async def test_a_single_finalist_that_wins_leaves_2nd_to_the_old_boss_only(monkeypatch, previous, expected):
    world = _world({A: 0.9, BOSS: 0.5}, previous=previous)
    config = world.install(monkeypatch)
    for _ in range(12):
        if await _step(config, [A]):
            break
        if world.task_created and not world.statuses:
            world.settle()
    assert [(p, h) for p, h, _ in world.payouts] == expected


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
