"""Side tournament final (the code round), crown and verdict (validator/side_tournament/final.py) and the rounds' GPU tiers.

- The final is the cascade's code round for round 2's top 3 (stages.FINAL_FIELD), from the relay's start model, each with
  its code-stage answers file, SIDE_FINAL_HOURS on SIDE_FINAL_GPU_REQUIREMENT (2 x H100) each, all at once. The boss does
  not train.
- The challenger is the finalist with the best round score (its mean on the code pool's final split plus the weighted
  held-out IF and maths terms); the second is the
  runner-up (a finalist whose training failed ranks after one that trained).
- Week 1 (no previous champion): no crown, no held-out uplift run. The challenger wins, is paid 1st (the runner-up 2nd),
  becomes the champion, and its crown benchmark vectors are evaluated alone and stored (they are the boss's once it holds).
- Week 2+: the challenger's held-out uplift over the final's start model is measured (it feeds the crown mismatch hold), then
  the crown against the boss
  reference's stored scores (gates.crown_rule: the main tournaments' crown.py, one paired head-to-head per benchmark).
  Crowned: 1st, the old boss's owner 2nd at the base share. Not: the boss holds; its owner is 1st, the challenger 2nd with
  +5 points per crown benchmark it won against the boss's stored scores (the only head-to-heads: no boss plays a round),
  out of 1st's share, capped as in the main tournaments.
- The payout rows are shares of SIDE_PRIZE_SHARE (the burn share for now).
- run_final_step advances one step per call and a recorded verdict is final (a second call changes nothing).
- GPUs per entrant follow the round's stage: R1 SIDE_R1_GPU_REQUIREMENT, R2 SIDE_R2_GPU_REQUIREMENT, the code round
  SIDE_FINAL_GPU_REQUIREMENT, never above SIDE_MAX_GPU_COUNT.
- The verdict text lists outcomes and differences against the boss, never a model's own score.
"""

import asyncio
import json
import random
import uuid
from types import SimpleNamespace

import pytest

from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskType
from validator.evaluation.errors import EvaluationInfraError
from validator.evaluation.errors import RepoEvaluationFailed
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.constants import EMISSION_CASCADE_SHARE
from validator.scoring.constants import TOURNAMENT_SECOND_PLACE_MAX_SHARE
from validator.side_tournament import final
from validator.side_tournament import round_terms
from validator.tournament import gpu_requirements
from validator.tournament.constants import AFFINE_GRPO_MODEL_ID
from validator.tournament.models import GpuRequirement
from validator.tournament.models import TournamentParticipant


TID = "tourn_side_20261231"
PREV_TID = "tourn_side_20261224"
A, B, C = "5Aaaaaaaaaaaaaaaa", "5Bbbbbbbbbbbbbbbb", "5Ccccccccccccccc"  # C: the previous champion
D = "5Ddddddddddddddd"
BOSS = EMISSION_BURN_HOTKEY
TASK_ID = str(uuid.uuid4())
N = 400
POINT = 0.123456
PREVIOUS = {"tournament_id": PREV_TID, "champion_hotkey": C, "champion_tournament_id": PREV_TID}
CROWN = ("ifeval", "maths", "beyond_aime", "lcb", "mmlu_pro", "ifbench", "tb2")  # the seven (gates.boss_benchmarks)
A_REPO = f"gradients-io-tournaments/tournament-{TID}-{TASK_ID}-{A[:8]}"
CROWNED_MODEL = "org/c-crowned-final"


@pytest.fixture(autouse=True)
def _crown_on_the_eval_path(monkeypatch):
    """These tests drive gates.run_round_gates; the Lium runner has its own tests (test_lium.py)."""
    from ops.tools.benchmarks import constants as bcst

    monkeypatch.setattr(bcst, "CROWN_RUNNER", "runpod")


async def test_the_crown_waits_for_the_lium_runner(monkeypatch):
    from ops.tools.benchmarks import constants as bcst
    from validator.side_tournament import lium

    calls, gate_calls = [], []

    async def step(*args, **kwargs):
        calls.append((args, kwargs))
        return False

    async def gates_run(*args, benchmarks=None, park=False, **kwargs):
        gate_calls.append((benchmarks, park))
        return None

    monkeypatch.setattr(bcst, "CROWN_RUNNER", "lium")
    monkeypatch.setattr(lium, "crown_benchmarks_step", step)
    monkeypatch.setattr(final.gates, "run_round_gates", gates_run)
    assert await final._benchmark_scores(TID, "challenger", "boss", SimpleNamespace()) is None
    # the original model (tokenizer, chat template) is the pinned base model, never the boss's or the challenger's repo
    assert calls[0][0][2:4] == ("challenger", final.gates.GATE_ORIGINAL_MODEL) and not calls[0][1]
    # the boss too: measured again on this final when it has no stored vector from any tournament
    assert calls[1][0][2:4] == ("boss", final.gates.GATE_ORIGINAL_MODEL) and calls[1][1] == {"other_tournaments": True}
    assert gate_calls == [(("tb2",), True)]  # only TB2 meanwhile (its own rentals), in park mode


async def test_week_one_does_not_wait_for_a_parked_crown_runner(monkeypatch):
    from ops.tools.benchmarks import constants as bcst
    from validator.side_tournament import lium

    async def step(*args, **kwargs):
        return False

    async def state(*args):
        return lium.AWAITING_BENCHMARKS

    monkeypatch.setattr(bcst, "CROWN_RUNNER", "lium")
    monkeypatch.setattr(lium, "crown_benchmarks_step", step)
    monkeypatch.setattr(lium, "crown_state", state)
    run = await final._benchmark_scores(TID, "challenger", None, SimpleNamespace(psql_db=None))
    assert run is not None and run.failed and "measured on its first final" in run.closed_reason()
    passed, view = await final._run_gates(TID, "challenger", None, None, SimpleNamespace(psql_db=None))
    assert passed is True and "measured on its first final" in view["stored"]["reason"]


def _vec(rate: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [1.0 if rng.random() < rate else 0.0 for _ in range(N)]


def _items(solved: int) -> list[float]:
    return [1.0 if i < solved else 0.0 for i in range(N)]


WIN = (_items(int(N * 0.75) + 1), _items(N // 2))  # challenger, boss: the finalist solves 25 points more, paired
LEVEL = (_items(N // 2), _items(N // 2))  # identical to the boss: a non-win within the allowance, not ahead
LOSS = (_items(N // 4), _items(N // 2))  # the boss takes it on the paired test: beyond the allowance


class World:
    """In-memory stand-ins for every database and eval call run_final_step makes."""

    def __init__(self, previous: dict | None, crown: dict[str, tuple] | None = None):
        self.vectors = {A: _vec(0.6, 1), B: _vec(0.4, 2)}  # A the better on the final split: the challenger
        self.previous = previous
        self.crown = dict(crown or {name: WIN for name in CROWN})  # benchmark -> (challenger, boss) per-item scores
        self.crown_errors: dict[str, str] = {}  # benchmark -> the error it failed closed with
        self.gate_calls: list[tuple[str, str | None]] = []
        self.uplift_calls: list[tuple[str, str]] = []
        self.term_totals: dict[str, float] = {}  # finalist -> its term total (sum of weight x held-out accuracy)
        self.term_calls: list[dict] = []  # the repos of each term step
        self.term_week_one: list[bool] = []  # the week_one each term step was given
        self.terms_wait = False  # the finalists' term evals are still running
        # benchmark -> gain over the start model; the held-out gain matches the crown's jump (final.crown_mismatch)
        self.heldout_gain: dict[str, float] = {"heldout:if": 0.25}
        self.previous_candidates: list[dict] = [{"hotkey": C, "repo": CROWNED_MODEL, "lower_bound": None}]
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
        self.running_shards: list[dict] = []  # side_eval_shards rows still running
        self.live_pods: list = []  # live Cascade pods on Lium
        self.benchmark_rows: list[dict] = []  # side_benchmarks rows (crown runner status, TB2 runs and verifications)
        self.rentals = None  # side_lium_rentals (lium.MemoryRentals), set in install
        self.bucket: dict[str, str] = {}  # the content-service bucket's objects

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
            assert hotkey != BOSS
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
            return list(world.candidates.values())

        async def insert_candidates(tid, rows, _):
            for row in rows:
                world.candidates.setdefault(
                    row["hotkey"],
                    {"lower_bound": None, "beats_boss": None, **row, "gates_passed": None, "gates": None},
                )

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
            run = final.gates.GateRun(round_number=final.SIDE_FINAL_ROUND_NUMBER, benchmarks=list(world.crown))
            for name, (challenger, boss) in world.crown.items():
                if name in world.crown_errors:
                    run.per_benchmark[name] = {"error": world.crown_errors[name]}
                    run.failed = run.failed or name
                elif boss_repo is None:  # the finalist alone: stored, nothing compared
                    run.per_benchmark[name] = {"n_items": len(challenger)}
                else:
                    run.per_benchmark[name] = {"challenger_mean": POINT, "boss_mean": POINT}
                    run.vectors[name] = (challenger, boss)
            return run

        async def uplifts(tid, challenger_repo, start_repo, config):
            world.uplift_calls.append((challenger_repo, start_repo))
            return {name: world.heldout_gain.get(name, 0.0) for name in ("heldout:if", "heldout:maths")}

        async def terms_step(tid, number, players, means, config, week_one=False, test_parts=None):
            """round_terms.run_terms_step: every finalist's term row at once, unless the evals are still running."""
            world.term_calls.append(dict(players))
            world.term_week_one.append(week_one)
            assert number == final.SIDE_FINAL_ROUND_NUMBER
            if world.terms_wait:
                return False
            stored = {row["hotkey"] for row in world.benchmark_rows if row["benchmark"] == round_terms.SCORE_TERMS_BENCHMARK}
            for hotkey in players:
                if hotkey not in stored:
                    details = {"test_mean": means[hotkey], "term_total": world.term_totals.get(hotkey, 0.0)}
                    world.benchmark_rows.append(
                        dict(hotkey=hotkey, round_number=number, benchmark=round_terms.SCORE_TERMS_BENCHMARK, details=details)
                    )
            return True

        async def running_shards(tid, _):
            return list(world.running_shards)

        async def live_pods(environ=None, client=None):
            return list(world.live_pods)

        from validator.side_tournament import lium

        async def benchmarks(tid, _, benchmark=None, round_number=None):
            return [row for row in world.benchmark_rows if benchmark is None or row["benchmark"] == benchmark]

        async def delete_benchmarks(tid, benchmark, _, round_number=None, hotkey=None):
            before = len(world.benchmark_rows)
            world.benchmark_rows = [
                row
                for row in world.benchmark_rows
                if row["benchmark"] != benchmark or (hotkey is not None and row["hotkey"] != hotkey)
            ]
            return before - len(world.benchmark_rows)

        async def insert_benchmark(tid, hotkey, benchmark, score, _, details=None, round_number=None, **kwargs):
            world.benchmark_rows.append(dict(hotkey=hotkey, round_number=round_number, benchmark=benchmark, details=details))

        world.rentals = lium.MemoryRentals()

        async def get_rental(name, _):
            return await world.rentals.get(name)

        async def put_rental(name, record, _):
            await world.rentals.put(name, record)

        async def clear_failed(_):
            return await world.rentals.clear_failed()

        class Bucket:
            async def read_text(self, path):
                return world.bucket.get(path)

            async def write_text(self, path, text):
                world.bucket[path] = text

            async def delete(self, path):
                world.bucket.pop(path, None)

        side = final.side_sql
        monkeypatch.setattr(side, "get_side_lium_rental", get_rental)
        monkeypatch.setattr(side, "put_side_lium_rental", put_rental)
        monkeypatch.setattr(side, "clear_side_lium_failed_executors", clear_failed)
        monkeypatch.setattr(lium, "BUCKET", Bucket())
        monkeypatch.setattr(side, "get_side_benchmarks", benchmarks)
        monkeypatch.setattr(side, "delete_side_benchmarks", delete_benchmarks)
        monkeypatch.setattr(side, "insert_side_benchmark", insert_benchmark)
        monkeypatch.setattr(side, "get_running_side_eval_shards", running_shards)
        monkeypatch.setattr(lium, "live_cascade_pods", live_pods)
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
        monkeypatch.setattr(final, "_benchmark_scores", scores)
        monkeypatch.setattr(final, "_heldout_uplifts", uplifts)
        monkeypatch.setattr(final.round_terms, "run_terms_step", terms_step)

        async def no_parts(tid, number, vectors, db):
            return None  # the ruled / plain parts read the code set (stage_rules); information only, not tested here

        monkeypatch.setattr(final.stage_rules, "logged_round_test_parts", no_parts)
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


async def _drive(world: World, config, calls: int = 12) -> list[bool]:
    results = []
    for _ in range(calls):
        results.append(await _step(config))
        if results[-1]:
            break
        if world.task_created and not world.statuses:
            world.settle()
    return results


def test_crown_wins_are_the_crown_benchmarks_won_against_the_boss():
    view = {"crown": {"benchmarks": {"ifeval": {"outcome": "win"}, "lcb": {"outcome": "loss"}, "aime": {"outcome": "win"}}}}
    assert final.crown_wins(view) == {"ifeval": True, "lcb": False, "aime": True}
    assert final.crown_wins(json.dumps(view)) == final.crown_wins(view)  # the JSONB column may hand back text
    assert final.crown_wins(None) == {} and final.crown_wins({"crown": None}) == {}  # no crown ran: no head-to-head
    assert not hasattr(final, "challenger_head_to_heads")  # no boss plays a round: no round head-to-heads


FIRST, SECOND = EMISSION_CASCADE_SHARE * 0.95, EMISSION_CASCADE_SHARE * 0.05


@pytest.mark.parametrize(
    "week_one,won,wins,expected",
    [
        (True, False, 0, [(1, A, 0.95), (2, B, 0.05)]),  # week 1: the challenger 1st, the runner-up 2nd, no bonus
        (True, False, 3, [(1, A, 0.95), (2, B, 0.05)]),  # the bonus is for a 2nd-placed challenger only
        (False, True, 2, [(1, A, 0.95), (2, C, 0.05)]),  # crown taken: the old boss's owner 2nd at the base share
        (False, False, 0, [(1, C, 0.95), (2, A, 0.05)]),  # boss holds, no crown benchmark won against it
        (False, False, 1, [(1, C, 0.90), (2, A, 0.10)]),  # +5 points per crown benchmark won, out of 1st's share
        (False, False, 2, [(1, C, 0.85), (2, A, 0.15)]),
        (False, False, 4, [(1, C, 0.75), (2, A, 0.25)]),  # the main tournaments' cap: 25% at 4 wins
        (False, False, 7, [(1, C, 0.75), (2, A, 0.25)]),
    ],
)
def test_place_payouts_follow_the_main_tournaments_bonus_table(week_one, won, wins, expected):
    assert final.SIDE_PRIZE_SHARE == pytest.approx(0.225)
    rows = final.place_payouts(A, B, week_one, won, None if week_one else C, challenger_boss_wins=wins)
    assert [(p, h) for p, h, _ in rows] == [(p, h) for p, h, _ in expected]
    assert [amount for _, _, amount in rows] == pytest.approx([final.SIDE_PRIZE_SHARE * share for _, _, share in expected])
    assert sum(amount for _, _, amount in rows) == pytest.approx(final.SIDE_PRIZE_SHARE)


def test_an_unfilled_place_is_not_paid():
    assert [(p, h) for p, h, _ in final.place_payouts(A, None, True, False, None)] == [(1, A)]
    assert final.SIDE_SECOND_PLACE_MAX_SHARE == pytest.approx(TOURNAMENT_SECOND_PLACE_MAX_SHARE)


@pytest.mark.asyncio
async def test_week_two_finalist_passing_the_regression_checks_and_the_crown_wins(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    results = await _drive(world, config)
    assert results[-1] is True
    assert world.verdict["winner_hotkey"] == A and world.verdict["week_one"] is False
    assert (world.verdict["champion_hotkey"], world.verdict["champion_tournament_id"]) == (A, TID)
    assert world.payouts == [(1, A, pytest.approx(FIRST)), (2, C, pytest.approx(SECOND))]  # the old boss's owner 2nd
    # the held-out uplift over the final's start model, then the crown against the champion's crowned model (its
    # stored first scores)
    assert world.uplift_calls == [(A_REPO, START)]
    assert world.gate_calls == [(A_REPO, CROWNED_MODEL)]
    assert world.term_week_one and not any(world.term_week_one)  # the 0-term alert offers terms-retry before the verdict
    row = world.candidates[A]
    assert row["gates"]["heldout_uplifts"] == {"heldout:if": 0.25, "heldout:maths": 0.0} and row["gates"]["crown"]["crowned"]
    assert "regression" not in row["gates"]
    assert set(row["gates"]["crown"]["benchmarks"]) == set(CROWN)
    assert row["lower_bound"] is None and row["beats_boss"] is None  # no boss trained in the final


@pytest.mark.asyncio
async def test_the_code_round_trains_round_two_s_top_three(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    assert await _step(config, finalists=(A, B, D, C)) is False  # at most stages.FINAL_FIELD play
    number, hotkeys, hours, start, answers = world.create_args
    assert (number, hours, start) == (4, gpu_requirements.SIDE_FINAL_HOURS, START)
    assert hotkeys == [A, B, D]  # round 2's top 3; the boss does not train
    assert answers == URLS
    assert BOSS not in world.participants  # the final never adds the boss
    results = await _drive(world, config)
    assert results[-1] is True and world.evaluated == [A, B]  # both on the code pool's final split, once each
    assert ("final", "code") in world.pool_stages
    assert world.uplift_calls == [(A_REPO, START)]  # only the challenger (the best round score) runs the checks


@pytest.mark.asyncio
async def test_the_better_finalist_on_the_code_split_is_the_challenger(monkeypatch):
    world = World(None)
    world.vectors = {A: _vec(0.3, 1), B: _vec(0.7, 2)}  # round 2's runner-up is better at code
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] == B
    assert [(p, h) for p, h, _ in world.payouts] == [(1, B), (2, A)]


@pytest.mark.asyncio
async def test_no_regression_check_runs_a_held_out_drop_never_fails_the_final_on_its_own(monkeypatch):
    world = World(PREVIOUS)
    world.heldout_gain = {"heldout:if": 0.5, "heldout:maths": -0.2}  # a drop on one held-out set, a larger gain on the other
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] == A and world.gate_calls == [(A_REPO, CROWNED_MODEL)]  # the crown ran
    assert "regression" not in world.candidates[A]["gates"]
    assert "regression check" not in world.verdict["verdict_text"]


@pytest.mark.asyncio
async def test_the_challenger_is_the_best_round_score_not_the_best_code_mean(monkeypatch):
    world = World(None)
    world.vectors = {A: _vec(0.6, 1), B: _vec(0.55, 2)}  # A is better on the code split by about 5 points
    world.term_totals = {A: 0.01, B: 0.20}  # B's held-out terms add 20 points against A's 1
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] == B
    assert [(p, h) for p, h, _ in world.payouts] == [(1, B), (2, A)]
    assert set(world.term_calls[0]) == {A, B}  # the two finalists' terms run in one step, in parallel


@pytest.mark.asyncio
async def test_the_finalists_terms_hold_the_final_before_any_ranking_or_gate(monkeypatch):
    world = World(PREVIOUS)
    world.terms_wait = True
    config = world.install(monkeypatch)
    results = await _drive(world, config)
    assert not any(results) and world.verdict is None and world.candidates.keys() == {A, B}  # evaluated, then waiting
    assert world.uplift_calls == [] and world.gate_calls == []
    world.terms_wait = False
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] == A


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pairs,crowned",
    [
        ((WIN,) * 6 + (LEVEL,), True),  # one non-win within 1%
        ((WIN,) * 5 + (LEVEL, LEVEL), False),  # two non-wins and neither strictly ahead
        ((WIN,) * 6 + (LOSS,), False),  # the boss takes one on the paired test
        ((WIN,) * 4 + (LEVEL, LEVEL, LEVEL), False),  # three non-wins
    ],
)
async def test_week_two_the_crown_is_the_main_tournaments_rule(monkeypatch, pairs, crowned):
    world = World(PREVIOUS, crown=dict(zip(CROWN, pairs)))
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert (world.verdict["winner_hotkey"] == A) is crowned
    assert world.candidates[A]["gates_passed"] is crowned
    assert world.candidates[A]["gates"]["crown"]["crowned"] is crowned


@pytest.mark.asyncio
async def test_a_crown_benchmark_without_a_result_parks_the_final_it_never_decides(monkeypatch):
    world = World(PREVIOUS)
    world.crown_errors = {"beyond_aime": "the eval of gate:x failed 3 times"}
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is False  # no verdict: the boss does not hold on a missing result
    assert world.verdict is None and world.candidates[A]["gates_passed"] is None


@pytest.mark.asyncio
async def test_a_missing_tb2_result_never_decides_the_crown(monkeypatch):
    world = World(PREVIOUS)
    world.crown_errors = {"tb2": "no TB2 runner is configured"}
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is False
    assert world.verdict is None and world.candidates[A]["gates_passed"] is None
    world.crown_errors = {}  # the result arrives (e.g. the runner configured, an operator retry): the crown is decided
    assert (await _drive(world, config))[-1] is True and world.verdict["winner_hotkey"] == A


@pytest.mark.asyncio
async def test_a_held_out_uplift_without_a_result_parks_the_final(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)

    async def uplifts(tid, challenger_repo, start_repo, config):
        return None  # the start model's held-out eval has no result yet (park mode)

    monkeypatch.setattr(final, "_heldout_uplifts", uplifts)
    assert (await _drive(world, config))[-1] is False and world.verdict is None and world.gate_calls == []


@pytest.mark.asyncio
async def test_a_holding_boss_pays_the_challenger_a_bonus_per_crown_benchmark_it_won(monkeypatch):
    world = World(PREVIOUS, crown=dict(zip(CROWN, (WIN, WIN) + (LOSS,) * 5)))  # 2 of 7 won: no crown
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    share = final.SIDE_PRIZE_SHARE
    assert world.verdict["winner_hotkey"] is None
    assert world.payouts == [(1, C, pytest.approx(share * 0.85)), (2, A, pytest.approx(share * 0.15))]
    assert "Crown benchmarks the challenger won against the boss: 2 of 7" in world.verdict["verdict_text"]


@pytest.mark.asyncio
async def test_no_round_result_gives_a_bonus(monkeypatch):
    world = World(PREVIOUS, crown={name: LOSS for name in CROWN})
    # a stale round row that still records a round head-to-head against the boss earns nothing
    world.round_results = [{"round_number": 1, "boss_head_to_heads": {A: {"beats_boss": True}}}]
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    share = final.SIDE_PRIZE_SHARE
    assert world.payouts == [(1, C, pytest.approx(share * 0.95)), (2, A, pytest.approx(share * 0.05))]


@pytest.mark.asyncio
async def test_week_two_gate_that_cannot_run_is_retried_not_a_verdict(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)

    async def not_built(*_):
        raise NotImplementedError("pod")

    monkeypatch.setattr(final, "_benchmark_scores", not_built)
    results = await _drive(world, config)
    assert results[-1] is False and world.verdict is None and world.candidates[A]["gates_passed"] is None


@pytest.mark.asyncio
async def test_week_two_gates_still_running_hold_the_final(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)

    async def running(*_):
        world.gate_calls.append("running")

    monkeypatch.setattr(final, "_benchmark_scores", running)
    results = await _drive(world, config)
    assert results[-1] is False and world.verdict is None and world.candidates[A]["gates_passed"] is None
    assert world.gate_calls  # asked again every step, never a verdict while pending


@pytest.mark.asyncio
async def test_the_final_gates_are_the_gates_module_uplift_then_the_crown(monkeypatch):
    calls, parks = [], []
    terms = ("heldout:if", "heldout:maths")

    async def run_round_gates(tid, round_number, start_repo, candidate_repo, config, benchmarks=(), park=False):
        calls.append((tid, round_number, start_repo, candidate_repo, benchmarks))
        parks.append(park)
        if benchmarks == terms:  # the uplift run: the challenger 0.05 above the start model on each held-out set
            return final.gates.GateRun(
                round_number=round_number,
                benchmarks=list(terms),
                per_benchmark={n: {"challenger_mean": 0.55, "boss_mean": 0.5} for n in terms},
            )
        return None

    monkeypatch.setattr(final.gates, "run_round_gates", run_round_gates)
    assert await final._benchmark_scores(TID, "challenger", "boss", SimpleNamespace()) is None
    assert await final._run_gates(TID, "challenger", "start", "boss", SimpleNamespace()) is None
    assert await final._run_gates(TID, "challenger", "start", None, SimpleNamespace()) is None  # no boss: no uplift run
    assert await final._run_gates(TID, "challenger", None, None, SimpleNamespace()) is None  # week 1: no uplift run
    boss = (TID, final.SIDE_FINAL_ROUND_NUMBER, "boss", "challenger", CROWN)
    alone = (TID, final.SIDE_FINAL_ROUND_NUMBER, None, "challenger", CROWN)
    uplift = (TID, final.SIDE_FINAL_ROUND_NUMBER, "start", "challenger", terms)
    assert calls == [boss, uplift, boss, alone, alone]
    assert parks == [True, True, True, False, False]  # from week 2 a missing result parks; week 1 records it
    uplifts = await final._heldout_uplifts(TID, "challenger", "start", SimpleNamespace())
    assert uplifts == {"heldout:if": pytest.approx(0.05), "heldout:maths": pytest.approx(0.05)}


@pytest.mark.asyncio
async def test_week_two_finalists_whose_final_trainings_failed_leave_the_boss_holding(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    await _step(config)
    world.settle(**{A: "failure", B: "failure"})
    assert await _step(config) is True
    assert world.verdict["winner_hotkey"] is None and [h for _, h, _ in world.payouts] == [C, A]
    assert world.evaluated == [] and world.gate_calls == []


@pytest.mark.asyncio
async def test_a_finalist_whose_training_failed_leaves_the_other_as_the_challenger(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    await _step(config)
    world.settle(**{A: "failure"})
    assert (await _drive(world, config))[-1] is True
    b_repo = f"gradients-io-tournaments/tournament-{TID}-{TASK_ID}-{B[:8]}"
    assert world.evaluated == [B] and world.uplift_calls == [(b_repo, START)]
    assert world.verdict["winner_hotkey"] == B
    assert "its final training failed" in world.verdict["verdict_text"]


def _failing_eval(world: World, monkeypatch, bad: set[str], infra: set[str] = frozenset(), heal_after: int | None = None):
    """run_sharded_grpo_eval raises for the finalists in bad (a model that cannot be evaluated, R15: the evaluator's own
    error for the repo) and in infra (a fault of ours: no GPU offers), counting tries; infra heals after heal_after tries."""
    tries: dict[str, int] = {}
    good = final.sharded_eval.run_sharded_grpo_eval

    async def run_eval(task, repo, plan, records, seed_key, ledger=None, eval_key=None):
        hotkey = next(h for h in world.vectors if repo.endswith(h[:8]))
        tries[hotkey] = tries.get(hotkey, 0) + 1
        if hotkey in bad:
            # raises ShardCombineError from it
            final.evals.combine_shards([["q"]], {0: RepoEvaluationFailed("model does not load: bad safetensors")})
        if hotkey in infra and (heal_after is None or tries[hotkey] <= heal_after):
            final.evals.combine_shards([["q"]], {0: EvaluationInfraError("Runpod: no offers for 8xH200")})
        return await good(task, repo, plan, records, seed_key, ledger=ledger, eval_key=eval_key)

    monkeypatch.setattr(final.sharded_eval, "run_sharded_grpo_eval", run_eval)
    return tries


@pytest.mark.asyncio
async def test_a_finalist_whose_eval_keeps_failing_is_out_and_the_other_is_judged(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    alerts = []

    async def alert(cfg, message):
        alerts.append(message)

    monkeypatch.setattr(final.gates, "alert_operators", alert)
    tries = _failing_eval(world, monkeypatch, {A})
    results = await _drive(world, config, calls=20)
    assert results[-1] is True  # the verdict comes: A's failures never stall it
    assert tries[A] == final.FINAL_EVAL_ATTEMPTS and tries[B] == 1  # B evaluated alongside, not after A
    assert world.verdict["winner_hotkey"] == B and A not in world.candidates
    assert "its final eval failed" in world.verdict["verdict_text"]
    assert len(alerts) == 1 and f"finalist {A} is OUT" in alerts[0]  # a drop is always told


@pytest.mark.asyncio
async def test_infra_faults_never_drop_a_finalist_they_are_retried_and_alerted(monkeypatch):
    """Runpod has no offers for A's eval: it never counts against A, the final waits (no verdict on B alone) and the
    operators are told; once the fault clears A is evaluated and judged as usual."""
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    alerts = []

    async def alert(cfg, message):
        alerts.append(message)

    monkeypatch.setattr(final.gates, "alert_operators", alert)
    tries = _failing_eval(world, monkeypatch, set(), infra={A})
    results = await _drive(world, config, calls=20)
    assert not any(results) and world.verdict is None  # never judged on B because of our fault
    assert tries[A] > final.FINAL_EVAL_ATTEMPTS and A not in world.candidates
    assert alerts and all("no fault of the finalist" in a for a in alerts)
    assert len(alerts) == tries[A] - final.FINAL_EVAL_ATTEMPTS + 1  # from the 3rd failure on, once per try


@pytest.mark.asyncio
async def test_an_operator_drops_a_finalist_whose_eval_keeps_failing_through_us_and_the_final_goes_on(
    monkeypatch, in_memory_benchmark_attempts
):
    """Review M2 (f040663b): A's eval keeps failing with an error not charged to its model while B's finished: the alert
    names the drop, and after final_operator drop the final concludes on B (no more endless wait, no forced fail)."""
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    alerts = []

    async def alert(cfg, message):
        alerts.append(message)

    monkeypatch.setattr(final.gates, "alert_operators", alert)
    _failing_eval(world, monkeypatch, set(), infra={A})
    results = await _drive(world, config, calls=8)
    assert not any(results) and world.verdict is None
    assert any(f"final_operator drop {TID} --hotkey {A}" in a and B[:8] in a for a in alerts)  # B finished on the same path
    with pytest.raises(final.FinalOperatorError, match="not a finalist"):
        await final.drop_finalist_by_operator(TID, [A, B], C, "typo", config)
    with pytest.raises(final.FinalOperatorError, match="already evaluated"):
        await final.drop_finalist_by_operator(TID, [A, B], B, "wrong one", config)
    text = await final.drop_finalist_by_operator(TID, [A, B], A, "its engine never starts", config)
    assert "dropped by an operator" in text
    await final.retry_final_benchmarks(TID, config)  # a retry keeps the drop
    label = (TID, final.SIDE_FINAL_ROUND_NUMBER, final.SIDE_FINAL_ROUND_NUMBER, final.final_eval_label(A))
    assert in_memory_benchmark_attempts[label]["failures"] == final.FINAL_EVAL_ATTEMPTS
    results = await _drive(world, config, calls=8)
    assert results[-1] is True and world.verdict["winner_hotkey"] == B and A not in world.candidates
    assert "its engine never starts" in world.verdict["verdict_text"]


@pytest.mark.asyncio
async def test_a_finalist_evaluated_after_an_infra_outage_is_judged_as_usual(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    monkeypatch.setattr(final.gates, "alert_operators", lambda cfg, message: asyncio.sleep(0))
    tries = _failing_eval(world, monkeypatch, set(), infra={A}, heal_after=final.FINAL_EVAL_ATTEMPTS + 2)
    results = await _drive(world, config, calls=30)
    assert results[-1] is True and tries[A] == final.FINAL_EVAL_ATTEMPTS + 3
    assert A in world.candidates and world.verdict["winner_hotkey"] == A  # A has the better mean
    assert "its final eval failed" not in world.verdict["verdict_text"]


def test_only_the_evaluator_s_error_for_the_repo_is_the_finalist_s_fault():
    def combined(error):
        try:
            final.evals.combine_shards([["a"], ["b"]], {0: error, 1: EvaluationInfraError("hub 503")})
        except final.evals.ShardCombineError as raised:
            return raised

    assert final.is_finalist_fault(combined(RepoEvaluationFailed("not full weights"))) is False  # one shard was ours
    try:
        final.evals.combine_shards([["a"], ["b"]], {0: RepoEvaluationFailed("x"), 1: RepoEvaluationFailed("x")})
    except final.evals.ShardCombineError as raised:
        assert final.is_finalist_fault(raised) is True
    assert final.is_finalist_fault(final.SideEvalError("Shard 0: no eval GPU capacity after 7200 s")) is False
    assert final.is_finalist_fault(EvaluationInfraError("code grader down")) is False
    assert final.is_finalist_fault(None) is False


@pytest.mark.asyncio
async def test_every_finalist_eval_failing_parks_the_final_for_an_operator(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    alerts = []

    async def alert(cfg, message):
        alerts.append(message)

    monkeypatch.setattr(final.gates, "alert_operators", alert)
    monkeypatch.setattr(final, "_FINAL_EVAL_PARK_ALERTED", set())
    tries = _failing_eval(world, monkeypatch, {A, B})
    results = await _drive(world, config, calls=20)
    assert not any(results) and world.verdict is None  # likely ours, not theirs: no verdict drawn from it
    assert tries == {A: final.FINAL_EVAL_ATTEMPTS, B: final.FINAL_EVAL_ATTEMPTS}  # no retry for ever
    assert len(alerts) == 3  # each drop told once, then the park once
    assert {h for h in (A, B) if any(f"finalist {h} is OUT" in a for a in alerts[:2])} == {A, B}
    assert "PARKED" in alerts[2]


@pytest.mark.asyncio
async def test_week_one_the_finalist_wins_and_its_benchmark_scores_are_stored_as_the_boss_s(monkeypatch):
    world = World(None, crown={name: LOSS for name in CROWN})  # what it scores does not matter in week 1
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["week_one"] is True and world.verdict["winner_hotkey"] == A
    assert (world.verdict["champion_hotkey"], world.verdict["champion_tournament_id"]) == (A, TID)
    assert [(p, h) for p, h, _ in world.payouts] == [(1, A), (2, B)]
    assert world.uplift_calls == []  # no held-out uplift run in week 1
    assert world.term_week_one and all(world.term_week_one)  # the 0-term alert: the 0 stands
    assert world.gate_calls == [(A_REPO, None)]  # the finalist alone on the crown benchmarks: stored, nothing compared
    gates_row = world.candidates[A]["gates"]
    assert gates_row["crown"] is None and gates_row["stored"]["benchmarks"] == list(CROWN)
    assert world.candidates[A]["repo"] == A_REPO  # next week's boss reference (boss_reference_repo)
    assert "Week 1" in world.verdict["verdict_text"]


@pytest.mark.asyncio
async def test_week_one_a_store_that_fails_closed_still_gives_the_verdict(monkeypatch):
    world = World(None)
    world.crown_errors = {"lcb": "no code grader"}
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] == A
    assert "lcb failed closed" in world.candidates[A]["gates"]["stored"]["reason"]


@pytest.mark.asyncio
async def test_week_one_with_every_final_training_failed_has_no_winner_and_burns(monkeypatch):
    world = World(None)
    config = world.install(monkeypatch)
    await _step(config)
    world.settle(**{A: "failure", B: "failure"})
    assert await _step(config) is True
    assert world.verdict["winner_hotkey"] is None and world.verdict["champion_hotkey"] is None
    assert world.payouts == [] and world.verdict["week_one"] is True
    assert world.evaluated == [] and world.gate_calls == []


@pytest.mark.asyncio
async def test_a_champion_without_a_final_model_is_no_boss_the_finalist_stores_its_scores(monkeypatch):
    world = World(PREVIOUS, crown={name: LOSS for name in CROWN})
    world.previous_candidates = []  # e.g. a week-1 champion whose final training failed
    config = world.install(monkeypatch)
    assert (await _drive(world, config))[-1] is True
    assert world.uplift_calls == [] and world.gate_calls == [(A_REPO, None)]  # no boss model: nothing to compare
    assert world.verdict["winner_hotkey"] == A and [h for _, h, _ in world.payouts] == [A, C]


@pytest.mark.asyncio
async def test_the_boss_reference_is_the_champions_final_model():
    assert await final.boss_reference_repo(None, SimpleNamespace(psql_db=None)) is None


@pytest.mark.asyncio
async def test_the_verdict_text_has_outcomes_and_differences_and_no_point_estimate(monkeypatch):
    world = World(PREVIOUS, crown={**{name: WIN for name in CROWN}, "lcb": LEVEL})
    config = world.install(monkeypatch)
    await _drive(world, config)
    text = world.verdict["verdict_text"]
    assert all(name in text for name in CROWN) and "points vs the boss" in text and "within_larger" in text
    assert str(POINT) not in text
    assert "mean" not in text.replace("mean gap", "")


@pytest.mark.asyncio
async def test_each_call_is_one_step_and_a_recorded_verdict_is_final(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    assert await _step(config) is False  # creates the task
    assert await _step(config) is False  # trains: nothing settled yet
    assert world.created == 1 and world.evaluated == []
    world.settle()
    results = await _drive(world, config)
    assert results[-1] is True
    first = dict(world.verdict)
    gate_calls, created, evaluated = list(world.gate_calls), world.created, list(world.evaluated)
    assert await _step(config) is True
    assert (world.verdict, world.gate_calls, world.created, world.evaluated) == (first, gate_calls, created, evaluated)
    assert world.ledgers == [(TID, 4, A), (TID, 4, B)]  # one ledger per finalist, round 4


@pytest.mark.asyncio
@pytest.mark.parametrize("previous,expected", [(None, [(1, A)]), (PREVIOUS, [(1, A), (2, C)])])
async def test_a_single_finalist_that_wins_leaves_2nd_to_the_old_boss_only(monkeypatch, previous, expected):
    world = World(previous)
    config = world.install(monkeypatch)
    for _ in range(12):
        if await _step(config, [A]):
            break
        if world.task_created and not world.statuses:
            world.settle()
    assert [(p, h) for p, h, _ in world.payouts] == expected


def _side_requirement(stage: str | None, hours: float | None):
    return gpu_requirements.get_tournament_gpu_requirement(
        TaskType.GRPOTASK,
        0,
        model_id=AFFINE_GRPO_MODEL_ID,
        training_start_point=TrainingStartPoint.OWN_PREVIOUS_ROUND,
        hours_to_complete=hours,
        side_stage=stage,
    )


def test_each_round_has_its_own_gpus_and_hours():
    g = gpu_requirements
    assert (g.SIDE_R1_GPU_REQUIREMENT, g.SIDE_R1_HOURS) == (GpuRequirement.H100_2X, 1.0)  # R1 IF: 2 H100 x 1 h
    assert (g.SIDE_R2_GPU_REQUIREMENT, g.SIDE_R2_HOURS) == (GpuRequirement.H100_2X, 2.0)  # R2 maths: 2 H100 x 2 h
    assert (g.SIDE_FINAL_GPU_REQUIREMENT, g.SIDE_FINAL_HOURS) == (GpuRequirement.H100_2X, 4.0)  # code: 2 H100 x 4 h
    # the final's three train at once on one 8x H100 box: 3 x 2 = 6, 2 spare
    assert final.stages.FINAL_FIELD * g.SIDE_FINAL_GPU_REQUIREMENT.gpu_count == 6 <= g.SIDE_BOX_GPU_COUNT == 8
    assert max(item.gpu_count for item in g.SIDE_STAGE_GPU_REQUIREMENTS.values()) <= g.SIDE_MAX_GPU_COUNT == 4
    assert set(g.SIDE_STAGE_GPU_REQUIREMENTS) == {item.stage.value for item in final.stages.CASCADE}
    assert _side_requirement("if", g.SIDE_R1_HOURS) == g.SIDE_R1_GPU_REQUIREMENT
    assert _side_requirement("maths", g.SIDE_R2_HOURS) == g.SIDE_R2_GPU_REQUIREMENT
    assert _side_requirement("code", g.SIDE_FINAL_HOURS) == g.SIDE_FINAL_GPU_REQUIREMENT
    # the round's hours are what create_side_round_task gives a round task by default
    assert [final.rounds.round_hours(n) for n in (1, 2, 4)] == [g.SIDE_R1_HOURS, g.SIDE_R2_HOURS, g.SIDE_FINAL_HOURS]


def test_the_stage_not_the_hours_picks_a_round_s_gpus(monkeypatch):
    # R1 moved to 1 GPU x 2 h: the same hours as R2, still told apart by the stage in the task's ds
    table = {**gpu_requirements.SIDE_STAGE_GPU_REQUIREMENTS, "if": GpuRequirement.H100_1X}
    monkeypatch.setattr(gpu_requirements, "SIDE_STAGE_GPU_REQUIREMENTS", table)
    assert _side_requirement("if", 2.0) == GpuRequirement.H100_1X
    assert _side_requirement("maths", 2.0) == GpuRequirement.H100_2X
    task = SimpleNamespace(
        task_type=TaskType.GRPOTASK,
        model_params_count=0,
        model_id=AFFINE_GRPO_MODEL_ID,
        training_start_point=TrainingStartPoint.OWN_PREVIOUS_ROUND,
        hours_to_complete=2.0,
        ds="side-if:2027-01-01",
    )
    assert gpu_requirements.get_task_gpu_requirement(task) == GpuRequirement.H100_1X


def test_side_stage_of_ds_reads_the_stage_source_ref():
    assert gpu_requirements.side_stage_of_ds("side-code:2027-01-01") == "code"
    assert gpu_requirements.side_stage_of_ds("side-maths:v1") == "maths"
    for ds in (None, "", "some/hf-dataset", "side-unknown:v1", "side-if"):
        assert gpu_requirements.side_stage_of_ds(ds) is None


def test_the_final_task_by_hours_alone_gets_its_two_gpus():
    kwargs = dict(model_id=AFFINE_GRPO_MODEL_ID, training_start_point=TrainingStartPoint.OWN_PREVIOUS_ROUND)
    final_req = gpu_requirements.get_tournament_gpu_requirement(TaskType.GRPOTASK, 0, hours_to_complete=4.0, **kwargs)
    assert final_req == gpu_requirements.SIDE_FINAL_GPU_REQUIREMENT == GpuRequirement.H100_2X
    round_req = gpu_requirements.get_tournament_gpu_requirement(TaskType.GRPOTASK, 0, hours_to_complete=2.0, **kwargs)
    assert round_req == GpuRequirement.H100_2X
    plain = gpu_requirements.get_tournament_gpu_requirement(
        TaskType.GRPOTASK, 0, model_id=AFFINE_GRPO_MODEL_ID, hours_to_complete=4.0, side_stage="code"
    )
    assert plain == GpuRequirement.H100_2X  # an Affine task that is not on OWN_PREVIOUS_ROUND keeps 2xH100
    no_hours = gpu_requirements.get_tournament_gpu_requirement(TaskType.GRPOTASK, 0, **kwargs)
    assert no_hours == GpuRequirement.H100_2X


# --- The crown mismatch check (final.crown_mismatch) ---------------------------------------------------------------------


def _crown(**improvements) -> dict:
    return {"benchmarks": {name: {"outcome": "win", "improvement": value} for name, value in improvements.items()}}


def _uplifts(**uplifts) -> dict:
    return {name.replace("heldout_", "heldout:"): value for name, value in uplifts.items()}


@pytest.mark.parametrize(
    "crown,uplifts,held",
    [
        (_crown(ifeval=0.01, maths=0.02), _uplifts(heldout_if=0.0), False),  # small gains: nothing to explain
        (_crown(ifeval=0.08, maths=0.06), _uplifts(heldout_if=0.03), False),  # broad jump, held-out moves with it
        (_crown(ifeval=0.08, maths=0.06), _uplifts(heldout_if=0.005), True),  # broad jump, held-out flat
        (_crown(ifeval=0.08, maths=0.06), _uplifts(maths=0.2), True),  # a public gate is not a held-out one
        (_crown(ifeval=0.08, maths=0.06), None, True),  # no held-out measurement counts as none
        (_crown(ifeval=0.0, maths=0.0, lcb=0.12), _uplifts(heldout_if=0.0), True),  # one spike, held-out flat
        (_crown(ifeval=0.0, maths=0.0, lcb=0.12), _uplifts(heldout_if=0.02), False),  # a spike with a held-out gain
        (_crown(ifeval=0.0, maths=0.0, lcb=0.12), _uplifts(heldout_if=0.02, heldout_maths=-0.01), True),  # mean +0.5
    ],
)
def test_crown_mismatch_thresholds(crown, uplifts, held):
    hold = final.crown_mismatch(crown, uplifts)
    assert (hold is not None) is held
    if held:
        assert hold["reason"] and hold["heldout_needed"] > 0


def test_crown_mismatch_thresholds_are_the_named_constants(monkeypatch):
    crown, uplifts = _crown(ifeval=0.04, maths=0.04), _uplifts(heldout_if=0.0)
    assert final.crown_mismatch(crown, uplifts) is None  # a 4-point mean is under CROWN_MISMATCH_MEAN_JUMP
    monkeypatch.setattr(final.bcst, "CROWN_MISMATCH_MEAN_JUMP", 0.03)
    assert final.crown_mismatch(crown, uplifts) is not None


@pytest.mark.asyncio
async def test_a_crown_jump_without_a_held_out_jump_is_held_for_a_human(monkeypatch):
    world = World(PREVIOUS)
    world.heldout_gain = {}  # 25 points up on every crown benchmark, flat on our own held-out split
    config = world.install(monkeypatch)
    results = await _drive(world, config)
    assert not any(results) and world.verdict is None and world.payouts is None  # nothing paid while held
    gates_row = world.candidates[A]["gates"]
    assert world.candidates[A]["gates_passed"] is False and gates_row["crown"]["crowned"] is True
    assert gates_row["crown_hold"]["status"] == final.CROWN_HOLD_PENDING
    assert await final.crown_hold_status(TID, SimpleNamespace()) == final.CROWN_HOLD_PENDING
    assert len(world.gate_calls) == 1  # the gates are not run again while the hold waits

    # an operator awards it (ops/tools/side_tournament/crown_hold.py): the next step concludes with the finalist crowned
    passed, view = final.resolve_crown_hold(gates_row, award=True, note="checked")
    world.candidates[A].update(gates_passed=passed, gates=view)
    assert await _step(config) is True
    assert world.verdict["winner_hotkey"] == A and world.verdict["champion_hotkey"] == A
    assert "crown held for human review (awarded)" in world.verdict["verdict_text"]
    with pytest.raises(ValueError):
        final.resolve_crown_hold(view, award=False)  # decided once


@pytest.mark.asyncio
async def test_a_denied_crown_hold_leaves_the_boss(monkeypatch):
    world = World(PREVIOUS)
    world.heldout_gain = {}
    config = world.install(monkeypatch)
    await _drive(world, config)
    passed, view = final.resolve_crown_hold(world.candidates[A]["gates"], award=False)
    world.candidates[A].update(gates_passed=passed, gates=view)
    assert await _step(config) is True
    assert world.verdict["winner_hotkey"] is None and world.verdict["champion_hotkey"] == C
    assert "crown withheld after human review" in world.verdict["verdict_text"]


# --- The operator path past the final's budget (final_operator.py) -------------------------------------------------------


def _store_terms(world, *hotkeys, total=0.0):
    """The finalists' score rows, as round_terms.run_terms_step stores them once every term has a result."""
    for hotkey in hotkeys:
        details = {"test_mean": 0.0, "term_total": total, "terms": {}}
        world.benchmark_rows.append(
            dict(hotkey=hotkey, round_number=4, benchmark=round_terms.SCORE_TERMS_BENCHMARK, details=details)
        )


async def test_an_operator_concludes_a_final_stuck_in_its_gates_from_what_it_holds(monkeypatch):
    """The finalists trained and were evaluated, the crown never finished: conclude records the verdict now (the boss
    holds, the crown was not decided) and pays the places."""
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    world.evals = {A: world.vectors[A], B: world.vectors[B]}
    world.candidates = {h: {"hotkey": h, "repo": "r", "gates_passed": None, "gates": None} for h in (A, B)}
    _store_terms(world, A, B)
    state = await final.final_state(TID, [A, B], config.psql_db)
    assert state["evaluated"] == [A, B] and state["verdict"] is None
    text = await final.conclude_final_by_operator(TID, [A, B], config)
    assert world.verdict["winner_hotkey"] is None and world.verdict["champion_hotkey"] == C and text
    assert world.payouts == [(1, C, FIRST), (2, A, SECOND)]
    with pytest.raises(final.FinalOperatorError, match="already recorded"):
        await final.conclude_final_by_operator(TID, [A, B], config)


async def test_an_operator_conclusion_in_week_one_crowns_the_evaluated_challenger(monkeypatch):
    world = World(None)
    config = world.install(monkeypatch)
    world.evals = {B: world.vectors[B]}  # A never got evaluated
    world.candidates = {B: {"hotkey": B, "repo": "r", "gates_passed": None, "gates": None}}
    _store_terms(world, B)
    await final.conclude_final_by_operator(TID, [A, B], config)
    assert world.verdict["winner_hotkey"] == B and world.verdict["week_one"]
    assert world.payouts == [(1, B, FIRST), (2, A, SECOND)]


async def test_an_operator_cannot_conclude_while_a_finalists_terms_are_missing_but_may_drop_it(monkeypatch):
    """A's terms are stored, B's held-out maths eval is still retrying. A conclude would rank A's
    term total against B's nothing, so it is refused; terms-drop takes B out and the final concludes on A alone."""
    from ops.tools.side_tournament import final_operator

    world = World(None)
    config = world.install(monkeypatch)
    world.evals = {A: world.vectors[A], B: world.vectors[B]}
    world.candidates = {h: {"hotkey": h, "repo": "r", "gates_passed": None, "gates": None} for h in (A, B)}
    _store_terms(world, A, total=0.3)
    state = await final.final_state(TID, [A, B], config.psql_db)
    assert state["terms"]["stored"] == [A] and state["terms"]["missing"] == [B]
    with pytest.raises(final.FinalOperatorError, match=f"score terms of {B}.*terms-drop"):
        await final.conclude_final_by_operator(TID, [A, B], config)
    assert world.verdict is None

    async def round_result(tid, n, db):
        return {"advanced_hotkeys": [A, B]}

    monkeypatch.setattr(final.side_sql, "get_side_round_result", round_result)
    with pytest.raises(SystemExit, match="not a player"):
        await final_operator.run("terms-drop", TID, "x", config.psql_db, hotkey="5Nobody", round_number=4)
    out = await final_operator.run("terms-drop", TID, "its eval pod never starts", config.psql_db, hotkey=B, round_number=4)
    assert "dropped by an operator" in out
    state = await final.final_state(TID, [A, B], config.psql_db)
    assert state["evaluated"] == [A] and state["terms"]["dropped"] == {B: "its eval pod never starts"}
    await final.conclude_final_by_operator(TID, [A, B], config)
    assert world.verdict["winner_hotkey"] == A and "dropped by an operator" in world.verdict["verdict_text"]


async def test_terms_drop_refuses_a_player_whose_terms_are_stored_unless_forced(monkeypatch):
    """A wrong --hotkey on a measured finalist does not cut it; --force does."""
    from ops.tools.side_tournament import final_operator

    world = World(None)
    config = world.install(monkeypatch)
    world.evals = {A: world.vectors[A], B: world.vectors[B]}
    world.candidates = {h: {"hotkey": h, "repo": "r", "gates_passed": None, "gates": None} for h in (A, B)}
    _store_terms(world, A, total=0.3)

    async def round_result(tid, n, db):
        return {"advanced_hotkeys": [A, B]}

    monkeypatch.setattr(final.side_sql, "get_side_round_result", round_result)
    with pytest.raises(SystemExit, match="terms are stored.*--force"):
        await final_operator.run("terms-drop", TID, "typo", config.psql_db, hotkey=A, round_number=4)
    assert (await final.final_state(TID, [A, B], config.psql_db))["terms"]["stored"] == [A]
    out = await final_operator.run("terms-drop", TID, "on purpose", config.psql_db, hotkey=A, round_number=4, force=True)
    assert "dropped by an operator" in out
    assert (await final.final_state(TID, [A, B], config.psql_db))["terms"]["dropped"] == {A: "on purpose"}


async def test_terms_drop_refuses_a_hotkey_that_is_not_an_entrant_of_the_round(monkeypatch):
    """A mistyped --hotkey (no test vector in the round) is refused without --force, and nothing is dropped; a real
    entrant still missing its terms is dropped as usual."""
    from ops.tools.side_tournament import final_operator

    world = World(None)
    config = world.install(monkeypatch)
    world.evals = {A: world.vectors[A], B: world.vectors[B]}
    world.candidates = {h: {"hotkey": h, "repo": "r", "gates_passed": None, "gates": None} for h in (A, B)}
    _store_terms(world, A, total=0.3)

    async def round_result(tid, n, db):
        return {"advanced_hotkeys": [A, B]}

    monkeypatch.setattr(final.side_sql, "get_side_round_result", round_result)
    typo = B[:-1] + ("x" if B[-1] != "x" else "y")
    with pytest.raises(SystemExit, match=f"{typo} has no test vector in round 4: not an entrant"):
        await final_operator.run("terms-drop", TID, "typo", config.psql_db, hotkey=typo, round_number=4)
    with pytest.raises(SystemExit, match="not an entrant"):  # --force never makes a stranger droppable either
        await final_operator.run("terms-drop", TID, "typo", config.psql_db, hotkey=typo, round_number=4, force=True)
    state = await final.final_state(TID, [A, B], config.psql_db)
    assert state["terms"]["dropped"] == {} and state["terms"]["missing"] == [B] and state["terms"]["stored"] == [A]
    out = await final_operator.run("terms-drop", TID, "pod never starts", config.psql_db, hotkey=B, round_number=4)
    assert "dropped by an operator" in out


async def test_the_final_step_leaves_a_finalist_dropped_at_its_terms_out_of_the_ranking(monkeypatch):
    """An operator dropped A at its terms (final_operator terms-drop): the final ranks the others, A is named absent."""
    world = World(None)
    config = world.install(monkeypatch)
    world.benchmark_rows.append(
        dict(
            hotkey=A, round_number=4, benchmark=round_terms.SCORE_TERMS_BENCHMARK,
            details={round_terms.DROPPED_KEY: "held", "term_total": 0.0, "terms": {}},
        )
    )  # fmt: skip
    assert (await _drive(world, config))[-1] is True
    assert world.verdict["winner_hotkey"] != A and "dropped by an operator: held" in world.verdict["verdict_text"]


async def test_an_operator_cannot_conclude_without_an_evaluated_finalist_or_over_a_pending_hold(monkeypatch):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    with pytest.raises(final.FinalOperatorError, match="use fail"):
        await final.conclude_final_by_operator(TID, [A, B], config)
    world.evals = {A: world.vectors[A]}
    world.candidates = {A: {"hotkey": A, "repo": "r", "gates_passed": False, "gates": {"crown_hold": {"status": "pending"}}}}
    with pytest.raises(final.FinalOperatorError, match="crown_hold"):
        await final.conclude_final_by_operator(TID, [A, B], config)
    assert world.verdict is None


async def test_an_operator_can_neither_conclude_nor_fail_while_a_benchmark_run_is_live(monkeypatch):
    """A benchmark is never stopped before it is done: a running Runpod shard or a live Lium pod refuses both commands."""
    from validator.side_tournament import lium

    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    world.evals = {A: world.vectors[A]}
    world.candidates = {A: {"hotkey": A, "repo": "r", "gates_passed": None, "gates": None}}
    _store_terms(world, A)
    world.running_shards = [{"round_number": 4, "hotkey": A, "shard": 0, "deployment_id": "runpod:abc"}]
    with pytest.raises(final.FinalOperatorError, match="live.*Runpod shard eval: round 4"):
        await final.conclude_final_by_operator(TID, [A, B], config)
    world.running_shards = []
    world.live_pods = [lium.Pod(id="pod1", pod_name="cascade-crown-abc", status="RUNNING")]
    with pytest.raises(final.FinalOperatorError, match="Lium pod pod1"):
        await final.fail_final_by_operator(TID, "stuck", config)
    assert (await final.final_state(TID, [A, B], config.psql_db))["live_benchmark_runs"] == [
        "Lium pod pod1 (cascade-crown-abc, RUNNING)"
    ]
    assert world.verdict is None
    world.live_pods = []  # the run finished (its node deleted): the operator may act
    await final.conclude_final_by_operator(TID, [A, B], config)
    assert world.verdict is not None


async def test_a_running_rule_cost_audit_shard_does_not_hold_the_operator(monkeypatch):
    """The round 1 winner's rule-cost audit is information only: its running shard never refuses an operator command."""
    from validator.side_tournament import gates

    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    world.evals = {A: world.vectors[A]}
    world.candidates = {A: {"hotkey": A, "repo": "r", "gates_passed": None, "gates": None}}
    _store_terms(world, A)
    key = gates.gate_key(round_terms.RULE_COST_ROUND, round_terms.RULE_COST_BENCHMARK)
    world.running_shards = [{"round_number": key, "hotkey": A, "shard": 0, "deployment_id": "runpod:abc"}]
    assert (await final.final_state(TID, [A, B], config.psql_db))["live_benchmark_runs"] == []
    await final.conclude_final_by_operator(TID, [A, B], config)
    assert world.verdict is not None


async def test_an_operator_lists_and_drops_only_the_shard_rows_no_live_deployment_backs(monkeypatch):
    """A running shard row nothing polls holds its GPUs and blocks conclude/fail/retry: release-shards drops it, but only
    when its deployment is provably gone and the row is older than the ghost grace (or it never got one and is old); a
    live or unlisted deployment's row stays, and so does a fresh row whose deployment is not listed: a job between
    attempts (or just stamping its id before creating the deployment) still owns it."""
    import datetime

    from ops.tools.side_tournament import final_operator
    from validator.evaluation import reconcile
    from validator.evaluation.runpod import encode_runpod_deployment_id

    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    now = datetime.datetime.now(datetime.timezone.utc)
    gone, live = encode_runpod_deployment_id("gone"), encode_runpod_deployment_id("live")
    between = encode_runpod_deployment_id("between-attempts")
    old = now - datetime.timedelta(minutes=10)
    world.running_shards = [
        {"round_number": 4, "hotkey": A, "shard": 0, "deployment_id": gone, "updated_at": old},
        {"round_number": 4, "hotkey": A, "shard": 1, "deployment_id": live, "updated_at": now},
        {"round_number": 4, "hotkey": B, "shard": 0, "deployment_id": "basilica-x", "updated_at": now},  # not listed
        {"round_number": 4, "hotkey": B, "shard": 1, "deployment_id": None, "updated_at": now - datetime.timedelta(hours=3)},
        {"round_number": 4, "hotkey": B, "shard": 2, "deployment_id": None, "updated_at": now},  # launching
        {"round_number": 4, "hotkey": B, "shard": 3, "deployment_id": between, "updated_at": now - datetime.timedelta(seconds=9)},
    ]
    listing = reconcile.LiveListing([reconcile.LiveDeployment(live, now)], {live}, False, True)
    dropped_calls = []

    async def drop(tid, r, hotkey, shard, deployment_id, _):
        dropped_calls.append((hotkey, shard, deployment_id))
        world.running_shards = [
            row
            for row in world.running_shards
            if (row["hotkey"], row["shard"], row["deployment_id"]) != (hotkey, shard, deployment_id)
        ]
        return True

    async def list_live():
        return listing

    async def round_result(tid, r, _):
        return None

    monkeypatch.setattr(final.side_sql, "get_side_round_result", round_result)
    monkeypatch.setattr(final.side_sql, "drop_stale_side_eval_shard", drop)
    monkeypatch.setattr(reconcile, "list_live_eval_deployments", list_live)
    rows = await final.shard_rows(TID, config.psql_db)
    assert [(r["hotkey"], r["shard"], r["stale"]) for r in rows] == [
        (A, 0, True),
        (A, 1, False),
        (B, 0, False),
        (B, 1, True),
        (B, 2, False),
        (B, 3, False),
    ]
    assert json.loads(await final_operator.run("shards", TID, "", config.psql_db))[0]["stale"] is True
    out = await final_operator.run("release-shards", TID, "", config.psql_db)
    assert out.startswith("2 stale running shard rows dropped")
    assert dropped_calls == [(A, 0, gone), (B, 1, None)]
    assert [(r["hotkey"], r["shard"]) for r in world.running_shards] == [(A, 1), (B, 0), (B, 2), (B, 3)]


@pytest.mark.parametrize("previous", [PREVIOUS, None], ids=["week-2", "week-1"])
async def test_an_operator_fails_a_final_with_no_winner_and_no_payout(monkeypatch, previous):
    world = World(previous)
    config = world.install(monkeypatch)
    text = await final.fail_final_by_operator(TID, "the trainers are gone", config)
    assert world.verdict["winner_hotkey"] is None and world.payouts == []
    assert world.verdict["champion_hotkey"] == (C if previous else None) and "the trainers are gone" in text


async def test_the_operator_cli_concludes_and_leaves_the_completion_to_the_sign_off(monkeypatch):
    from ops.tools.side_tournament import final_operator

    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    world.evals = {A: world.vectors[A]}
    world.candidates = {A: {"hotkey": A, "repo": "r", "gates_passed": None, "gates": None}}
    _store_terms(world, A)
    statuses = []

    async def round_result(tid, n, db):
        assert n == 2
        return {"advanced_hotkeys": [A, B]}

    async def update_status(tid, status, db):
        statuses.append((tid, status))

    monkeypatch.setattr(final.side_sql, "get_side_round_result", round_result)
    monkeypatch.setattr(final.tournament_sql, "update_tournament_status", update_status)
    shown = json.loads(await final_operator.run("show", TID, "", config.psql_db))
    assert shown["finalists"] == [A, B] and shown["evaluated"] == [A]
    out = await final_operator.run("conclude", TID, "", config.psql_db)
    assert "waits for the sign-off" in out and statuses == [] and world.verdict  # the sign-off completes it
    with pytest.raises(SystemExit, match="already recorded"):
        await final_operator.run("fail", TID, "x", config.psql_db)


@pytest.mark.asyncio
async def test_an_operator_retry_resets_parked_benchmarks_and_can_rerun_tb2(monkeypatch, in_memory_benchmark_attempts):
    from validator.side_tournament import lium

    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    in_memory_benchmark_attempts[(TID, 4, 4001, "gate:org/boss@r")] = {"failures": 6, "parked": "failed 6 times"}
    sha = "ab" * 32
    held_crown = {"status": lium.BENCHMARKS_HELD, "job_sha256": sha, "lium_executor": "e-held"}
    tb2_run = {"repo": "org/x", "revision": "r", "task_ids": ["t1", "t2"], "node": {"executor_id": "e-tb2", "host": "h"}}
    world.benchmark_rows = [
        {"benchmark": lium.CROWN_STATUS_BENCHMARK, "hotkey": "gate:x@r", "details": held_crown},
        {"benchmark": "tb2", "hotkey": "gate:x@r", "details": tb2_run, "round_number": final.SIDE_FINAL_ROUND_NUMBER},
        {"benchmark": "tb2_verify", "hotkey": "gate:x@r", "details": {"status": "held"}},
    ]
    crown_name, tb2_name = lium._crown_pod_name(sha), lium.tb2_pod_name("org/x", "r", ["t1", "t2"])
    world.rentals.records[crown_name] = {"failed_executors": ["e-setup-failed"], "last_executor_id": "e-held"}
    world.rentals.records["cascade-other"] = {"failed_executors": ["e-hub-down"]}
    prefix = lium.bucket_prefix(TID, "gate:x@r")
    world.bucket[prefix + lium.RESULTS_FILE] = '{"held": true}'
    shown = await final.final_state(TID, [A, B], config.psql_db)
    assert shown["benchmark_attempts"][0]["parked"] and {r["benchmark"] for r in shown["benchmark_status"]} == {
        lium.CROWN_STATUS_BENCHMARK,
        "tb2_verify",
    }
    written = {}

    async def set_status(tid, r, label, details, db):
        written[label] = details

    monkeypatch.setattr(lium, "_set_status", set_status)
    world.live_pods = [SimpleNamespace(id="pod1", pod_name="cascade-tb2-x", status="RUNNING")]
    with pytest.raises(final.FinalOperatorError, match="live"):
        await final.retry_final_benchmarks(TID, config)
    world.live_pods = []
    text = await final.retry_final_benchmarks(TID, config, rerun_tb2=True)
    assert "2 TB2 rows dropped" in text and written == {"gate:x@r": written["gate:x@r"]}
    # the failed-node lists are cleared; the nodes whose results were held stay excluded
    assert "cleared on 2 Lium rental records" in text and "e-tb2" in text
    assert all(not record.get("failed_executors") for record in world.rentals.records.values())
    assert world.rentals.records[crown_name]["held_executors"] == ["e-held"]
    assert world.rentals.records[tb2_name]["held_executors"] == ["e-tb2"]
    # the held results are moved aside: no later step reads them without a person
    assert prefix + lium.RESULTS_FILE not in world.bucket
    assert [text for path, text in world.bucket.items() if path.startswith(prefix + "held-")] == ['{"held": true}']
    assert in_memory_benchmark_attempts[(TID, 4, 4001, "gate:org/boss@r")]["failures"] == 0
    assert "parked" not in in_memory_benchmark_attempts[(TID, 4, 4001, "gate:org/boss@r")]


@pytest.mark.asyncio
async def test_an_operator_retry_keeps_a_dropped_finalist_out_unless_asked(monkeypatch, in_memory_benchmark_attempts):
    world = World(PREVIOUS)
    config = world.install(monkeypatch)
    world.candidates[B] = {"hotkey": B, "repo": "org/b", "gates_passed": None, "gates": None}
    rnd = final.SIDE_FINAL_ROUND_NUMBER
    own, ours = (TID, rnd, rnd, final.final_eval_label(A)), (TID, rnd, rnd, final.final_eval_infra_label(B))
    in_memory_benchmark_attempts[own] = {"failures": final.FINAL_EVAL_ATTEMPTS}
    in_memory_benchmark_attempts[ours] = {"failures": 5}
    await final.retry_final_benchmarks(TID, config)
    assert in_memory_benchmark_attempts[own]["failures"] == final.FINAL_EVAL_ATTEMPTS  # A stays out
    assert in_memory_benchmark_attempts[ours]["failures"] == 0  # our faults are reset
    await final.retry_final_benchmarks(TID, config, rerun_final_evals=True)
    assert in_memory_benchmark_attempts[own]["failures"] == 0
