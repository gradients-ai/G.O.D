"""The side tournament driver: each stage transition, idempotency, restart, holds and drops, and the off switch.

The database is an in-memory world patched in for the sql helpers; the stage modules that need the network, a GPU or the
bucket are replaced by fakes that write to the same world. Every step builds its state from the world, as after a restart.
"""

import asyncio
import json
import sys
import uuid
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from types import SimpleNamespace

import pytest

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
from core.models.tournament_models import TournamentType
from validator.side_tournament import copy_stage
from validator.side_tournament import driver
from validator.side_tournament import enrol
from validator.side_tournament import evals
from validator.side_tournament import pool
from validator.side_tournament import reveal
from validator.side_tournament import review
from validator.side_tournament import rounds
from validator.tournament.models import TournamentStatus
from validator.tournament.models import generate_round_id


TID = "tourn-1"
CREATED = datetime(2026, 12, 1, tzinfo=timezone.utc)
DEADLINE = driver.enrol_deadline(CREATED)
AFTER = DEADLINE + timedelta(minutes=1)
A, B, C = "hotkey-a", "hotkey-b", "hotkey-c"
N_QUESTIONS = 5200


def rid(n):
    return generate_round_id(TID, n)


QUESTIONS = [
    pool.Candidate(id=f"q{i}", prompt=f"What is {i} plus {i * 7} in the sum of things number {i}?", answer=str(i * 8))
    for i in range(N_QUESTIONS)
]


class World:
    def __init__(self):
        self.status = TournamentStatus.ACTIVE
        self.submissions: dict[str, dict] = {}
        self.pool: list[dict] = []
        self.pool_drawn_at = None
        self.objects: dict[str, bytes] = {}
        self.tasks: dict[str, str] = {}  # round id -> task id
        self.players: dict[str, list[str]] = {}  # task id -> hotkeys
        self.training: dict[str, dict[str, str]] = {}
        self.evaluations: dict[str, list[dict]] = {}
        self.evals: dict[int, list[dict]] = {}
        self.evals_at: dict[int, datetime] = {}
        self.vectors: dict[int, dict[str, list[float]]] = {}
        self.answers_urls: dict[tuple[str, str], str] = {}
        self.round_status: dict[str, str] = {}
        self.calls: list[str] = []
        self.reveal_blocked: set[str] = set()
        self.unreadable: set[str] = set()
        self.review_status: dict[str, str] = {}
        self.final_calls: list[tuple[str, list[str]]] = []
        self.final_done = False
        self.embed_available = True
        self.embed_flags: dict[str, list[str]] = {}
        self.rollouts: dict[str, list[str]] = {}  # public rollouts per question id
        self.rollouts_fail = False
        self.eval_sets: dict[int, list[list[str]]] = {}  # eval key -> plan (extensions only here)
        self.ext_scores = None  # (hotkey, n questions) -> an extension vector

    def add(self, hotkey, answers):
        raw = json.dumps(answers).encode()
        self.submissions[hotkey] = dict(
            tournament_id=TID, hotkey=hotkey, repo="r", commit_hash="c" * 40, answers_sha256="0" * 64, answers_url="https://x/a.json",
            committed_at=CREATED, answers_object_key=None, revealed_at=None, rejected_at=None, rejected_reason=None,
            rows_submitted=None, rows_dropped_pool=None, rows_dropped_scan=None, rows_dropped_clean=None,
            code_review=None, code_review_reason=None, cleaned_at=None, scanned_at=None,
            copy_checked_at=None, copy_check=None,
        )  # fmt: skip
        self.objects[f"pending/{hotkey}"] = raw

    def settle_round(self, n, vectors):
        task_id = self.tasks[rid(n)] if rid(n) in self.tasks else None
        assert task_id
        self.training[task_id] = {h: "success" for h in self.players[task_id]}
        self.evaluations[task_id] = [{"hotkey": h, "evaluation_status": "success"} for h in self.players[task_id]]
        self.vectors[n] = vectors


def _good_answers():
    return [{"id": f"q{i}", "completion": f"The answer for item {i} is derived by plain steps"} for i in range(0, N_QUESTIONS, 3)]


@pytest.fixture
def world(monkeypatch):
    w = World()
    now_holder = SimpleNamespace(now=AFTER)
    w.clock = now_holder
    config = SimpleNamespace(psql_db=object(), discord_url=None, keypair=None)
    w.config = config

    async def get_tournament(tid, db):
        return SimpleNamespace(
            tournament_id=tid, tournament_type=TournamentType.AFFINE_ANSWERS, status=w.status, created_at=CREATED
        )

    async def get_by_status(status, db):
        return [SimpleNamespace(tournament_id=TID, tournament_type=TournamentType.AFFINE_ANSWERS)] if status == w.status else []

    async def activate(tid, db):
        w.calls.append("activate")
        w.status = TournamentStatus.ACTIVE
        return True

    async def update_status(tid, status, db):
        w.status = TournamentStatus(status)

    async def get_tasks(round_id, db):
        return [SimpleNamespace(task_id=w.tasks[round_id])] if round_id in w.tasks else []

    async def update_round_status(round_id, status, db):
        w.round_status[round_id] = getattr(status, "value", status)

    async def training_status(task_id, db):
        return w.training.get(task_id, {})

    async def eval_rows(task_id, db):
        return w.evaluations.get(str(task_id), [])

    async def set_answers_url(task_id, hotkey, url, db):
        w.answers_urls[(task_id, hotkey)] = url

    async def get_subs(tid, db):
        return [dict(s) for s in w.submissions.values()]

    async def get_pool(tid, db, split=None):
        return [dict(r) for r in w.pool if split is None or r["split"] == split]

    async def drawn_at(tid, db):
        return w.pool_drawn_at

    async def insert_pool(tid, seed, build_id, rows, db):
        w.pool = [dict(question_id=q, split=s, build_id=build_id, seed=seed) for q, s in rows]
        w.pool_drawn_at = w.clock.now

    async def reject(tid, hotkey, reason, db):
        w.submissions[hotkey].update(rejected_at=w.clock.now, rejected_reason=reason)

    async def mark_cleaned(tid, hotkey, dropped_pool, dropped_clean, db):
        w.submissions[hotkey].update(cleaned_at=w.clock.now, rows_dropped_pool=dropped_pool, rows_dropped_clean=dropped_clean)

    async def mark_scanned(tid, hotkey, dropped_scan, db):
        w.submissions[hotkey].update(scanned_at=w.clock.now, rows_dropped_scan=dropped_scan)

    async def record_copy_check(tid, results, holds, db):
        w.calls.append("copy_check")
        for hotkey, result in results.items():
            w.submissions[hotkey].update(copy_checked_at=w.clock.now, copy_check=result)
        for hotkey, reason in holds.items():
            if w.submissions[hotkey]["code_review"] == "clean":  # the same condition as the real UPDATE
                w.submissions[hotkey].update(code_review="needs_review", code_review_reason=reason)

    async def fake_rollout_chunks(config, build_id, ids):
        w.calls.append(f"rollouts:{build_id}")
        if w.rollouts_fail:
            raise OSError("train file unavailable")
        return iter([{q: t for q, t in w.rollouts.items() if q in ids}] if w.rollouts else [])

    async def evaluated_at(tid, n, db):
        return w.evals_at.get(n)

    async def get_side_evals(tid, n, db):
        return w.evals.get(n, [])

    async def get_eval_sets(tid, key, db):
        return [dict(shard=i, question_ids=ids) for i, ids in enumerate(w.eval_sets.get(key, []))]

    async def replace_eval_sets(tid, key, plan, set_hash, db, task_id=None):
        w.calls.append(f"plan:{key}:{task_id}")
        w.eval_sets[key] = plan

    for module, name, fn in [
        (tournament_sql, "get_tournament", get_tournament),
        (tournament_sql, "get_tournaments_with_status", get_by_status),
        (tournament_sql, "activate_pending_tournament", activate),
        (tournament_sql, "update_tournament_status", update_status),
        (tournament_sql, "get_tournament_tasks", get_tasks),
        (tournament_sql, "update_round_status", update_round_status),
        (tournament_sql, "get_training_status_for_task", training_status),
        (task_sql, "get_task_evaluation_rows", eval_rows),
        (task_sql, "set_answers_url", set_answers_url),
        (side_sql, "get_side_submissions", get_subs),
        (side_sql, "get_side_pool", get_pool),
        (side_sql, "get_side_pool_drawn_at", drawn_at),
        (side_sql, "insert_side_pool", insert_pool),
        (side_sql, "mark_side_submission_rejected", reject),
        (side_sql, "mark_side_submission_cleaned", mark_cleaned),
        (side_sql, "mark_side_submission_scanned", mark_scanned),
        (copy_stage, "record_side_copy_check", record_copy_check),
        (driver, "load_rollout_chunks", fake_rollout_chunks),
        (side_sql, "get_side_evals", get_side_evals),
        (side_sql, "get_side_round_evaluated_at", evaluated_at),
        (side_sql, "get_side_eval_sets", get_eval_sets),
        (side_sql, "replace_side_eval_sets", replace_eval_sets),
    ]:
        monkeypatch.setattr(module, name, fn)

    async def fake_enrol(tid, config, db, deadline, now=None):
        w.calls.append("enrol")

    async def fake_reveal(tid, db, deadline, now=None):
        w.calls.append("reveal")
        for hotkey, s in w.submissions.items():
            if s["revealed_at"] or s["rejected_at"] or hotkey in w.reveal_blocked:
                continue
            raw = w.objects[f"pending/{hotkey}"]
            key = reveal.raw_object_key(tid, hotkey)
            w.objects[key] = raw
            s.update(revealed_at=w.clock.now, answers_object_key=key, rows_submitted=len(json.loads(raw)))

    async def fake_upload(tid, hotkey, cleaned, db):
        w.calls.append(f"upload:{hotkey}")
        w.objects[reveal.cleaned_object_key(tid, hotkey)] = json.dumps(cleaned).encode()
        return 0

    async def fake_review(tid, db, discord_url=None, reviewer=None):
        w.calls.append("review")
        for hotkey, s in w.submissions.items():
            if s["rejected_at"] or s["code_review"]:
                continue
            s["code_review"] = w.review_status.get(hotkey, "clean")

    async def fake_load(config, build_id=None):
        w.calls.append("load_pool_source")
        return driver.PoolSource(build_id=7, candidates=QUESTIONS, train_ids={c.id for c in QUESTIONS})

    async def fake_read(key):
        if key in w.unreadable or any(h in key and h in w.unreadable for h in w.submissions):
            raise OSError("bucket down")
        return w.objects[key]

    async def fake_embed(tid, hotkey, rows, pool_questions, db=None):
        if not w.embed_available:
            raise driver.EmbeddingScanUnavailable("no gpu")
        return w.embed_flags.get(hotkey, [])

    async def fake_create(tid, n, hotkeys, config):
        w.calls.append(f"create:{n}:{','.join(hotkeys)}")
        round_id = generate_round_id(tid, n)
        task_id = str(uuid.UUID(int=n))
        w.tasks[round_id] = task_id
        w.players[task_id] = list(hotkeys)
        w.training[task_id] = {h: "training" for h in hotkeys}
        return rounds.SideRoundTask(round_id=round_id, task=SimpleNamespace(task_id=task_id), players={h: None for h in hotkeys})

    async def fake_collect(tid, n, db):
        w.calls.append(f"collect:{n}")
        w.evals[n] = [{"hotkey": h} for h in w.vectors[n]]
        w.evals_at[n] = w.clock.now

    async def fake_vectors(tid, n, db):
        return w.vectors.get(n, {})

    async def fake_final(tid, finalists, config):
        w.final_calls.append((tid, list(finalists)))
        return w.final_done

    monkeypatch.setattr(enrol, "enrol_side_tournament", fake_enrol)
    monkeypatch.setattr(reveal, "reveal_side_tournament", fake_reveal)
    monkeypatch.setattr(reveal, "upload_cleaned_answers", fake_upload)
    monkeypatch.setattr(review, "review_side_submissions", fake_review)
    monkeypatch.setattr(driver, "load_pool_source", fake_load)

    async def fake_pin(config, build_id):
        w.calls.append(f"pin:{build_id}")

    monkeypatch.setattr(driver, "pin_build", fake_pin)
    monkeypatch.setattr(driver, "read_object", fake_read)
    monkeypatch.setattr(driver, "run_embedding_scan_job", fake_embed)
    monkeypatch.setattr(rounds, "create_side_round_task", fake_create)
    monkeypatch.setattr(evals, "collect_round_evals", fake_collect)
    monkeypatch.setattr(evals, "get_round_vectors", fake_vectors)
    monkeypatch.setattr(driver, "async_minio_client", SimpleNamespace(get_public_url=lambda bucket, key: f"https://s3/{key}"))
    monkeypatch.setitem(sys.modules, "validator.side_tournament.final", SimpleNamespace(run_final_step=fake_final))
    return w


async def step(w, now=None):
    return await driver.run_side_tournament_step(TID, w.config, now or w.clock.now)


async def run_until_stable(w, limit=30):
    stages = []
    for _ in range(limit):
        stage = await step(w)
        stages.append(stage)
        if len(stages) > 1 and stages[-1] == stages[-2]:
            break
    return stages


def vec(*values):
    return list(values)


async def test_pending_tournament_is_activated_and_enrols_before_the_deadline(world):
    world.status = TournamentStatus.PENDING
    assert await step(world, DEADLINE - timedelta(hours=1)) == "enrol"
    assert world.calls == ["activate", "enrol"]
    assert world.status == TournamentStatus.ACTIVE
    assert await step(world, DEADLINE - timedelta(minutes=5)) == "enrol"
    assert world.calls.count("reveal") == 0 and not world.pool


async def test_reveal_after_the_deadline_and_pool_only_after_the_last_reveal(world):
    world.add(A, _good_answers())
    world.add(B, _good_answers())
    world.reveal_blocked = {B}
    assert await step(world) == "reveal"
    assert world.submissions[A]["revealed_at"] and not world.submissions[B]["revealed_at"]
    assert not world.pool and "load_pool_source" not in world.calls
    world.reveal_blocked = set()
    assert await step(world) == "pool"
    assert {r["split"] for r in world.pool} == set(pool.POOL_SPLITS) and len(world.pool) == pool.POOL_SIZE
    assert {r["build_id"] for r in world.pool} == {7}


async def test_unrevealed_entrant_is_rejected_after_the_grace_and_the_others_go_on(world):
    world.add(A, _good_answers())
    world.add(B, _good_answers())
    world.reveal_blocked = {B}
    late = DEADLINE + timedelta(hours=driver.SIDE_REVEAL_GRACE_HOURS, minutes=1)
    world.clock.now = late
    assert await step(world) == "pool"
    assert world.submissions[B]["rejected_at"] and "not revealed" in world.submissions[B]["rejected_reason"]
    assert world.submissions[A]["revealed_at"]


async def test_no_entrant_completes_the_tournament(world):
    assert await step(world) == "empty"
    assert world.status == TournamentStatus.COMPLETED


async def test_pool_is_drawn_once(world):
    world.add(A, _good_answers())
    assert await step(world) == "pool"
    first = [dict(r) for r in world.pool]
    await step(world)
    assert world.pool == first
    assert world.calls.count("load_pool_source") >= 1
    assert any(c.startswith("pin:") for c in world.calls)


async def test_clean_records_drops_and_stores_cleaned_answers(world):
    answers = _good_answers() + [
        {"id": "q0", "completion": "second solution"},  # second row of an id: kept
        {"id": "nope", "completion": "unknown id"},
        {"id": "q1", "completion": "A" * 300},  # blob (q1 may also be in the pool)
        {"bad": "row"},
    ]
    world.add(A, answers)
    await step(world)  # pool
    await step(world)  # clean + scan + review + round 1
    s = world.submissions[A]
    assert s["cleaned_at"] and s["scanned_at"]
    pool_ids = {r["question_id"] for r in world.pool}
    in_pool = sum(1 for a in answers if isinstance(a.get("id"), str) and a["id"] in pool_ids)
    assert s["rows_dropped_pool"] == in_pool and s["rows_dropped_pool"] > 0
    assert s["rows_dropped_clean"] >= 2
    cleaned = json.loads(world.objects[reveal.cleaned_object_key(TID, A)])
    assert cleaned and all(row["id"] not in pool_ids for row in cleaned)
    if "q0" not in pool_ids:
        assert [row["completion"] for row in cleaned if row["id"] == "q0"][-1] == "second solution"


async def test_scan_drops_smuggled_rows_and_records_the_count(world):
    world.add(A, _good_answers())
    await step(world)
    # smuggle: a completion that repeats a pool question verbatim, plus an embedding-flagged row
    pool_ids = sorted(r["question_id"] for r in world.pool)
    kept_ids = [c.id for c in QUESTIONS if c.id not in set(pool_ids)]
    smuggled = next(c for c in QUESTIONS if c.id == pool_ids[0])
    world.objects["pending/x"] = b""
    answers = [
        {"id": kept_ids[0], "completion": f"Here you go: {smuggled.prompt} and then {smuggled.prompt}"},
        {"id": kept_ids[1], "completion": "ok fine"},
        {"id": kept_ids[2], "completion": "para"},
        {"id": kept_ids[0], "completion": "an honest second row of the smuggled id"},
    ]
    raw = json.dumps(answers).encode()
    world.objects[reveal.raw_object_key(TID, A)] = raw
    world.embed_flags[A] = ["2"]  # the embedding job sees row positions, not question ids
    await step(world)
    s = world.submissions[A]
    assert s["rows_dropped_scan"] == 2
    final = json.loads(world.objects[reveal.cleaned_object_key(TID, A)])
    assert [r["id"] for r in final] == [kept_ids[1], kept_ids[0]]  # one smuggled row never drops the id's other rows
    assert final[1]["completion"] == "an honest second row of the smuggled id"


async def test_embedding_scan_unavailable_fails_closed_then_miner_is_dropped_after_the_grace(world):
    world.add(A, _good_answers())
    world.add(B, _good_answers())
    world.embed_available = False
    await step(world)  # pool
    assert await step(world) == "prepare"
    assert not world.submissions[A]["scanned_at"] and world.submissions[A]["cleaned_at"]
    world.clock.now = AFTER + timedelta(hours=driver.SIDE_STAGE_GRACE_HOURS, minutes=1)
    assert await step(world) == "empty"  # nobody was scanned: nobody plays
    assert world.submissions[A]["rejected_at"]


async def test_a_miner_failing_clean_drops_out_without_blocking_the_others(world):
    world.add(A, _good_answers())
    world.add(B, _good_answers())
    await step(world)  # pool
    world.unreadable = {B}
    assert await step(world) == "prepare"  # B cannot be read yet: the others are scanned, round 1 waits for the grace
    assert world.submissions[A]["scanned_at"] and not world.submissions[B]["cleaned_at"]
    world.clock.now = AFTER + timedelta(hours=driver.SIDE_STAGE_GRACE_HOURS, minutes=1)
    assert await step(world) == "round1-created"
    assert world.submissions[B]["rejected_at"]
    assert world.calls[-2].startswith(f"create:1:{A}") or f"create:1:{A}" in world.calls


async def test_needs_review_holds_that_miner_only(world):
    for h in (A, B, C):
        world.add(h, _good_answers())
    world.review_status = {B: "needs_review"}
    await step(world)  # pool
    assert await step(world) == "round1-created"
    create = next(c for c in world.calls if c.startswith("create:1"))
    assert set(create.split(":")[2].split(",")) == {A, C}
    assert world.submissions[B]["code_review"] == "needs_review"


async def test_review_hold_window_delays_round_one(world, monkeypatch):
    monkeypatch.setattr(driver, "SIDE_REVIEW_HOLD_HOURS", 4.0)
    for h in (A, B):
        world.add(h, _good_answers())
    world.review_status = {B: "needs_review"}
    await step(world)
    assert await step(world) == "prepare"
    world.submissions[B]["code_review"] = "rejected"  # the operator skipped the flag
    assert await step(world) == "round1-created"
    assert {A, B} == set(next(c for c in world.calls if c.startswith("create:1")).split(":")[2].split(","))


async def test_excluded_miner_is_out_and_does_not_hold_the_others(world):
    for h in (A, B):
        world.add(h, _good_answers())
    world.review_status = {B: "accepted"}
    await step(world)
    assert await step(world) == "round1-created"
    assert f"create:1:{A}" in world.calls


async def test_full_run_through_the_rounds_to_the_final_and_idempotent_steps(world):
    hotkeys = ["h1", "h2", "h3", "h4"]
    for h in hotkeys:
        world.add(h, _good_answers())
    assert await step(world) == "pool"
    assert await step(world) == "round1-created"
    assert world.answers_urls[(world.tasks[rid(1)], "h1")].endswith(f"{TID}/h1/cleaned.json")
    assert world.round_status[rid(1)] == "active"
    # training still running: repeated steps change nothing
    assert [await step(world) for _ in range(3)] == ["round1-training"] * 3
    assert sum(c.startswith("create:1") for c in world.calls) == 1 and "collect:1" not in world.calls

    world.settle_round(1, {"h1": [1.0] * 20, "h2": [1.0] * 15 + [0.0] * 5, "h3": [0.0] * 20, "h4": [0.0] * 20})
    assert await step(world) == "round1-evals"
    assert world.round_status[rid(1)] == "completed"
    assert await step(world) == "round2-created"
    assert f"create:2:{','.join(advance_hotkeys(world, 1))}" in world.calls
    assert await step(world) == "round2-training"

    world.settle_round(2, {"h1": [1.0] * 20, "h2": [0.0] * 20})
    assert await step(world) == "round2-evals"
    assert await step(world) == "round3-created"
    world.settle_round(3, {"h1": [1.0] * 20, "h2": [0.0] * 20})
    assert await step(world) == "round3-evals"
    assert await step(world) == "final"
    assert world.final_calls == [(TID, ["h1", "h2"])]
    assert world.status == TournamentStatus.ACTIVE
    world.final_done = True
    assert await step(world) == "completed"
    assert world.status == TournamentStatus.COMPLETED
    assert sum(c.startswith("create:") for c in world.calls) == 3


def advance_hotkeys(world, n):
    from validator.side_tournament import advance

    return advance.cut_round(world.vectors[n], advance.ROUND_KEEP[n], 0.99, last_look=True).advanced


def _near_tie_round_one(n=500):
    """Ten miners whose 8th and 9th by mean are one answer apart on the round's questions."""
    import numpy as np

    base = np.random.default_rng(5).random(n) < 0.6
    vectors = {f"top{i}": (np.random.default_rng(i).random(n) < 0.97).astype(float).tolist() for i in range(7)}
    vectors["cut"] = base.astype(float).tolist()
    worse = base.copy()
    worse[np.flatnonzero(base)[:1]] = False
    vectors["next"] = worse.astype(float).tolist()
    vectors["low"] = (np.random.default_rng(9).random(n) < 0.1).astype(float).tolist()
    return vectors


async def test_an_undecided_round_one_cut_runs_an_extension_eval_then_advances(world, monkeypatch):
    from validator.side_tournament import extensions
    from validator.side_tournament import sharded_eval

    vectors = _near_tie_round_one()
    for h in vectors:
        world.add(h, _good_answers())
    assert await step(world) == "pool"
    assert await step(world) == "round1-created"
    task_id = world.tasks[rid(1)]

    loaded, ran = [], []

    async def get_task(task_uuid, db):
        return SimpleNamespace(task_id=str(task_uuid))

    async def repo_name(task_uuid, hotkey, db):
        return f"tournament-{TID}-{task_uuid}-{hotkey[:8]}"

    async def load_records(config, build_id, task, question_ids):
        loaded.append((build_id, task.task_id, list(question_ids)))
        return [{"extra": {"task_id": qid}} for qid in question_ids]

    async def run_eval(task, repo, plan, records, seed_key, ledger=None, **kwargs):
        ran.append((repo, ledger.round_number, ledger.hotkey, seed_key))
        n = sum(len(shard) for shard in plan)
        return SimpleNamespace(scores=world.ext_scores(ledger.hotkey, n))

    async def store(tid, key, hotkey, combined, db):
        world.vectors.setdefault(key, {})[hotkey] = combined.scores

    monkeypatch.setattr(task_sql, "get_task", get_task)
    monkeypatch.setattr(task_sql, "get_expected_repo_name", repo_name)
    monkeypatch.setattr(driver, "load_extension_records", load_records)
    monkeypatch.setattr(sharded_eval, "run_sharded_grpo_eval", run_eval)
    monkeypatch.setattr(sharded_eval, "store_sharded_eval", store)
    world.ext_scores = lambda h, n: [0.0 if h in ("next", "low") else 1.0] * n

    world.settle_round(1, vectors)
    assert await step(world) == "round1-evals"
    key = extensions.extension_key(1, 1)
    assert await step(world) == "round1-extension"  # undecided: 500 spare questions planned
    spare = sorted(r["question_id"] for r in world.pool if r["split"] == "spare")
    assert world.eval_sets[key] == [spare[:500]] and f"plan:{key}:{task_id}" in world.calls
    assert not ran
    assert await step(world) == "round1-extension"  # every round 1 model evaluated on them
    assert sorted(h for _, _, h, _ in ran) == sorted(vectors) and {k for _, k, _, _ in ran} == {key}
    assert loaded == [(7, task_id, spare[:500])]
    assert await step(world) == "round2-created"
    created = next(c for c in world.calls if c.startswith("create:2:")).split(":")[2].split(",")
    assert len(created) == 8 and "cut" in created and "next" not in created and "low" not in created
    assert len(ran) == 10 and sum(c.startswith("plan:") for c in world.calls) == 1  # nothing re-run or re-planned


async def test_a_failed_training_drops_that_player_only(world):
    for h in ("h1", "h2"):
        world.add(h, _good_answers())
    await step(world)
    await step(world)
    task_id = world.tasks[rid(1)]
    world.training[task_id] = {"h1": "success", "h2": "failure"}
    world.evaluations[task_id] = [{"hotkey": "h1", "evaluation_status": "success"}]
    world.vectors[1] = {"h1": [1.0] * 10}
    assert await step(world) == "round1-evals"
    assert await step(world) == "round2-created"
    assert "create:2:h1" in world.calls


async def test_restart_in_the_middle_of_a_stage_resumes_from_the_database(world):
    world.add(A, _good_answers())
    world.add(B, _good_answers())
    await step(world)  # pool
    world.unreadable = {B}
    await step(world)  # A cleaned and scanned, B not
    assert world.submissions[A]["scanned_at"] and not world.submissions[B]["cleaned_at"]
    calls_before = len(world.calls)
    world.unreadable = set()
    # a new process: nothing in memory, only the world
    assert await step(world) == "round1-created"
    assert f"create:1:{A},{B}" in world.calls
    assert not any(c == f"upload:{A}" for c in world.calls[calls_before:])  # A was not cleaned a second time


async def test_round_creation_error_is_retried_not_fatal(world, monkeypatch):
    world.add(A, _good_answers())
    await step(world)
    real = rounds.create_side_round_task

    async def broken(*args, **kwargs):
        raise rounds.SideRoundError("build moved on")

    monkeypatch.setattr(rounds, "create_side_round_task", broken)
    assert await step(world) == "round1-hold"
    monkeypatch.setattr(rounds, "create_side_round_task", real)
    assert await step(world) == "round1-created"


async def test_cycle_isolates_a_failing_tournament_and_skips_other_types(world, monkeypatch):
    seen = []

    async def boom(tid, config, now=None):
        seen.append(tid)
        raise RuntimeError("boom")

    monkeypatch.setattr(driver, "run_side_tournament_step", boom)
    await driver.run_side_tournament_cycle(world.config)  # must not raise
    assert seen == [TID]


async def test_flag_off_runs_nothing(world, monkeypatch):
    ran = []

    async def cycle(config):
        ran.append(1)

    async def stop(_):
        raise asyncio.CancelledError

    monkeypatch.setattr(driver, "run_side_tournament_cycle", cycle)
    monkeypatch.setattr(driver.asyncio, "sleep", stop)
    monkeypatch.delenv(driver.SIDE_TOURNAMENT_ENABLED_ENV, raising=False)
    assert not driver.side_tournament_enabled()
    with pytest.raises(asyncio.CancelledError):
        await driver.process_side_tournaments(world.config)
    assert ran == [] and world.calls == []
    monkeypatch.setenv(driver.SIDE_TOURNAMENT_ENABLED_ENV, "true")
    with pytest.raises(asyncio.CancelledError):
        await driver.process_side_tournaments(world.config)
    assert ran == [1]


def test_runner_registers_the_side_loop():
    import inspect

    from validator.tournament import runner

    assert "process_side_tournaments(config)" in inspect.getsource(runner.cycle)


async def test_final_is_given_up_to_an_operator_after_the_stage_deadline(world):
    world.add("h1", _good_answers())
    await step(world)
    await step(world)
    for n in (1, 2, 3):
        world.settle_round(n, {"h1": [1.0] * 10})
        await step(world)  # evals
        if n < 3:
            await step(world)  # next round
    assert await step(world) == "final"
    assert len(world.final_calls) == 1
    world.clock.now = AFTER + timedelta(hours=driver.SIDE_FINAL_STAGE_HOURS, minutes=1)
    assert await step(world) == "final-needs-operator"
    assert len(world.final_calls) == 1 and world.status == TournamentStatus.ACTIVE


# --- The copy check ---------------------------------------------------------------------------------------------------------


def _long(tag, step=3):
    """Answers of 25 words each, unique to the tag, so two miners with the same tag are exact copies."""
    return [{"id": f"q{i}", "completion": " ".join(f"{tag}{i}x{k}" for k in range(25))} for i in range(0, N_QUESTIONS, step)]


def _later(hotkey, world, minutes=5):
    world.submissions[hotkey]["committed_at"] = CREATED + timedelta(minutes=minutes)


async def _to_round_one(world):
    await step(world)  # pool
    return await step(world)


def _players(world, n=1):
    return set(next(c for c in world.calls if c.startswith(f"create:{n}")).split(":")[2].split(","))


async def test_copied_pair_holds_the_later_miner_only(world, monkeypatch):
    sent = []

    async def fake_send(url, message):
        sent.append(message)

    monkeypatch.setattr(review, "send_to_discord", fake_send)
    world.config.discord_url = "http://discord"
    world.add(A, _long("same"))
    world.add(B, _long("same"))
    world.add(C, _long("own"))
    _later(B, world)
    _later(C, world, 9)
    assert await _to_round_one(world) == "round1-created"
    assert _players(world) == {A, C}
    assert world.submissions[B]["code_review"] == "needs_review"
    assert world.submissions[B]["code_review_reason"].startswith("copy check: 100% near-copies of hotkey-")
    assert world.submissions[A]["code_review"] == "clean" and world.submissions[C]["code_review"] == "clean"
    assert world.submissions[B]["copy_check"]["held"] and world.submissions[A]["copy_check"]["held"] is None
    assert all(s["copy_checked_at"] for s in world.submissions.values())
    assert len(sent) == 1 and B in sent[0] and "code_review --side agree" in sent[0]


async def test_tie_on_commit_time_holds_both(world):
    world.add(A, _long("same"))
    world.add(B, _long("same"))
    world.add(C, _long("own"))
    assert await _to_round_one(world) == "round1-created"
    assert _players(world) == {C}
    assert world.submissions[A]["code_review"] == world.submissions[B]["code_review"] == "needs_review"
    assert "same commit time" in world.submissions[A]["code_review_reason"]


async def test_copying_public_rollouts_holds_that_miner(world):
    world.add(A, _long("own"))
    world.add(B, _long("pub"))
    world.rollouts = {f"q{i}": [" ".join(f"pub{i}x{k}" for k in range(25))] for i in range(0, N_QUESTIONS, 3)}
    assert await _to_round_one(world) == "round1-created"
    assert _players(world) == {A}
    assert world.submissions[B]["code_review"] == "needs_review"
    assert "public Affine rollouts" in world.submissions[B]["code_review_reason"]
    assert world.submissions[B]["copy_check"]["rollouts"]["flagged"]


async def test_no_flags_lets_everyone_play(world):
    world.add(A, _long("a"))
    world.add(B, _long("b"))
    world.rollouts = {"q0": ["unrelated rollout " * 20]}
    assert await _to_round_one(world) == "round1-created"
    assert _players(world) == {A, B}
    assert all(s["copy_checked_at"] and s["copy_check"]["held"] is None for s in world.submissions.values())


async def test_copy_check_runs_once_across_cycles(world):
    world.add(A, _long("same"))
    world.add(B, _long("same"))
    _later(B, world)
    await _to_round_one(world)
    for _ in range(3):
        await step(world)
    assert world.calls.count("copy_check") == 1 and sum(c.startswith("rollouts:") for c in world.calls) == 1
    world.submissions[B]["code_review"] = "rejected"  # the operator skipped the flag: the check does not hold B again
    await step(world)
    assert world.calls.count("copy_check") == 1 and world.submissions[B]["code_review"] == "rejected"


async def test_review_does_not_clear_a_copy_hold_and_a_review_hold_is_kept(world):
    world.add(A, _long("same"))
    world.add(B, _long("same"))
    world.add(C, _long("same"))
    _later(B, world)
    _later(C, world, 9)
    world.review_status = {C: "needs_review"}
    await _to_round_one(world)
    assert world.submissions[B]["code_review"] == "needs_review" and "copy check" in world.submissions[B]["code_review_reason"]
    assert world.submissions[C]["code_review"] == "needs_review"
    assert world.submissions[C]["code_review_reason"] is None  # the review's hold and reason stand, the flag is in copy_check
    assert world.submissions[C]["copy_check"]["held"]


async def test_unreadable_rollouts_hold_round_one_and_retry(world):
    world.add(A, _long("a"))
    world.rollouts_fail = True
    await step(world)
    assert await step(world) == "prepare"
    assert not world.submissions[A]["copy_checked_at"]
    world.rollouts_fail = False
    assert await step(world) == "round1-created"
    assert world.submissions[A]["copy_checked_at"]


async def test_the_real_review_leaves_a_copy_hold_alone(monkeypatch):
    row = dict(
        hotkey=B,
        code_review="needs_review",
        code_review_reason="copy check: 80% near-copies of hotkey-a",
        repo="r",
        commit_hash="c",
    )
    updates = []

    async def subs(tid, db):
        return [row]

    async def participants(tid, db):
        return []

    async def update(*args):
        updates.append(args)

    async def never(participant, kind):
        raise AssertionError("a held miner is not reviewed again")

    monkeypatch.setattr(review, "get_side_submissions", subs)
    monkeypatch.setattr(review, "get_tournament_participants", participants)
    monkeypatch.setattr(review, "update_side_submission_code_review", update)
    result = await review.review_side_submissions(TID, object(), None, never)
    assert result.held == {B: row["code_review_reason"]} and not updates


async def test_load_pool_source_reads_answers_from_string_extra(monkeypatch):
    """Affine builds store extra as a JSON string: the gold answer must still reach the scan index."""
    import validator.tasks.datasets.preparation as preparation

    build = SimpleNamespace(build_id=8, train_s3_url="train", train_sha256="t", test_s3_url="test", test_sha256="s")

    async def fake_fetch(config, build_id):
        return build

    async def fake_download(url, file_format, expected_sha256=None):
        if url == "test":
            return {"prompt": ["q1"], "extra": [json.dumps({"task_id": "1", "answer": "42"})]}
        return {"prompt": ["q2"], "extra": [{"task_id": "2", "answer": "7"}]}

    monkeypatch.setattr(driver, "_fetch_build", fake_fetch)
    monkeypatch.setattr(preparation, "download_and_load_dataset", fake_download)
    source = await driver.load_pool_source(SimpleNamespace())
    assert {c.id: c.answer for c in source.candidates} == {"1": "42", "2": "7"}
    assert source.train_ids == {"2"}
