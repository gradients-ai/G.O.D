"""The side tournament cascade driver: each stage transition, the relay (no boss in any round), the code review of round
1's top 8, idempotency, restart, holds and drops, and the off switch.

The database is an in-memory world patched in for the sql helpers; the stage modules that need the network, a GPU or the
bucket are replaced by fakes that write to the same world. Every step builds its state from the world, as after a restart.
"""

import asyncio
import json
import os
import sys
import time
import uuid
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
from core.models.tournament_models import TournamentType
from validator.side_tournament import advance
from validator.side_tournament import clean
from validator.side_tournament import copy_stage
from validator.side_tournament import driver
from validator.side_tournament import enrol
from validator.side_tournament import evals
from validator.side_tournament import pool
from validator.side_tournament import prep_worker
from validator.side_tournament import reveal
from validator.side_tournament import review
from validator.side_tournament import rounds
from validator.side_tournament import stages
from validator.tournament.models import TournamentStatus
from validator.tournament.models import generate_round_id


TID = "tourn-1"
CREATED = datetime(2026, 12, 1, tzinfo=timezone.utc)
DEADLINE = driver.enrol_deadline(CREATED)
AFTER = DEADLINE + timedelta(minutes=1)
A, B, C = "hotkey-a", "hotkey-b", "hotkey-c"
BOSS = driver.BOSS_HOTKEY
STAGES = ("if", "maths", "code")
PREFIX = {"if": "i", "maths": "q", "code": "c"}
N_QUESTIONS = 3000  # per stage: more than the largest stage pool (IF, 2,800 with its gate splits)
FINAL = stages.SIDE_FINAL_ROUND_NUMBER


def rid(n):
    return generate_round_id(TID, n)


def _questions(stage):
    p = PREFIX[stage]
    out = []
    for i in range(N_QUESTIONS):
        # the IF draw needs checkable questions (pool.CHECKABLE_STAGES); theirs share no 14-word run with a maths prompt
        checkable = stage == "if" and i % 2 == 1
        tail = f"{i} things" if checkable else f"things number {i}"
        prompt = f"{stage} item {i}: what is {i} plus {i * 7} in the sum of {tail}?"
        out.append(pool.Candidate(id=f"{p}{i}", prompt=prompt, answer=str(i * 8), checkable=True if checkable else None))
    return out


QUESTIONS = {stage: _questions(stage) for stage in STAGES}
REAL_CHECK_TERM_SOURCES = driver.check_term_sources


def _good_answers(stage, step=3):
    p = PREFIX[stage]
    return [
        {"id": f"{p}{i}", "completion": f"The answer for item {i} is derived by plain steps"} for i in range(0, N_QUESTIONS, step)
    ]


def _long(stage, tag, step=3):
    """Answers of 25 words each, unique to the tag, so two miners with the same tag are exact copies."""
    p = PREFIX[stage]
    return [{"id": f"{p}{i}", "completion": " ".join(f"{tag}{i}x{k}" for k in range(25))} for i in range(0, N_QUESTIONS, step)]


class World:
    def __init__(self):
        self.status = TournamentStatus.ACTIVE
        self.winner_hotkey: str | None = None  # set by the driver when played out (publish.await_sign_off)
        self.submissions: dict[str, dict] = {}
        self.files: dict[tuple[str, str], dict] = {}  # (hotkey, stage) -> side_submission_answers row
        self.pool: list[dict] = []
        self.pool_drawn_at: dict[str, datetime] = {}
        self.objects: dict[str, bytes] = {}
        self.tasks: dict[str, str] = {}  # round id -> task id
        self.players: dict[str, list[str]] = {}  # task id -> hotkeys
        self.starts: dict[int, str | None] = {}  # round -> start model the task was created with
        self.training: dict[str, dict[str, str]] = {}
        self.evaluations: dict[str, list[dict]] = {}
        self.evals: dict[int, list[dict]] = {}
        self.evals_at: dict[int, datetime] = {}
        self.vectors: dict[int, dict[str, list[float]]] = {}
        self.answers_urls: dict[tuple[str, str], str] = {}
        self.round_status: dict[str, str] = {}
        self.results: dict[int, dict] = {}
        self.calls: list[str] = []
        self.reveal_blocked: set[str] = set()  # hotkeys whose repo cannot be read yet
        self.stage_rejections: dict[tuple[str, str], str] = {}  # (hotkey, stage) -> the reason the reveal rejects it
        self.unreadable: set[str] = set()
        self.review_status: dict[str, str] = {}
        self.reviewed: list[str] = []  # the entries code reviewed, in order
        self.stage_review_status: dict[tuple[str, str], str] = {}
        self.final_calls: list[dict] = []
        self.final_done = False
        self.boss_entered = 0
        self.embed_available = True
        self.slow_row_seconds = 0.0
        self.verdict = None  # side_final_verdicts row (the fake final module never writes one; an operator may)
        self.embed_flags: dict[tuple[str, str], list[str]] = {}
        self.rollouts: dict[str, list[str]] = {}
        self.rollouts_fail = False
        self.eval_sets: dict[int, list[list[str]]] = {}
        self.ext_scores = None
        self.rejected_repos: dict[str, str] = {}
        self.source_broken: set[str] = set()
        self.terms: dict[int, dict[str, float]] = {}  # round -> hotkey -> its stored term total (score_terms rows)
        self.term_totals: dict[tuple[int, str], float] = {}  # what the fake term step stores for (round, hotkey)
        self.term_calls: list[tuple[int, dict, dict]] = []  # (round, players, test means) of each term step
        self.terms_wait = False  # the term evals are still running

    def add(self, hotkey, answers=None, stages_=STAGES):
        self.submissions[hotkey] = dict(
            tournament_id=TID, hotkey=hotkey, repo="r", commit_hash="c" * 40, answers_sha256=None, committed_at=CREATED,
            revealed_at=None, rejected_at=None, rejected_reason=None, code_review=None, code_review_reason=None,
        )  # fmt: skip
        for stage in stages_:
            rows = (answers or {}).get(stage, _good_answers(stage))
            self.files[(hotkey, stage)] = dict(
                tournament_id=TID, hotkey=hotkey, stage=stage, answers_sha256="0" * 64, answers_url=None, _pending=True,
                committed_at=CREATED, answers_object_key=None, revealed_at=None, rows_submitted=None,
                rows_dropped_pool=None, rows_dropped_clean=None, rows_dropped_scan=None, cleaned_at=None, scanned_at=None,
                copy_checked_at=None, copy_check=None, rejected_reason=None, rejected_at=None, commit_hash=None,
                code_review=None, code_review_reason=None, code_review_commit=None,
            )  # fmt: skip
            self.objects[f"pending/{stage}/{hotkey}"] = json.dumps(rows).encode()

    def task_of(self, n):
        return self.tasks[rid(n)]

    def settle_round(self, n, vectors):
        task_id = self.task_of(n)
        self.training[task_id] = {h: "success" for h in self.players[task_id]}
        self.evaluations[task_id] = [{"hotkey": h, "evaluation_status": "success"} for h in self.players[task_id]]
        self.vectors[n] = vectors

    def created(self, n):
        return next(c for c in self.calls if c.startswith(f"create:{n}:")).split(":")[2].split(",")


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setattr(driver, "SIDE_REVIEW_HOLD_HOURS", 0.0)  # no wait unless a test sets one; the Q7 wait: test_side_review.py
    for name in ("_COPY_FILE_FAILURES", "_COPY_STAGE_FAILURES", "_FILE_LAST_ERROR"):  # process-local
        monkeypatch.setattr(driver, name, {})
    w = World()
    w.clock = SimpleNamespace(now=AFTER)
    config = SimpleNamespace(psql_db=object(), discord_url=None, keypair=None)
    w.config = config

    async def get_tournament(tid, db):
        return SimpleNamespace(
            tournament_id=tid,
            tournament_type=TournamentType.CASCADE,
            status=w.status,
            created_at=CREATED,
            winner_hotkey=w.winner_hotkey,
        )

    async def update_winner(tid, hotkey, db):
        w.calls.append(f"winner:{hotkey}")
        w.winner_hotkey = hotkey

    async def get_by_status(status, db):
        return [SimpleNamespace(tournament_id=TID, tournament_type=TournamentType.CASCADE)] if status == w.status else []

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

    async def expected_repo(task_uuid, hotkey, db):
        return f"out-{task_uuid}-{hotkey}"

    async def get_subs(tid, db):
        return [dict(s) for s in w.submissions.values()]

    async def get_files(tid, db, stage=None, hotkey=None):
        return [
            {k: v for k, v in row.items() if k != "_pending"}
            for (h, s), row in sorted(w.files.items())
            if (stage is None or s == stage) and (hotkey is None or h == hotkey) and not row["_pending"]
        ]

    def file_update(hotkey, stage, **values):
        w.files[(hotkey, stage)].update(values)
        return True

    async def reject_file(tid, hotkey, stage, reason, db):
        return file_update(hotkey, stage, rejected_at=w.clock.now, rejected_reason=reason)

    async def mark_cleaned(tid, hotkey, stage, dropped_pool, dropped_clean, db):
        return file_update(
            hotkey, stage, cleaned_at=w.clock.now, rows_dropped_pool=dropped_pool, rows_dropped_clean=dropped_clean
        )

    async def mark_scanned(tid, hotkey, stage, dropped_scan, db, benchmark_scan=None):
        return file_update(hotkey, stage, scanned_at=w.clock.now, rows_dropped_scan=dropped_scan, benchmark_scan=benchmark_scan)

    async def record_copy_check(tid, stage, results, holds, db):
        w.calls.append(f"copy_check:{stage}")
        for hotkey, result in results.items():
            file_update(hotkey, stage, copy_checked_at=w.clock.now, copy_check=result)
        for hotkey, reason in holds.items():
            if w.submissions[hotkey]["code_review"] in copy_stage.HOLDABLE:  # the same condition as the real UPDATE
                w.submissions[hotkey].update(code_review="needs_review", code_review_reason=f"{stage}: {reason}")

    async def get_pool(tid, db, split=None, stage=None):
        return [dict(r) for r in w.pool if (split is None or r["split"] == split) and (stage is None or r["stage"] == stage)]

    async def drawn_at(tid, db, stage=None):
        times = [t for s, t in w.pool_drawn_at.items() if stage is None or s == stage]
        return min(times) if times else None

    async def insert_pool(
        tid, seed, build_id, rows, db, stage="maths", source_ref=None, pool_excluded_sha256=None, candidates_sha256=None
    ):
        w.calls.append(f"insert_pool:{stage}")
        w.pool += [
            dict(question_id=q, split=s, build_id=build_id, seed=seed, stage=stage, source_ref=source_ref,
                 pool_excluded_sha256=pool_excluded_sha256, candidates_sha256=candidates_sha256)
            for q, s in rows
        ]  # fmt: skip
        w.pool_drawn_at.setdefault(stage, w.clock.now)

    async def previous_champion(tid, db):
        return None

    async def start_round(tid, n, stage, repo, db, start_model_revision=None):
        w.results.setdefault(
            n,
            dict(tournament_id=TID, round_number=n, stage=stage, start_model_repo=repo, start_model_revision=start_model_revision,
                 published_at=None, carried_forward=False, winner_hotkey=None, winner_repo=None, winner_revision=None,
                 winner_is_boss=False, advanced_hotkeys=None, gates=None, gates_passed=None, candidates_tried=None,
                 boss_head_to_heads=None),
        )  # fmt: skip
        return dict(w.results[n])

    async def get_result(tid, n, db):
        return dict(w.results[n]) if n in w.results else None

    async def get_results(tid, db):
        return [dict(w.results[n]) for n in sorted(w.results)]

    async def publish(
        tid,
        n,
        db,
        winner_hotkey,
        winner_repo,
        winner_revision=None,
        winner_is_boss=False,
        advanced_hotkeys=None,
        gates=None,
        gates_passed=None,
        candidates_tried=None,
        boss_head_to_heads=None,
    ):
        carried = side_sql._round_outcome(winner_hotkey, winner_repo, winner_is_boss)
        row = w.results.get(n)
        if row is None or row["published_at"] is not None:
            return False
        w.calls.append(f"publish:{n}")
        row.update(winner_hotkey=winner_hotkey, winner_repo=winner_repo, winner_revision=winner_revision,
                   winner_is_boss=winner_is_boss, carried_forward=carried, advanced_hotkeys=advanced_hotkeys, gates=gates,
                   gates_passed=gates_passed, candidates_tried=candidates_tried, boss_head_to_heads=boss_head_to_heads,
                   published_at=w.clock.now)  # fmt: skip
        return True

    async def fake_rollout_chunks(config, source_ref, ids):
        w.calls.append(f"rollouts:{source_ref}")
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

    async def get_verdict(tid, db):
        return w.verdict

    for module, name, fn in [
        (side_sql, "get_side_final_verdict", get_verdict),
        (tournament_sql, "get_tournament", get_tournament),
        (tournament_sql, "get_tournaments_with_status", get_by_status),
        (tournament_sql, "activate_pending_tournament", activate),
        (tournament_sql, "update_tournament_status", update_status),
        (tournament_sql, "update_tournament_winner_hotkey", update_winner),
        (tournament_sql, "get_tournament_tasks", get_tasks),
        (tournament_sql, "update_round_status", update_round_status),
        (tournament_sql, "get_training_status_for_task", training_status),
        (task_sql, "get_task_evaluation_rows", eval_rows),
        (task_sql, "get_expected_repo_name", expected_repo),
        (side_sql, "get_side_submissions", get_subs),
        (side_sql, "get_side_submission_answers", get_files),
        (side_sql, "mark_side_answers_rejected", reject_file),
        (side_sql, "mark_side_answers_cleaned", mark_cleaned),
        (side_sql, "mark_side_answers_scanned", mark_scanned),
        (copy_stage, "record_side_answers_copy_check", record_copy_check),
        (side_sql, "get_side_pool", get_pool),
        (side_sql, "get_side_pool_drawn_at", drawn_at),
        (side_sql, "insert_side_pool", insert_pool),
        (side_sql, "get_previous_side_champion", previous_champion),
        (side_sql, "start_side_round", start_round),
        (side_sql, "get_side_round_result", get_result),
        (side_sql, "get_side_round_results", get_results),
        (side_sql, "publish_side_round_result", publish),
        (driver, "load_rollout_chunks", fake_rollout_chunks),
        (side_sql, "get_side_evals", get_side_evals),
        (side_sql, "get_side_round_evaluated_at", evaluated_at),
        (side_sql, "get_side_eval_sets", get_eval_sets),
        (side_sql, "replace_side_eval_sets", replace_eval_sets),
    ]:
        monkeypatch.setattr(module, name, fn)

    async def fake_enrol(tid, config, db, deadline, now=None):
        w.calls.append("enrol")

    async def fake_reveal(tid, submission, token, db):
        """The repo read: every stage with files at the commit gets its row, revealed or rejected."""
        hotkey = submission["hotkey"]
        w.calls.append(f"reveal:{hotkey}")
        if hotkey in w.reveal_blocked:
            return "retry"
        for (h, stage), row in w.files.items():
            if h != hotkey or not row["_pending"]:
                continue
            row["_pending"] = False
            if (hotkey, stage) in w.stage_rejections:
                file_update(hotkey, stage, rejected_at=w.clock.now, rejected_reason=w.stage_rejections[(hotkey, stage)])
                continue
            raw = w.objects[f"pending/{stage}/{hotkey}"]
            key = reveal.raw_object_key(tid, hotkey, stage)
            w.objects[key] = raw
            file_update(hotkey, stage, revealed_at=w.clock.now, answers_object_key=key, rows_submitted=len(json.loads(raw)))
        w.submissions[hotkey]["revealed_at"] = w.clock.now
        return "revealed"

    async def reject_entry(tid, hotkey, reason, db):
        w.submissions[hotkey].update(rejected_at=w.clock.now, rejected_reason=reason)

    async def participants(tid, db):
        return []

    async def fake_download(key, path):
        if any(h in key for h in w.unreadable):
            raise OSError("bucket down")
        with open(path, "wb") as f:
            f.write(w.objects[key])
        return path

    async def fake_upload_file(tid, hotkey, stage, path):
        w.calls.append(f"upload:{stage}:{hotkey}")
        key = reveal.cleaned_object_key(tid, hotkey, stage)
        with open(path, "rb") as f:
            w.objects[key] = f.read()
        return key

    async def fake_upload(tid, hotkey, stage, cleaned):
        w.calls.append(f"upload:{stage}:{hotkey}")
        key = reveal.cleaned_object_key(tid, hotkey, stage)
        w.objects[key] = json.dumps(cleaned).encode()
        return key

    async def fake_review(tid, db, discord_url=None, reviewer=None, hotkeys=None):
        """The entry reviews of the given hotkeys (the driver: round 1's top 8 and their replacements); an operator's skip
        of a copy check or benchmark hold is no review, so that entry is reviewed like an unreviewed one."""
        w.calls.append("review")
        for hotkey, s in w.submissions.items():
            if hotkeys is not None and hotkey not in hotkeys:
                continue
            skipped_hold = s["code_review"] in review.ALLOWED and review.is_copy_check_hold(s["code_review_reason"] or "")
            if s["rejected_at"] or (s["code_review"] and not skipped_hold):
                continue
            w.reviewed.append(hotkey)
            s["code_review"] = w.review_status.get(hotkey, "clean")

    async def fake_review_stages(tid, db, discord_url=None, reviewer=None, hotkeys=None):
        """The stage reviews: each open stage file of a given live entrant is reviewed once, for the commit it trains from."""
        w.calls.append("review_stages")
        for (hotkey, stage), row in sorted(w.files.items()):
            entry = w.submissions[hotkey]
            if hotkeys is not None and hotkey not in hotkeys:
                continue
            if entry["rejected_at"] or row["rejected_at"]:
                continue
            if row["code_review"] and row["code_review_commit"] == review.stage_commit(entry, row):
                continue  # reviewed for this commit already
            row.update(
                code_review=w.stage_review_status.get((hotkey, stage), "clean"),
                code_review_commit=review.stage_commit(entry, row),
            )

    real_clean_answers = clean.clean_answers

    def slow_clean_answers(rows, *args):
        """The real clean; a "while 1: pass" row takes w.slow_row_seconds."""
        for row in rows:
            if isinstance(row, dict) and "while 1: pass" in str(row.get("completion")):
                time.sleep(w.slow_row_seconds)
        return real_clean_answers(rows, *args)

    monkeypatch.setattr(clean, "clean_answers", slow_clean_answers)

    async def fake_clean(raw_path, known_ids, pool_ids, out_path, deadline=None):
        """The real streamed clean (prep_worker.clean_file), in small pieces so the deadline is checked often."""
        w.calls.append("clean:" + os.path.basename(os.path.dirname(raw_path)))
        _, reports = await asyncio.to_thread(
            prep_worker.clean_file, raw_path, known_ids, pool_ids, out_path, piece_rows=16, deadline=deadline
        )
        return reports.clean

    async def fake_source(config, stage):
        stage = stages.as_stage(stage).value
        w.calls.append(f"source:{stage}")
        if stage in w.source_broken:
            raise NotImplementedError(f"{stage} loader not built")
        ids = {c.id for c in QUESTIONS[stage]}
        return driver.PoolSource(
            build_id=None,
            candidates=QUESTIONS[stage],
            known_ids=ids,
            source_ref=f"side/datasets/{stage}/v1",
        )

    async def fake_embed(tid, hotkey, rows, pool_questions, db=None, stage=None):
        if not w.embed_available:
            raise driver.EmbeddingScanUnavailable("no gpu")
        return w.embed_flags.get((hotkey, stage), [])

    async def fake_create(tid, n, hotkeys, config, start_model_repo=None, hours=None, answers_urls=None):
        w.calls.append(f"create:{n}:{','.join(hotkeys)}")
        round_id = generate_round_id(tid, n)
        task_id = str(uuid.UUID(int=n))
        w.tasks[round_id] = task_id
        w.players[task_id] = list(hotkeys)
        w.starts[n] = start_model_repo
        w.training[task_id] = {h: "training" for h in hotkeys}
        for hotkey, url in (answers_urls or {}).items():
            w.answers_urls[(task_id, hotkey)] = url
        return rounds.SideRoundTask(
            round_id=round_id, task=SimpleNamespace(task_id=task_id), players={h: start_model_repo for h in hotkeys}
        )

    async def fake_collect(tid, n, db):
        w.calls.append(f"collect:{n}")
        w.evals[n] = [{"hotkey": h} for h in w.vectors[n]]
        w.evals_at[n] = w.clock.now

    async def fake_vectors(tid, n, db):
        return w.vectors.get(n, {})

    async def fake_final(tid, finalists, config, start_model_repo=None, answers_urls=None):
        w.final_calls.append(dict(finalists=list(finalists), start=start_model_repo, answers_urls=dict(answers_urls or {})))
        return w.final_done

    async def fake_ensure_boss(tid, previous, config):
        if w.boss_missing:
            raise RuntimeError("no text champion script")
        w.boss_entered += 1

    async def fake_terms(tid, n, players, means, config, week_one=False, test_parts=None, test_sizes=None):
        """round_terms.run_terms_step: stores each player's term total at once unless the evals are still running."""
        w.term_calls.append((n, dict(players), dict(means)))
        if w.terms_wait:
            return False
        w.terms.setdefault(n, {}).update({h: w.term_totals.get((n, h), 0.0) for h in players})
        return True

    async def fake_benchmarks(tid, db, benchmark=None, round_number=None):
        return [
            dict(hotkey=h, round_number=n, benchmark="score_terms", details={"term_total": c})
            for n, totals in w.terms.items()
            if round_number in (None, n)
            for h, c in totals.items()
        ]

    async def fake_rule_cost(tid, hotkey, repo, config):
        """round_terms.run_rule_cost_step: recorded; information only, the rounds never wait on it."""
        w.rule_cost_calls.append((hotkey, repo))
        return None

    async def fake_check(repo):
        w.calls.append(f"check:{repo}")
        if repo in w.rejected_repos:
            return None, w.rejected_repos[repo]
        return f"sha-{repo[-8:]}", None

    monkeypatch.setattr(enrol, "enrol_side_tournament", fake_enrol)
    monkeypatch.setattr(driver.publish, "publish_completed_winner", AsyncMock(return_value=None))
    monkeypatch.setattr(reveal, "reveal_entry_answers", fake_reveal)
    monkeypatch.setattr(reveal, "upload_stage_answers", fake_upload)
    monkeypatch.setattr(reveal, "upload_stage_file", fake_upload_file)
    monkeypatch.setattr(reveal, "download_to", fake_download)
    monkeypatch.setattr(side_sql, "mark_side_submission_rejected", reject_entry)
    monkeypatch.setattr(tournament_sql, "get_tournament_participants", participants)
    monkeypatch.setattr(review, "review_side_submissions", fake_review)
    monkeypatch.setattr(review, "review_side_stages", fake_review_stages)
    monkeypatch.setattr(driver, "clean_stage_file", fake_clean)
    monkeypatch.setattr(driver, "load_stage_source", fake_source)
    monkeypatch.setattr(driver, "check_term_sources", lambda: None)  # no SuperGPQA file here
    monkeypatch.setattr(driver, "run_embedding_scan_job", fake_embed)
    monkeypatch.setattr(driver, "check_winner_model", fake_check)
    monkeypatch.setattr(rounds, "create_side_round_task", fake_create)
    monkeypatch.setattr(evals, "collect_round_evals", fake_collect)
    monkeypatch.setattr(evals, "get_round_vectors", fake_vectors)
    monkeypatch.setattr(driver.round_terms, "run_terms_step", fake_terms)
    monkeypatch.setattr(driver.round_terms, "run_rule_cost_step", fake_rule_cost)
    w.rule_cost_calls = []
    monkeypatch.setattr(side_sql, "get_side_benchmarks", fake_benchmarks)
    monkeypatch.setattr(driver, "async_minio_client", SimpleNamespace(get_public_url=lambda bucket, key: f"https://s3/{key}"))
    fake_final_module = SimpleNamespace(run_final_step=fake_final, ensure_boss_participant=fake_ensure_boss, BOSS_HOTKEY=BOSS)
    monkeypatch.setitem(sys.modules, "validator.side_tournament.final", fake_final_module)
    import validator.side_tournament as side_pkg

    monkeypatch.setattr(side_pkg, "final", fake_final_module, raising=False)
    return w


async def step(w, now=None):
    return await driver.run_side_tournament_step(TID, w.config, now or w.clock.now)


def repo(n, hotkey):
    return f"{driver.RAYONLABS_HF_USERNAME}/out-{uuid.UUID(int=n)}-{hotkey}"


async def _to_round_one(world):
    assert await step(world) == "pool"
    return await step(world)


async def _publish_round_one(world, vectors):
    """From a created round 1 to its published result."""
    world.settle_round(1, vectors)
    assert await step(world) == "r1-evals"
    assert await step(world) == "r1-published"


# --- Enrol, reveal, pools -------------------------------------------------------------------------------------------------


async def test_pending_tournament_is_activated_and_enrols_before_the_deadline(world):
    world.status = TournamentStatus.PENDING
    assert await step(world, DEADLINE - timedelta(hours=1)) == "enrol"
    assert world.calls == ["activate", "enrol"]
    assert world.status == TournamentStatus.ACTIVE
    assert await step(world, DEADLINE - timedelta(minutes=5)) == "enrol"
    assert not any(c.startswith("reveal") for c in world.calls) and not world.pool


async def test_every_entrants_repo_is_read_before_any_pool_is_drawn(world):
    world.add(A)
    world.add(B)
    world.reveal_blocked = {B}
    assert await step(world) == "reveal"
    assert world.files[(A, "code")]["revealed_at"] and world.submissions[A]["revealed_at"]
    assert not world.files[(B, "if")]["revealed_at"] and not world.submissions[B]["revealed_at"]
    assert not world.pool and not any(c.startswith("source:") for c in world.calls)
    world.reveal_blocked = set()
    assert await step(world) == "pool"
    for stage in STAGES:
        rows = [r for r in world.pool if r["stage"] == stage]
        sizes = stages.stage_split_sizes(stage)
        assert len(rows) == sum(sizes.values()) and {r["split"] for r in rows} == set(sizes)
        assert all(r["question_id"].startswith(PREFIX[stage]) for r in rows)
    assert len({r["seed"] for r in world.pool}) == 3  # one seed per stage
    assert {r["build_id"] for r in world.pool} == {None} and not any(c.startswith("pin") for c in world.calls)
    for stage in STAGES:  # every stage, maths included, is drawn from its frozen file set
        assert {r["source_ref"] for r in world.pool if r["stage"] == stage} == {f"side/datasets/{stage}/v1"}


async def test_an_unreadable_repo_rejects_its_entrant_after_the_grace(world):
    world.add(A)
    world.add(B)
    world.reveal_blocked = {B}
    assert await step(world) == "reveal"  # retried within the grace
    world.clock.now = DEADLINE + timedelta(hours=driver.SIDE_REVEAL_GRACE_HOURS, minutes=1)
    assert await step(world) == "pool"
    assert world.submissions[B]["rejected_at"] and "could not be read" in world.submissions[B]["rejected_reason"]
    assert await step(world) == "r1-created"
    assert set(world.created(1)) == {A}


async def test_a_stage_rejected_at_the_reveal_is_played_without_answers(world):
    world.add(A)
    world.add(B)
    world.stage_rejections = {(B, "if"): "answers/if/a.json is a Git LFS pointer"}
    assert await step(world) == "pool"
    assert world.files[(B, "if")]["rejected_at"] and not world.submissions[B]["rejected_at"]
    assert await step(world) == "r1-created"
    assert set(world.created(1)) == {A, B}
    task = world.task_of(1)
    assert (task, A) in world.answers_urls and (task, B) not in world.answers_urls


async def test_a_stage_without_files_in_the_repo_is_played_without_answers(world):
    world.add(A)
    world.add(B, stages_=("maths",))
    assert await _to_round_one(world) == "r1-created"
    assert set(world.created(1)) == {A, B}
    task = world.task_of(1)
    assert (task, A) in world.answers_urls and (task, B) not in world.answers_urls


async def test_no_entrant_leaves_the_tournament_to_the_sign_off(world):
    assert await step(world) == "empty"
    assert world.status == TournamentStatus.ACTIVE and world.winner_hotkey == BOSS
    assert await step(world) == "awaiting-sign-off"  # played out: nothing more until a person signs it off


async def test_pools_are_drawn_once_and_a_stage_without_its_loader_holds_them_all(world):
    world.add(A)
    world.source_broken = {"code"}
    assert await step(world) == "pool-hold"
    assert not world.pool  # no stage is stored while another cannot be drawn
    world.source_broken = set()
    assert await step(world) == "pool"
    first = [dict(r) for r in world.pool]
    await step(world)
    await step(world)
    assert world.pool == first and sum(c.startswith("insert_pool:") for c in world.calls) == 3


# --- Clean, scan, review, copy check, roster -------------------------------------------------------------------------------


async def test_clean_drops_each_stage_pool_from_that_stage_file_only(world):
    answers = {
        "if": _good_answers("if") + [{"id": "nope", "completion": "unknown id"}, {"bad": "row"}],
        "maths": _good_answers("maths") + [{"id": "i1", "completion": "an IF id in the maths file is unknown there"}],
    }
    world.add(A, answers)
    assert await _to_round_one(world) == "r1-created"
    for stage in STAGES:
        row = world.files[(A, stage)]
        assert row["cleaned_at"] and row["scanned_at"]
        pool_ids = {r["question_id"] for r in world.pool if r["stage"] == stage}
        cleaned = json.loads(world.objects[reveal.cleaned_object_key(TID, A, stage)])
        assert cleaned and all(r["id"] not in pool_ids for r in cleaned)
        assert row["rows_dropped_pool"] == sum(1 for r in _good_answers(stage) if r["id"] in pool_ids) > 0
    assert world.files[(A, "if")]["rows_dropped_clean"] >= 2 and world.files[(A, "maths")]["rows_dropped_clean"] >= 1


async def test_scan_drops_smuggled_rows_of_a_stage_file(world):
    world.add(A)
    assert await step(world) == "pool"
    pool_ids = sorted(r["question_id"] for r in world.pool if r["stage"] == "maths")
    kept = [c.id for c in QUESTIONS["maths"] if c.id not in set(pool_ids)]
    smuggled = next(c for c in QUESTIONS["maths"] if c.id == pool_ids[0])
    answers = [
        {"id": kept[0], "completion": f"Here you go: {smuggled.prompt} and then {smuggled.prompt}"},
        {"id": kept[1], "completion": "ok fine"},
        {"id": kept[2], "completion": "para"},
        {"id": kept[0], "completion": "an honest second row of the smuggled id"},
    ]
    world.objects[reveal.raw_object_key(TID, A, "maths")] = json.dumps(answers).encode()
    world.embed_flags[(A, "maths")] = ["2"]  # row positions, not question ids
    assert await step(world) == "r1-created"
    assert world.files[(A, "maths")]["rows_dropped_scan"] == 2 and world.files[(A, "if")]["rows_dropped_scan"] == 0
    final = json.loads(world.objects[reveal.cleaned_object_key(TID, A, "maths")])
    assert [r["id"] for r in final] == [kept[1], kept[0]]


async def test_roster_waits_for_every_stage_file_then_drops_only_the_unchecked_files(world):
    world.add(A)
    world.add(B)
    assert await step(world) == "pool"
    world.embed_available = False
    assert await step(world) == "prepare"  # nobody can be scanned: round 1 waits, nobody plays unchecked
    assert world.files[(A, "if")]["cleaned_at"] and not world.files[(A, "if")]["scanned_at"]
    assert not any(c.startswith("create:") for c in world.calls) and "review" not in world.calls
    world.clock.now = AFTER + timedelta(hours=driver.SIDE_STAGE_GRACE_HOURS, minutes=1)
    assert await step(world) == "r1-created"  # fail closed: the files are rejected, the entrants play without answers
    assert all(row["rejected_at"] for row in world.files.values())
    assert set(world.created(1)) == {A, B} and not world.answers_urls


async def test_a_file_of_while_1_rows_hits_the_time_budget_and_only_that_file_is_rejected(world, monkeypatch):
    """A file whose clean burns its time (slow rows) cannot stall the tournament: the clean stops at the file's budget,
    the file is rejected with the reason, and everyone else (the same miner's other stages too) plays."""
    monkeypatch.setattr(driver, "SIDE_ANSWERS_FILE_BUDGET_SECONDS", 0.2)
    world.slow_row_seconds = 0.01
    spinning = [{"id": f"{PREFIX['code']}{i % N_QUESTIONS}", "completion": "```\nwhile 1: pass\n```"} for i in range(300)]
    world.add(A)
    world.add(B, answers={"code": spinning})
    assert await _to_round_one(world) == "r1-created"
    code = world.files[(B, "code")]
    assert code["rejected_at"] and "cleaning took over 0.2 s" in code["rejected_reason"]
    assert "time budget" in code["rejected_reason"]
    assert not world.files[(B, "if")]["rejected_at"] and not world.files[(A, "code")]["rejected_at"]
    assert set(world.created(1)) == {A, B}
    task = world.task_of(1)
    assert (task, B) in world.answers_urls  # B keeps its IF answers


async def test_a_scan_past_the_time_budget_rejects_the_file(world, monkeypatch):
    real = driver.scan_stage_file

    def slow_scan(path, index, benchmark_index, hotkey, survivors_path, deadline=None, max_rows=driver.clean.MAX_ANSWERS_ROWS):
        if hotkey == B:
            deadline = 0.0  # long past
        return real(path, index, benchmark_index, hotkey, survivors_path, deadline, max_rows)

    monkeypatch.setattr(driver, "scan_stage_file", slow_scan)
    world.add(A)
    world.add(B)
    assert await _to_round_one(world) == "r1-created"
    assert all("the scan took over" in world.files[(B, s)]["rejected_reason"] for s in STAGES)
    assert not any(world.files[(A, s)]["rejected_at"] for s in STAGES)


async def test_no_file_is_started_after_the_stage_grace(world, monkeypatch):
    world.add(A)
    assert await step(world) == "pool"
    world.clock.now = AFTER + timedelta(hours=driver.SIDE_STAGE_GRACE_HOURS, minutes=1)
    assert await step(world) == "r1-created"
    assert not any(c.startswith("clean:") for c in world.calls)
    assert all("did not finish in time" in row["rejected_reason"] for row in world.files.values())


async def test_the_scan_never_holds_a_stage_files_rows(world, monkeypatch):
    """The scan reads the cleaned file from disk (reveal.read_rows, which loads a whole file, is never called) and hands
    the embedding job a file, not a list."""
    seen = []

    async def no_read_rows(key):
        raise AssertionError("a whole file was loaded into the runner")

    async def spy_embed(tid, hotkey, rows, pool_questions, db=None, stage=None):
        seen.append(type(rows).__name__)
        return []

    monkeypatch.setattr(reveal, "read_rows", no_read_rows)
    monkeypatch.setattr(driver, "run_embedding_scan_job", spy_embed)
    world.add(A)
    world.add(B)
    assert await _to_round_one(world) == "r1-created"
    assert seen and set(seen) == {"RowsFile"}


async def test_round_one_is_not_created_while_one_entrants_file_is_unread(world):
    world.add(A)
    world.add(B)
    assert await step(world) == "pool"
    world.unreadable = {B}
    assert await step(world) == "prepare"
    assert world.files[(A, "code")]["scanned_at"] and not world.files[(B, "if")]["cleaned_at"]
    world.unreadable = set()
    assert await step(world) == "r1-created"
    assert set(world.created(1)) == {A, B}
    assert world.calls.count(f"upload:if:{A}") == 1  # A was not cleaned a second time


def _ranked_vectors(hotkeys, n=20):
    """Round vectors best first in the given order; the last one scores nothing, so a cut just above it is decided."""
    return {h: [1.0] * (n - i) + [0.0] * i if h != hotkeys[-1] else [0.0] * n for i, h in enumerate(hotkeys)}


async def _evaluate_round_one(world, vectors):
    """From a created round 1 to its collected evals; returns the next step (the review of its top 8, or the publish)."""
    world.settle_round(1, vectors)
    assert await step(world) == "r1-evals"
    return await step(world)


async def test_the_code_review_runs_after_round_one_on_its_top_nine_and_the_next_replaces_a_caught_one(world):
    hotkeys = [f"h{i}" for i in range(advance.ROUND_KEEP[1] + 1)]  # 10: one more than round 1 keeps
    for h in hotkeys:
        world.add(h)
    world.review_status = {"h1": "needs_review", "h2": "accepted"}
    assert await _to_round_one(world) == "r1-created"
    assert world.created(1) == hotkeys and "review" not in world.calls  # everyone plays round 1 unreviewed
    assert await _evaluate_round_one(world, _ranked_vectors(hotkeys)) == "r1-published"
    # round 1's top 9 reviewed first; h1 (held past the window) and h2 (excluded) out, so h9 moves up and is reviewed too
    assert world.reviewed == hotkeys[:9] + ["h9"] and world.calls.count("review") == 2
    assert world.results[1]["advanced_hotkeys"] == ["h0", "h3", "h4", "h5", "h6", "h7", "h8", "h9"]
    assert await step(world) == "r2-created"
    assert world.created(2) == ["h0", "h3", "h4", "h5", "h6", "h7", "h8", "h9"]
    assert world.calls.count("review") == 2  # round 2 reviews nobody new


async def test_review_hold_window_delays_round_two(world, monkeypatch):
    monkeypatch.setattr(driver, "SIDE_REVIEW_HOLD_HOURS", 4.0)
    for h in (A, B):
        world.add(h)
    world.review_status = {B: "needs_review"}
    assert await _to_round_one(world) == "r1-created"
    assert set(world.created(1)) == {A, B}
    assert await _evaluate_round_one(world, _ranked_vectors([A, B])) == "r1-review"  # B held within the window
    assert await step(world) == "r1-review" and world.results[1]["published_at"] is None
    world.submissions[B]["code_review"] = "rejected"  # the operator skipped the flag
    assert await step(world) == "r1-published"
    assert world.results[1]["advanced_hotkeys"] == [A, B]
    assert await step(world) == "r2-created"
    assert world.created(2) == [A, B]


async def test_clean_grades_nothing_and_keeps_the_miners_own_scores(world):
    answers = {
        "if": [{"id": f"i{i}", "completion": "an answer", "score": i - 7.5} for i in range(0, N_QUESTIONS, 3)]
        + [{"id": "i1", "completion": "no score"}, {"id": "i2", "completion": "bad score", "score": "1"}]
    }
    world.add(A, answers)
    assert await _to_round_one(world) == "r1-created"
    cleaned = json.loads(world.objects[reveal.cleaned_object_key(TID, A, "if")])
    sent = {f"i{i}": i - 7.5 for i in range(0, N_QUESTIONS, 3)}
    scored = [r for r in cleaned if "score" in r]
    assert scored and all(r["score"] == sent[r["id"]] for r in scored)  # unchanged, negative ones too
    assert [r["completion"] for r in cleaned if "score" not in r] == ["no score"] or "i1" not in {r["id"] for r in cleaned}
    row = world.files[(A, "if")]
    assert row["rows_dropped_clean"] == 1 and "rows_scored" not in row


async def test_a_clean_that_fails_leaves_the_file_uncleaned_and_retries(world, monkeypatch):
    world.add(A)
    assert await step(world) == "pool"
    real = driver.clean_stage_file

    async def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(driver, "clean_stage_file", broken)
    assert await step(world) == "prepare"
    assert not any(row["cleaned_at"] for row in world.files.values())
    assert not any(c.startswith("upload:") for c in world.calls)
    monkeypatch.setattr(driver, "clean_stage_file", real)
    assert await step(world) == "r1-created"


async def test_the_stage_index_and_embedding_scan_are_per_stage(world, monkeypatch):
    built, embedded = [], []
    real_build = driver.scan.build_stage_index

    def spy_build(stage, pool_items, corpus_items=None):
        built.append(stage)
        return real_build(stage, pool_items, corpus_items)

    async def spy_embed(tid, hotkey, rows, pool_questions, db=None, stage=None):
        embedded.append((stage, {q["id"][0] for q in pool_questions}))
        return []

    monkeypatch.setattr(driver.scan, "build_stage_index", spy_build)
    monkeypatch.setattr(driver, "run_embedding_scan_job", spy_embed)
    world.add(A)
    world.add(B)
    assert await _to_round_one(world) == "r1-created"
    assert built == ["if", "maths", "code"]  # one index per stage, built once per step
    assert sorted(embedded) == sorted((s, {PREFIX[s]}) for s in STAGES for _ in (A, B))


async def test_a_held_stage_review_holds_the_miner_and_an_accepted_one_excludes_it(world, monkeypatch):
    monkeypatch.setattr(driver, "SIDE_REVIEW_HOLD_HOURS", 4.0)
    for h in (A, B, C):
        world.add(h)
    world.stage_review_status = {(B, "code"): "needs_review", (C, "maths"): "accepted"}
    assert await _to_round_one(world) == "r1-created"
    assert set(world.created(1)) == {A, B, C} and "review_stages" not in world.calls
    assert await _evaluate_round_one(world, _ranked_vectors([A, B, C])) == "r1-review"  # B's code commit is under review
    assert "review_stages" in world.calls
    world.clock.now = world.evals_at[1] + timedelta(hours=4, minutes=1)
    assert await step(world) == "r1-published"
    assert world.results[1]["advanced_hotkeys"] == [A]  # B held past the window, C excluded


async def test_a_stage_review_hold_waits_then_an_operator_skip_lets_the_miner_play(world, monkeypatch):
    monkeypatch.setattr(driver, "SIDE_REVIEW_HOLD_HOURS", 4.0)
    for h in (A, B):
        world.add(h)
    world.stage_review_status = {(B, "if"): "needs_review"}
    assert await _to_round_one(world) == "r1-created"
    assert set(world.created(1)) == {A, B}
    assert (world.task_of(1), B) in world.answers_urls  # round 1: no review yet, the IF file plays
    assert await _evaluate_round_one(world, _ranked_vectors([A, B])) == "r1-review"
    world.files[(B, "if")]["code_review"] = "rejected"  # the operator skipped the stage flag
    assert await step(world) == "r1-published"
    assert world.results[1]["advanced_hotkeys"] == [A, B]
    assert await step(world) == "r2-created"
    assert world.created(2) == [A, B] and (world.task_of(2), B) in world.answers_urls


async def test_a_stage_review_of_another_commit_does_not_pass_the_stage(world):
    world.add(A)
    world.add(B)
    assert await step(world) == "pool"
    world.files[(B, "maths")].update(code_review="clean", code_review_commit="d" * 40)  # reviewed an older commit
    world.stage_review_status = {(B, "maths"): "needs_review"}  # the commit it trains from is held
    assert await step(world) == "r1-created"
    assert set(world.created(1)) == {A, B}
    assert await _evaluate_round_one(world, _ranked_vectors([A, B])) == "r1-published"
    assert world.files[(B, "maths")]["code_review_commit"] == "c" * 40  # reviewed again, for its own commit
    assert world.results[1]["advanced_hotkeys"] == [A]


async def test_a_rejected_stage_file_is_not_looked_at_by_the_roster(world):
    world.add(A)
    world.add(B)
    world.stage_rejections = {(B, "code"): "answers/code is over the cap"}
    assert await step(world) == "pool"
    world.files[(B, "code")]["code_review"] = "needs_review"  # a stale status on a file that is out
    assert await step(world) == "r1-created"
    assert set(world.created(1)) == {A, B}
    assert await _evaluate_round_one(world, _ranked_vectors([A, B])) == "r1-published"  # nor by the review of round 1
    assert world.results[1]["advanced_hotkeys"] == [A, B]


async def test_copied_pair_in_one_stage_holds_the_later_miner_only(world):
    world.add(A, {"if": _long("if", "same")})
    world.add(B, {"if": _long("if", "same")})
    world.add(C, {"if": _long("if", "own")})
    for hotkey, minutes in ((B, 5), (C, 9)):  # the stage file's own commit time orders the pair
        world.submissions[hotkey]["committed_at"] = CREATED + timedelta(minutes=minutes)
        world.files[(hotkey, "if")]["committed_at"] = CREATED + timedelta(minutes=minutes)
    assert await _to_round_one(world) == "r1-created"
    assert set(world.created(1)) == {A, C}
    assert world.submissions[B]["code_review"] == "needs_review"
    assert world.submissions[B]["code_review_reason"].startswith("if: copy check: 100% near-copies of hotkey-")
    assert world.files[(B, "if")]["copy_check"]["held"] and world.files[(A, "if")]["copy_check"]["held"] is None
    assert sorted(c for c in world.calls if c.startswith("copy_check:")) == [
        "copy_check:code",
        "copy_check:if",
        "copy_check:maths",
    ]


async def test_public_rollouts_are_compared_in_the_maths_stage_only(world):
    world.add(A, {"maths": _long("maths", "own"), "if": _long("if", "pub")})
    world.add(B, {"maths": _long("maths", "pub")})
    world.rollouts = {f"q{i}": [" ".join(f"pub{i}x{k}" for k in range(25))] for i in range(0, N_QUESTIONS, 3)}
    world.rollouts.update({f"i{i}": [" ".join(f"pub{i}x{k}" for k in range(25))] for i in range(0, N_QUESTIONS, 3)})
    assert await _to_round_one(world) == "r1-created"
    assert set(world.created(1)) == {A}
    assert "public Affine rollouts" in world.submissions[B]["code_review_reason"]
    assert [c for c in world.calls if c.startswith("rollouts:")] == ["rollouts:side/datasets/maths/v1"]


async def test_copy_checks_run_once_across_cycles_and_unreadable_rollouts_hold_round_one(world):
    world.add(A, {"maths": _long("maths", "a")})
    world.rollouts_fail = True
    assert await step(world) == "pool"
    assert await step(world) == "prepare"
    assert not world.files[(A, "maths")]["copy_checked_at"]
    world.rollouts_fail = False
    assert await step(world) == "r1-created"
    for _ in range(3):
        await step(world)
    assert sorted(c for c in world.calls if c.startswith("copy_check:")) == [
        "copy_check:code",
        "copy_check:if",
        "copy_check:maths",
    ]


async def test_a_huge_single_row_rejects_its_file_before_any_signature_and_the_others_play(world, monkeypatch):
    """One row over clean.MAX_ANSWERS_ROW_CHARS (distinct words, the copy check's worst case): the stage file is rejected
    while it is read, the copy check never signs the row, and everyone (the same miner's other stages too) plays."""
    signed: list[int] = []
    real_signature = driver.copy_stage.copy_check.signature

    def spy(text, *args, **kwargs):
        signed.append(len(text))
        return real_signature(text, *args, **kwargs)

    monkeypatch.setattr(driver.copy_stage.copy_check, "signature", spy)
    words = " ".join(f"w{i}" for i in range(clean.MAX_ANSWERS_ROW_CHARS // 7 + 1000))
    assert len(words) > clean.MAX_ANSWERS_ROW_CHARS
    long_rows = _long("maths", "b")
    huge = long_rows[:3] + [{"id": long_rows[3]["id"], "completion": words}] + long_rows[4:]
    world.add(A, {"maths": _long("maths", "a")})
    world.add(B, answers={"maths": huge})
    assert await _to_round_one(world) == "r1-created"
    maths = world.files[(B, "maths")]
    assert maths["rejected_at"] and clean.row_too_long_reason() in maths["rejected_reason"]
    assert not maths["cleaned_at"] and not any(c == f"upload:maths:{B}" for c in world.calls)
    assert signed and max(signed) < clean.MAX_ANSWERS_ROW_CHARS  # A's maths rows were signed, B's huge row never
    assert world.files[(A, "maths")]["copy_checked_at"]
    assert not world.files[(B, "if")]["rejected_at"] and not world.files[(A, "maths")]["rejected_at"]
    assert set(world.created(1)) == {A, B}


async def test_a_file_the_copy_check_cannot_read_is_rejected_after_bounded_retries_and_only_it(world, monkeypatch):
    """A cleaned file the copy check cannot load (here: its download fails every time) is retried SIDE_FILE_ATTEMPTS
    times, then only that file is rejected and round 1 starts; nobody plays unchecked answers meanwhile."""
    world.add(A)
    world.add(B)
    real_download = driver.reveal.download_to
    attempts = []

    async def download(key, path):
        if "side-copy-" in path and key == reveal.cleaned_object_key(TID, B, "if"):
            attempts.append(key)
            raise OSError("bucket read failed")
        return await real_download(key, path)

    monkeypatch.setattr(driver.reveal, "download_to", download)
    assert await step(world) == "pool"
    for _ in range(driver.SIDE_FILE_ATTEMPTS - 1):
        assert await step(world) == "prepare"
        assert not world.files[(B, "if")]["rejected_at"] and not any(c.startswith("create:") for c in world.calls)
    assert await step(world) == "prepare"  # the last attempt rejects the file; the next cycle checks the rest
    assert world.files[(B, "if")]["rejected_at"] and "copy check could not read" in world.files[(B, "if")]["rejected_reason"]
    assert len(attempts) == driver.SIDE_FILE_ATTEMPTS
    assert await step(world) == "r1-created"
    assert set(world.created(1)) == {A, B} and world.files[(A, "if")]["copy_checked_at"]
    assert not world.files[(B, "maths")]["rejected_at"] and not world.files[(A, "if")]["rejected_at"]


async def test_a_copy_check_that_cannot_run_rejects_its_stage_files_only_after_the_grace(world, monkeypatch):
    told = []

    async def notify(run, message):
        told.append(message)

    monkeypatch.setattr(driver, "_notify", notify)
    world.add(A, {"maths": _long("maths", "a")})
    world.rollouts_fail = True
    assert await step(world) == "pool"
    for _ in range(driver.SIDE_FILE_ATTEMPTS + 1):
        assert await step(world) == "prepare"  # before the grace: retried, nobody plays unchecked
    assert not world.files[(A, "maths")]["rejected_at"]
    alerts = [m for m in told if "copy check cannot run" in m]
    assert len(alerts) == 1 and "every file of the stage is rejected" in alerts[0]  # told before any file is dropped
    world.clock.now = AFTER + timedelta(hours=driver.SIDE_STAGE_GRACE_HOURS, minutes=1)
    assert await step(world) == "prepare"
    assert "copy check could not run in time" in world.files[(A, "maths")]["rejected_reason"]
    assert await step(world) == "r1-created"  # fail closed for that stage's files; the round is not held for good
    assert set(world.created(1)) == {A} and not world.files[(A, "if")]["rejected_at"]


async def test_the_smallest_files_are_cleaned_first(world, monkeypatch):
    order = []
    real = driver._clean_one

    async def spy(run, row):
        order.append((row["stage"], row["hotkey"]))
        return await real(run, row)

    monkeypatch.setattr(driver, "_clean_one", spy)
    monkeypatch.setattr(driver, "SIDE_PREP_CONCURRENCY", 1)
    big = [{"id": f"{PREFIX['code']}{i % N_QUESTIONS}", "completion": f"```\nprint({i})\n```"} for i in range(N_QUESTIONS // 2)]
    world.add(A, answers={"code": big})  # more rows than B's file (N_QUESTIONS // 3)
    world.add(B)
    assert await _to_round_one(world) == "r1-created"
    code = [hotkey for stage, hotkey in order if stage == "code"]
    assert code.index(B) < code.index(A)


async def test_the_real_review_leaves_a_copy_hold_alone(monkeypatch):
    row = dict(hotkey=B, code_review="needs_review", code_review_reason="if: copy check: 80% near-copies of hotkey-a",
               repo="r", commit_hash="c")  # fmt: skip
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


# --- Rounds, relay, publish (no boss in any round) ---------------------------------------------------------------------------


def _r1_vectors():
    return {
        "h1": [1.0] * 20,
        "h2": [1.0] * 16 + [0.0] * 4,
        "h3": [1.0] * 12 + [0.0] * 8,
        "h4": [1.0] * 10 + [0.0] * 10,
        "h5": [0.0] * 20,
    }


async def test_full_cascade_walk_relays_the_winner_without_the_boss(world):
    hotkeys = ["h1", "h2", "h3", "h4", "h5"]
    for h in hotkeys:
        world.add(h)
    assert await step(world) == "pool"
    assert await step(world) == "r1-created"
    # round 1 (IF): every entrant (no boss), all from the base model, each with its IF answers
    assert world.created(1) == hotkeys
    assert world.starts[1] == driver.BASE_START_MODEL and world.boss_entered == 0
    task1 = world.task_of(1)
    assert all(world.answers_urls[(task1, h)].endswith(f"{TID}/if/{h}/cleaned.json") for h in hotkeys)
    assert world.results[1]["stage"] == "if" and world.results[1]["start_model_repo"] == driver.BASE_START_MODEL
    assert [await step(world) for _ in range(3)] == ["r1-training"] * 3

    await _publish_round_one(world, _r1_vectors())
    r1 = world.results[1]
    assert r1["winner_hotkey"] == "h1" and r1["winner_repo"] == repo(1, "h1") and not r1["carried_forward"]
    # a field of 5 is within round 1's top 9: everyone advances, once reviewed
    assert r1["winner_revision"] == f"sha-{repo(1, 'h1')[-8:]}" and r1["advanced_hotkeys"] == hotkeys
    assert sorted(world.reviewed) == hotkeys
    assert r1["gates"] is None and r1["gates_passed"] is None  # no regression check runs in any round
    assert not r1["winner_is_boss"] and r1["boss_head_to_heads"] is None

    # round 2 (maths): round 1's reviewed field, every one from round 1's winner, the non-winners included
    assert world.rule_cost_calls == []
    assert await step(world) == "r2-created"
    assert world.rule_cost_calls == [("h1", repo(1, "h1"))]  # round 1's winner audit: one step per cycle beside round 2
    assert world.created(2) == hotkeys
    assert world.starts[2] == repo(1, "h1") and world.results[2]["start_model_repo"] == repo(1, "h1")
    assert world.results[2]["start_model_revision"] == r1["winner_revision"]
    task2 = world.task_of(2)
    assert world.answers_urls[(task2, "h2")].endswith(f"{TID}/maths/h2/cleaned.json")
    assert await step(world) == "r2-training"
    world.settle_round(
        2, {"h1": [1.0] * 19 + [0.0], "h2": [1.0] * 20, "h3": [1.0] * 16 + [0.0] * 4, "h4": [0.0] * 20, "h5": [0.0] * 20}
    )
    assert await step(world) == "r2-evals"
    assert await step(world) == "r2-published"
    r2 = world.results[2]
    assert r2["winner_hotkey"] == "h2" and r2["advanced_hotkeys"] == ["h2", "h1", "h3"]  # round 2 keeps 3

    # the final (code round): round 2's three advancers, all from round 2's winner, each with its code answers
    assert await step(world) == "final"
    call = world.final_calls[-1]
    assert call["finalists"] == ["h2", "h1", "h3"] and BOSS not in call["finalists"]
    assert call["start"] == repo(2, "h2") and world.results[FINAL]["stage"] == "code"
    assert call["answers_urls"] == {h: f"https://s3/{reveal.cleaned_object_key(TID, h, 'code')}" for h in ("h2", "h1", "h3")}
    world.final_done = True
    world.verdict = {"winner_hotkey": "h2", "verdict_text": "h2 takes the crown"}
    assert await step(world) == "awaiting-sign-off"
    # the driver never completes it: it records the winner and leaves the completion (the public release) to the sign-off
    assert world.status == TournamentStatus.ACTIVE and world.winner_hotkey == "h2"
    calls_before = list(world.calls)
    assert await step(world) == "awaiting-sign-off" and world.calls == calls_before
    assert sum(c.startswith("create:") for c in world.calls) == 2
    assert [c for c in world.calls if c.startswith("publish:")] == ["publish:1", "publish:2"]
    assert all(world.calls.count(f"upload:{s}:{h}") == 1 for s in STAGES for h in hotkeys)


async def test_a_restart_in_every_stage_does_nothing_twice(world):
    """Every step is run twice (a second process picking up the same database): the second never redoes work."""
    for h in ("h1", "h2"):
        world.add(h)
    seen = []

    async def twice():
        first = await step(world)
        before = list(world.calls)
        second = await step(world)
        new = [c for c in world.calls[len(before) :] if not c.startswith(("check:", "source:"))]
        seen.append((first, second, new))
        return first, second, new

    first, second, new = await twice()  # pool, then clean/scan/review/copy + r1 created
    assert (first, second) == ("pool", "r1-created")
    first, second, new = await twice()
    assert (first, second, new) == ("r1-training", "r1-training", [])
    world.settle_round(1, {"h1": [1.0] * 10, "h2": [0.0] * 10})
    first, second, new = await twice()
    assert (first, second) == ("r1-evals", "r1-published")
    first, second, new = await twice()
    assert (first, second) == ("r2-created", "r2-training") and not any(c.startswith("create:") for c in new)
    world.settle_round(2, {"h1": [1.0] * 10, "h2": [0.0] * 10})
    first, second, new = await twice()
    assert (first, second) == ("r2-evals", "r2-published")
    first, second, new = await twice()
    assert (first, second) == ("final", "final") and not any(c.startswith(("publish:", "create:")) for c in new)
    assert len(world.final_calls) == 2 and world.final_calls[0] == world.final_calls[1]
    assert world.calls.count("publish:1") == world.calls.count("publish:2") == 1
    assert sum(c.startswith("create:") for c in world.calls) == 2
    assert sum(c.startswith("collect:") for c in world.calls) == 2
    assert all(world.calls.count(f"upload:{s}:{h}") == 1 for s in STAGES for h in ("h1", "h2"))
    assert world.reviewed == ["h1", "h2"]  # each entry code reviewed once, after round 1
    assert sum(c.startswith("copy_check:") for c in world.calls) == 3


async def test_the_winner_is_the_best_combined_score_not_the_best_test_score(world):
    for h in ("h1", "h2", "h3"):
        world.add(h)
    assert await _to_round_one(world) == "r1-created"
    world.term_totals = {(1, "h2"): 0.25 * 0.8, (1, "h1"): 0.25 * 0.1}  # h2: +0.20, h1: +0.025
    await _publish_round_one(world, {"h1": [0.7] * 10, "h2": [0.6] * 10, "h3": [0.0] * 10})
    r1 = world.results[1]
    assert r1["winner_hotkey"] == "h2"  # 0.80 against 0.725: h1 wins the test split and loses the round
    assert [c["hotkey"] for c in r1["candidates_tried"]] == ["h2"] and r1["gates"] is None
    players, means = world.term_calls[0][1], world.term_calls[0][2]
    assert sorted(players) == ["h1", "h2", "h3"] and means["h1"] == pytest.approx(0.7)  # the test means, terms not added yet
    assert r1["advanced_hotkeys"] == ["h2", "h1", "h3"]
    assert await step(world) == "r2-created"
    assert world.starts[2] == repo(1, "h2")


async def test_nobody_with_full_weights_carries_the_start_model_forward(world):
    for h in ("h1", "h2"):
        world.add(h)
    assert await _to_round_one(world) == "r1-created"
    world.rejected_repos = {repo(1, "h1"): "has adapter_config.json", repo(1, "h2"): "has adapter_config.json"}
    await _publish_round_one(world, {"h1": [1.0] * 10, "h2": [0.0] * 10})
    r1 = world.results[1]
    assert r1["carried_forward"] and r1["winner_hotkey"] is None
    assert [c["hotkey"] for c in r1["candidates_tried"]] == ["h1", "h2"]  # both were tried, no boss
    assert world.calls.count("check:" + repo(1, "h1")) == 1  # the only check a candidate meets


async def test_term_evals_still_running_hold_the_round_before_its_cut(world):
    world.add("h1")
    world.terms_wait = True
    assert await _to_round_one(world) == "r1-created"
    world.settle_round(1, {"h1": [1.0] * 10})
    assert await step(world) == "r1-evals"
    assert [await step(world) for _ in range(2)] == ["r1-terms"] * 2
    assert world.results[1]["published_at"] is None and len(world.term_calls) == 2  # called again each cycle
    assert not any(c.startswith("check:") for c in world.calls)  # no cut, no winner before every term is stored
    world.terms_wait = False
    assert await step(world) == "r1-published"
    assert world.results[1]["winner_hotkey"] == "h1"


async def test_the_boss_and_a_player_without_a_repo_get_no_term_eval(world):
    for h in ("h1", "h2"):
        world.add(h)
    assert await _to_round_one(world) == "r1-created"
    await _publish_round_one(world, {"h1": [1.0] * 10, "h2": [0.5] * 10, driver.BOSS_HOTKEY: [0.9] * 10})
    assert sorted(world.term_calls[0][1]) == ["h1", "h2"]


async def test_a_winner_repo_that_is_not_full_weights_is_passed_over(world):
    for h in ("h1", "h2"):
        world.add(h)
    assert await _to_round_one(world) == "r1-created"
    world.rejected_repos = {repo(1, "h1"): "has adapter_config.json (a LoRA adapter)"}
    await _publish_round_one(world, {"h1": [1.0] * 10, "h2": [1.0] * 6 + [0.0] * 4})
    r1 = world.results[1]
    assert r1["winner_hotkey"] == "h2"
    assert r1["candidates_tried"][0]["rejected"].startswith("has adapter_config.json")
    assert r1["advanced_hotkeys"] == ["h2"]  # an adapter fails the round: not carried to round 2
    assert await step(world) == "r2-created"
    assert world.created(2) == ["h2"] and world.starts[2] == repo(1, "h2")


async def test_an_adapter_upload_in_round_one_fails_its_eval_and_is_not_in_round_two(world):
    """Full weights only: no adapters (LoRA/PEFT). h1 uploads an adapter: the evaluator refuses it (the repo's own
    failure, single_grpo_absolute.FULL_WEIGHTS_ONLY_REASON), so h1 has no round 1 vector, is not in the cut and does not
    play round 2."""
    for h in ("h1", "h2", "h3"):
        world.add(h)
    assert await _to_round_one(world) == "r1-created"
    await _publish_round_one(world, {"h2": [1.0] * 8 + [0.0] * 2, "h3": [1.0] * 5 + [0.0] * 5})  # h1: eval failed
    r1 = world.results[1]
    assert r1["winner_hotkey"] == "h2" and "h1" not in r1["advanced_hotkeys"]
    assert await step(world) == "r2-created"
    assert "h1" not in world.created(2) and world.starts[2] == repo(1, "h2")


async def test_a_boss_row_in_a_round_is_never_a_winner_an_advancer_or_a_player(world):
    for h in ("h1", "h2"):
        world.add(h)
    assert await _to_round_one(world) == "r1-created"
    assert BOSS not in world.created(1)
    await _publish_round_one(world, {"h1": [1.0] * 5 + [0.0] * 5, "h2": [0.0] * 10, BOSS: [1.0] * 10})  # a stray row
    r1 = world.results[1]
    assert r1["winner_hotkey"] == "h1" and not r1["winner_is_boss"] and r1["advanced_hotkeys"] == ["h1", "h2"]
    assert BOSS not in [c["hotkey"] for c in r1["candidates_tried"]] and r1["boss_head_to_heads"] is None
    assert await step(world) == "r2-created"
    assert world.starts[2] == repo(1, "h1") and world.created(2) == ["h1", "h2"]


async def test_round_one_needs_no_boss_script(world):
    world.add("h1")
    world.boss_missing = True  # the boss plays no round: its script is not asked for
    assert await _to_round_one(world) == "r1-created"
    assert world.boss_entered == 0 and world.created(1) == ["h1"]


R1_KEEP = advance.ROUND_KEEP[1]


async def _tied_round_one(world, tied):
    """R1_KEEP - 1 clear leaders and the tied players, round 1 published; (the advanced, the round's IF pool seed)."""
    leaders = [f"top{i}" for i in range(R1_KEEP - 1)]
    for h in leaders + list(tied):
        world.add(h)
    assert await _to_round_one(world) == "r1-created"
    vectors = {h: [1.0] * 10 for h in leaders}
    for h, (mean, term_total) in tied.items():
        vectors[h] = [1.0] * round(mean * 10) + [0.0] * (10 - round(mean * 10))
        world.term_totals[(1, h)] = term_total
    await _publish_round_one(world, vectors)
    (seed,) = {r["seed"] for r in world.pool if r["stage"] == "if"}
    return world.results[1]["advanced_hotkeys"], seed


async def test_a_tie_at_the_cut_goes_to_the_higher_test_mean(world):
    advanced, _ = await _tied_round_one(world, {"a": (0.6, 0.0), "b": (0.5, 0.1)})  # both score 0.60
    assert len(advanced) == R1_KEEP and "a" in advanced and "b" not in advanced


async def test_a_full_tie_at_the_cut_is_drawn_from_the_weeks_pool_seed(world):
    advanced, seed = await _tied_round_one(world, {"x": (0.6, 0.0), "y": (0.6, 0.0)})
    first = min(("x", "y"), key=lambda h: advance.tie_draw(seed, h))
    assert len(advanced) == R1_KEEP and first in advanced and ({"x", "y"} - {first}).isdisjoint(advanced)


async def test_a_failed_training_drops_that_player_only(world):
    for h in ("h1", "h2"):
        world.add(h)
    assert await _to_round_one(world) == "r1-created"
    task_id = world.task_of(1)
    world.training[task_id] = {"h1": "success", "h2": "failure"}
    world.evaluations[task_id] = [{"hotkey": "h1", "evaluation_status": "success"}]
    world.vectors[1] = {"h1": [1.0] * 10}
    assert await step(world) == "r1-evals"
    assert await step(world) == "r1-published"
    assert await step(world) == "r2-created"
    assert world.created(2) == ["h1"]


async def test_round_creation_error_is_retried_not_fatal(world, monkeypatch):
    world.add(A)
    assert await step(world) == "pool"
    real = rounds.create_side_round_task

    async def broken(*args, **kwargs):
        raise rounds.SideRoundError("no task factory for side stage 'if'")

    monkeypatch.setattr(rounds, "create_side_round_task", broken)
    assert await step(world) == "r1-hold"
    assert world.results[1]["start_model_repo"] == driver.BASE_START_MODEL  # the start stands for the retry
    monkeypatch.setattr(rounds, "create_side_round_task", real)
    assert await step(world) == "r1-created"


async def test_a_final_past_its_budget_keeps_running_and_the_operators_are_told_once(world, monkeypatch):
    """The budget is an alert, never a stop: past it the final is still called every cycle (a benchmark it runs is never
    stopped for time); an operator's verdict (final_operator.py, only while no benchmark run is live) ends it; the sign-off
    completes it."""
    monkeypatch.setattr(driver, "_OPERATOR_ALERTED", set())
    world.add("h1")
    assert await _to_round_one(world) == "r1-created"
    await _publish_round_one(world, {"h1": [1.0] * 10})
    assert await step(world) == "r2-created"
    world.settle_round(2, {"h1": [1.0] * 10})
    assert await step(world) == "r2-evals"
    assert await step(world) == "r2-published"
    assert await step(world) == "final"
    assert world.final_calls[-1]["finalists"] == ["h1"]
    world.clock.now = AFTER + timedelta(hours=driver.final_stage_hours(), minutes=1)
    assert await step(world) == "final-over-budget"
    assert await step(world) == "final-over-budget"
    assert len(world.final_calls) == 3 and world.status == TournamentStatus.ACTIVE
    assert driver._OPERATOR_ALERTED == {TID}
    # the final finishes by itself, however late: it is played out and waits for the sign-off
    world.final_done = True
    assert await step(world) == "awaiting-sign-off"
    assert world.status == TournamentStatus.ACTIVE


async def test_an_operator_verdict_past_the_budget_leaves_the_tournament_to_the_sign_off(world, monkeypatch):
    monkeypatch.setattr(driver, "_OPERATOR_ALERTED", set())
    world.add("h1")
    assert await _to_round_one(world) == "r1-created"
    await _publish_round_one(world, {"h1": [1.0] * 10})
    assert await step(world) == "r2-created"
    world.settle_round(2, {"h1": [1.0] * 10})
    assert await step(world) == "r2-evals"
    assert await step(world) == "r2-published"
    world.clock.now = AFTER + timedelta(hours=driver.final_stage_hours(), minutes=1)
    assert await step(world) == "final-over-budget"
    world.verdict = {"verdict_text": "concluded by an operator", "winner_hotkey": None}
    assert await step(world) == "awaiting-sign-off"
    assert world.status == TournamentStatus.ACTIVE and world.winner_hotkey == BOSS and len(world.final_calls) == 1


async def test_a_final_past_12_hours_still_runs_within_its_budget(world):
    """The finalists' training (all three at once) already takes 4 h: the budget covers training, the code eval, the
    gates and every Lium attempt, so the final is still called 13 h after round 2."""
    world.add("h1")
    assert await _to_round_one(world) == "r1-created"
    await _publish_round_one(world, {"h1": [1.0] * 10})
    assert await step(world) == "r2-created"
    world.settle_round(2, {"h1": [1.0] * 10})
    assert await step(world) == "r2-evals"
    assert await step(world) == "r2-published"
    world.clock.now = AFTER + timedelta(hours=13)
    assert await step(world) == "final"
    world.final_done = True
    assert await step(world) == "awaiting-sign-off"


def test_the_final_budget_covers_every_step(monkeypatch):
    from ops.tools.benchmarks import constants as bcst
    from validator.side_tournament import lium
    from validator.tournament import gpu_requirements as gpu

    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", False)
    # the three finalists train at once: 3 x 2 H100 fit the 8-GPU box, one window
    assert stages.FINAL_FIELD * gpu.SIDE_FINAL_GPU_REQUIREMENT.gpu_count <= gpu.SIDE_BOX_GPU_COUNT
    parts = (
        gpu.SIDE_FINAL_HOURS
        + driver.SIDE_FINAL_EVAL_HOURS
        + driver.SIDE_FINAL_GATE_HOURS
        + lium.LIUM_ATTEMPTS * lium.LIUM_RUN_ESTIMATE_S / 3600
        + driver.SIDE_FINAL_VERIFY_HOURS
    )
    without_tb2 = driver.final_stage_hours({})
    assert without_tb2 >= parts > 12
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", True)
    # TB2 (both models at once, then each one's verification) runs alongside the crown runner: the longer branch counts
    crown = lium.LIUM_ATTEMPTS * lium.LIUM_RUN_ESTIMATE_S / 3600 + driver.SIDE_FINAL_VERIFY_HOURS
    with_tb2 = driver.final_stage_hours({})
    assert with_tb2 >= parts - crown + max(crown, driver.tb2_hours()) and with_tb2 == 30.83
    assert driver.tb2_hours() == (lium.tb2_run_estimate_s() + lium.tb2_verify_estimate_s()) / 3600
    assert driver.final_stage_hours({"SIDE_FINAL_STAGE_HOURS": "50"}) == 50.0
    for bad in ("x", "-3", "0", "nan"):  # a bad override is logged and the computed budget used
        assert driver.final_stage_hours({"SIDE_FINAL_STAGE_HOURS": bad}) == with_tb2


async def test_round_keep_is_the_cascade_cut():
    assert advance.ROUND_KEEP == {1: stages.R2_FIELD, 2: stages.FINAL_FIELD} == {1: 9, 2: 3}
    assert driver.SIDE_ROUND_NUMBERS == (1, 2) and driver.FINAL_STAGE.round_number == FINAL
    assert [item.stage.value for item in driver.CASCADE_ROUNDS] == ["if", "maths"]


async def test_a_stage_loader_without_a_configured_question_set_holds(monkeypatch):
    monkeypatch.delenv("SIDE_DATASET_VERSION_CODE", raising=False)
    monkeypatch.delenv("SIDE_DATASET_MANIFEST_SHA256_CODE", raising=False)
    import dataclasses

    monkeypatch.setitem(
        stages.STAGES,
        stages.Stage.CODE,
        dataclasses.replace(stages.STAGES[stages.Stage.CODE], dataset_version=None, dataset_manifest_sha256=None),
    )
    with pytest.raises(stages.StageDatasetNotConfigured):  # a NotImplementedError: the pool stage holds
        await driver.load_stage_manifest_source(None, stages.Stage.CODE)
    with pytest.raises(stages.StageDatasetNotConfigured):
        await driver.load_stage_records(None, SimpleNamespace(ds="side-code:v1"), ["i1"], stage="code")


def _stage_set(monkeypatch, stage, train_rows, test_rows, audit=None, audit_sha256=None):
    """stage_data.stage_files / load_stage_dataset faked: the stage's file set is side-<stage>:v1, its one questions file
    test_rows then train_rows (once when they are the same list), every row with every column (None where it has none).
    audit: the bytes of a pinned pool audit in the bucket (MISSING: pinned but not stored), pinned at audit_sha256
    (default: its own sha256)."""
    import hashlib

    from datasets import Dataset

    from validator.side_tournament import stage_data

    prefix = f"side/datasets/{stage}/v1/"
    pinned = {}
    if audit is not None:
        digest = audit_sha256 or (hashlib.sha256(audit).hexdigest() if isinstance(audit, bytes) else "f" * 64)
        pinned = {"pool_audit_file": "cheatable.json", "pool_audit_sha256": digest}

        async def download_file(bucket, key, path):
            assert key == prefix + "cheatable.json"
            if audit is MISSING:
                raise OSError("NoSuchKey")
            with open(path, "wb") as f:
                f.write(audit)

        monkeypatch.setattr(stage_data, "async_minio_client", SimpleNamespace(download_file=download_file))
    dataset = stages.StageDataset(stages.as_stage(stage), "v1", prefix, "a" * 64, "pool.jsonl", **pinned)
    files = stage_data.StageFiles(dataset, "https://s3/pool", QUESTIONS_SHA256)
    rows = list(test_rows) + ([] if train_rows is test_rows else list(train_rows))
    columns = list(dict.fromkeys(name for row in rows for name in row))
    rows = [{name: row.get(name) for name in columns} for row in rows]

    async def stage_files(name):
        assert stages.as_stage(name) == stages.as_stage(stage)
        return files

    async def load(given):
        assert given is files
        return Dataset.from_list(rows)

    monkeypatch.setattr(stage_data, "stage_files", stage_files)
    monkeypatch.setattr(stage_data, "load_stage_dataset", load)


MISSING = object()
QUESTIONS_SHA256 = "2" * 64  # the faked questions file's manifest sha256


def _code_row(qid):
    extra = {"task_id": qid, "tests": [{"input": qid, "output": qid[::-1]}]}
    return {"prompt": f"Print {qid} reversed.", "extra": json.dumps(extra)}


def _audit(excluded, questions_sha256=QUESTIONS_SHA256, complete=True):
    doc = {"questions_sha256": questions_sha256, "complete": complete, "pool_excluded": {q: ["cluster"] for q in excluded}}
    return json.dumps(doc).encode()


CODE_ROWS = [_code_row(f"c{i}") for i in range(1100)]  # 100 excluded: exactly the code pool's 1,000 left
CODE_EXCLUDED = {f"c{i}" for i in range(0, 1100, 11)}


async def test_the_code_pool_source_carries_its_audit_exclusions(monkeypatch):
    _stage_set(monkeypatch, "code", CODE_ROWS, CODE_ROWS, audit=_audit(CODE_EXCLUDED))
    source = await driver.load_stage_source(SimpleNamespace(), "code")
    assert source.pool_excluded == CODE_EXCLUDED and len(source.candidates) == 1100


def _real_code_loader(world, monkeypatch):
    """The world's sources, but the code stage through the real loader (load_stage_manifest_source) and its pool audit."""
    fake = driver.load_stage_source

    async def source(config, stage):
        if stages.as_stage(stage) is stages.Stage.CODE:
            return await driver.load_stage_manifest_source(config, stages.Stage.CODE)
        return await fake(config, stage)

    monkeypatch.setattr(driver, "load_stage_source", source)


async def test_the_code_pool_never_draws_an_audit_excluded_question(world, monkeypatch):
    _stage_set(monkeypatch, "code", CODE_ROWS, CODE_ROWS, audit=_audit(CODE_EXCLUDED))
    _real_code_loader(world, monkeypatch)
    world.add(A)
    assert await step(world) == "pool"
    code = {r["question_id"] for r in world.pool if r["stage"] == "code"}
    assert code <= {f"c{i}" for i in range(1100)} - CODE_EXCLUDED and len(code) == stages.spec("code").pool_size  # none excluded
    for stage in ("if", "maths"):  # unchanged: their full pools from their own sets
        rows = [r for r in world.pool if r["stage"] == stage]
        assert len(rows) == stages.spec(stage).pool_size and all(r["question_id"].startswith(PREFIX[stage]) for r in rows)


def _tagged_code_row(qid, strength, tier="main"):
    extra = {"task_id": qid, "test_strength": strength, "tier": tier, "tests": [{"input": qid, "output": qid[::-1]}]}
    return {"prompt": f"Print {qid} reversed.", "extra": json.dumps(extra)}


async def test_the_code_pool_is_drawn_stratified_and_never_draws_a_train_only_question(world, monkeypatch):
    """Through the driver (pool_source_of_rows, _draw_pools): the questions file's test_strength and tier tags reach the
    draw, so every split gets at least a third strong-test questions, at most half of the strong ones are drawn, and a
    train_only question (rStar: no reference solution) is never drawn, strong tests or not."""
    rows = [_tagged_code_row(f"s{i}", "strong") for i in range(700)]
    rows += [_tagged_code_row(f"w{i}", "weak") for i in range(700)]
    rows += [_tagged_code_row(f"r{i}", "strong", pool.TIER_TRAIN_ONLY) for i in range(300)]
    rows += [_tagged_code_row(f"rw{i}", "weak", pool.TIER_TRAIN_ONLY) for i in range(300)]
    _stage_set(monkeypatch, "code", rows, rows, audit=_audit(set()))
    _real_code_loader(world, monkeypatch)
    source = await driver.load_stage_source(SimpleNamespace(), "code")
    tags = {c.id: (c.test_strength, c.tier) for c in source.candidates}
    assert tags["s1"] == ("strong", "main") and tags["r1"] == ("strong", pool.TIER_TRAIN_ONLY)
    world.add(A)
    assert await step(world) == "pool"
    drawn = [r for r in world.pool if r["stage"] == "code"]
    assert len(drawn) == stages.spec("code").pool_size
    assert not any(r["question_id"].startswith("r") for r in drawn)  # no train_only row, in any split
    by_split: dict[str, list[str]] = {}
    for r in drawn:
        by_split.setdefault(r["split"], []).append(r["question_id"])
    assert set(by_split) == {"final"}
    for ids in by_split.values():
        assert sum(q.startswith("s") for q in ids) >= len(ids) * pool.STRONG_MIN_SHARE
    assert sum(r["question_id"].startswith("s") for r in drawn) <= 700 * pool.STRONG_MAX_DRAWN_SHARE


async def test_a_tagged_code_set_too_small_for_its_splits_holds_every_pool_and_alerts_once(world, monkeypatch):
    """A tagged set with fewer drawable strong-test questions than the splits need (pool.min_strong_needed) holds the draw
    of every stage, and the operators are told once, with the numbers and the held stages, not only in the log."""
    rows = [_tagged_code_row(f"s{i}", "strong") for i in range(100)]
    rows += [_tagged_code_row(f"w{i}", "weak") for i in range(1500)]
    _stage_set(monkeypatch, "code", rows, rows, audit=_audit(set()))
    _real_code_loader(world, monkeypatch)
    monkeypatch.setattr(driver, "_POOL_HOLD_ALERTED", set())
    world.config.discord_url = "https://discord.invalid/webhook"
    sent = []

    async def fake_send(url, message):
        sent.append(message)

    monkeypatch.setattr(driver, "send_to_discord", fake_send)
    world.add(A)
    assert await step(world) == "pool-hold"
    assert await step(world) == "pool-hold"
    assert not world.pool  # neither IF nor maths is drawn while code cannot be
    assert len(sent) == 1
    assert "at least 334 drawable strong-test questions" in sent[0] and "50 of the 100" in sent[0]
    assert "held: if, maths, code" in sent[0] and "SIDE_POOL_SPLITS_CODE" in sent[0]


async def test_a_missing_or_wrong_mcq_source_file_holds_every_pool_and_alerts_once(world, monkeypatch, tmp_path):
    """Review L5 (c8950806): round 1's MCQ term reads the SuperGPQA file after training; a missing or wrong file is found
    at the draw (driver.check_term_sources) and holds every pool with the pool-hold alert naming SIDE_SUPERGPQA_PATH."""
    from ops.tools.benchmarks import supergpqa

    monkeypatch.setattr(driver, "check_term_sources", REAL_CHECK_TERM_SOURCES)
    monkeypatch.setattr(driver, "_POOL_HOLD_ALERTED", set())
    monkeypatch.delenv("SIDE_SUPERGPQA_PATH", raising=False)
    world.config.discord_url = "https://discord.invalid/webhook"
    sent = []

    async def fake_send(url, message):
        sent.append(message)

    monkeypatch.setattr(driver, "send_to_discord", fake_send)
    world.add(A)
    assert await step(world) == "pool-hold" and not world.pool
    wrong = tmp_path / "SuperGPQA-all.jsonl"
    wrong.write_text("{}\n")
    monkeypatch.setenv("SIDE_SUPERGPQA_PATH", str(wrong))
    assert await step(world) == "pool-hold" and not world.pool
    assert len(sent) == 1 and "SuperGPQA is not configured" in sent[0] and "until SIDE_SUPERGPQA_PATH is fixed" in sent[0]
    assert "held: if, maths, code" in sent[0]
    with pytest.raises(driver.TermSourceUnavailable, match="not the pinned"):
        driver.check_term_sources()
    monkeypatch.setattr(supergpqa, "check_file", lambda: str(wrong))
    assert await step(world) == "pool"


async def test_the_boilerplate_corpus_leaves_out_train_only_questions(monkeypatch):
    """The answers scan's boilerplate filter counts document frequencies over the human problems only: train_only
    (synthetic) rows stay candidates (known ids) but are not in the corpus."""
    seen = {}

    def spy_build(stage, pool_items, corpus_items=None):
        seen["pool"] = [p for p, _ in pool_items]
        seen["corpus"] = [p for p, _ in corpus_items]
        return "index"

    monkeypatch.setattr(driver.scan, "build_stage_index", spy_build)
    candidates = [
        pool.Candidate(id="m1", prompt="main one", answer="", test_strength="weak", tier="main"),
        pool.Candidate(id="m2", prompt="main two", answer="", test_strength="strong", tier="main"),
        pool.Candidate(id="r1", prompt="synthetic", answer="", test_strength="strong", tier=pool.TIER_TRAIN_ONLY),
    ]
    run = driver._Run(TID, SimpleNamespace(psql_db=None))
    run._sources["code"] = driver.PoolSource(build_id=None, candidates=candidates, known_ids={c.id for c in candidates})
    run.pool_rows["code"] = [{"question_id": "m1", "split": "final"}]
    assert await run.index("code") == "index"
    assert seen == {"pool": ["main one"], "corpus": ["main one", "main two"]}


def _published_seeds(world):
    """What GET /v1/cascade/pool-seeds shows per stage, from the world's pool rows (side_sql.get_side_pool_seeds)."""
    out = {}
    for row in world.pool:
        entry = out.setdefault(row["stage"], dict(
            stage=row["stage"], seed=row["seed"], build_id=row["build_id"], source_ref=row["source_ref"],
            pool_excluded_sha256=row["pool_excluded_sha256"], candidates_sha256=row["candidates_sha256"], split_sizes={},
        ))  # fmt: skip
        entry["split_sizes"][row["split"]] = entry["split_sizes"].get(row["split"], 0) + 1
    return out


async def test_the_published_seeds_recompute_every_stored_pool(world, monkeypatch):
    from ops.tools.side_tournament import recompute_pool_draw

    _stage_set(monkeypatch, "code", CODE_ROWS, CODE_ROWS, audit=_audit(CODE_EXCLUDED))
    _real_code_loader(world, monkeypatch)
    world.add(A)
    assert await step(world) == "pool"
    seeds = _published_seeds(world)
    assert len({entry["seed"] for entry in seeds.values()}) == 3  # one seed per stage
    code = await driver.load_stage_manifest_source(None, stages.Stage.CODE)
    sources = {"if": (QUESTIONS["if"], frozenset()), "maths": (QUESTIONS["maths"], frozenset()),
               "code": (code.candidates, code.pool_excluded)}  # fmt: skip
    assert seeds["code"]["pool_excluded_sha256"] == pool.excluded_ids_sha256(CODE_EXCLUDED)
    assert seeds["code"]["candidates_sha256"] == pool.excluded_ids_sha256({f"c{i}" for i in range(1100)})
    for stage, (candidates, exclude) in sources.items():
        splits = recompute_pool_draw.recompute_stage_draw(seeds[stage], candidates, exclude)
        recompute_pool_draw.compare_with_pool(stage, splits, world.pool)  # the same questions in the same splits
    with pytest.raises(recompute_pool_draw.DrawMismatch):  # another exclude list is caught by its hash
        recompute_pool_draw.recompute_stage_draw(seeds["code"], code.candidates, frozenset())
    with pytest.raises(recompute_pool_draw.DrawMismatch, match="candidate ids"):  # another question set too
        recompute_pool_draw.recompute_stage_draw(seeds["code"], code.candidates[1:], code.pool_excluded)
    wrong = dict(seeds["if"], seed=pool.derive_seed("other secret", TID, "if"))
    with pytest.raises(recompute_pool_draw.DrawMismatch):  # another seed draws another pool
        redrawn = recompute_pool_draw.recompute_stage_draw(wrong, QUESTIONS["if"], ())
        recompute_pool_draw.compare_with_pool("if", redrawn, world.pool)


def _public_code_set(monkeypatch, rows=CODE_ROWS, excluded=CODE_EXCLUDED):
    """The code stage's file set as the public bucket serves it: {url: bytes}, with the manifest and the audit pinned."""
    import dataclasses
    import hashlib

    questions = "".join(json.dumps(row) + "\n" for row in rows).encode()
    questions_sha256 = hashlib.sha256(questions).hexdigest()
    manifest = json.dumps({"files": {"questions.jsonl": {"sha256": questions_sha256}}}).encode()
    audit = _audit(excluded, questions_sha256=questions_sha256)
    monkeypatch.setitem(stages.STAGES, stages.Stage.CODE, dataclasses.replace(
        stages.STAGES[stages.Stage.CODE], dataset_version="v1", dataset_manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        dataset_pool_audit_sha256=hashlib.sha256(audit).hexdigest(),
    ))  # fmt: skip
    base = "https://public.example/bucket"
    prefix = f"{base}/side/datasets/code/v1/"
    return base, {prefix + "manifest.json": manifest, prefix + "questions.jsonl": questions, prefix + "cheatable.json": audit}


def _serve(monkeypatch, objects):
    import hashlib

    import httpx

    from ops.tools.side_tournament import recompute_pool_draw

    fetched = []

    def download(url, path):
        fetched.append(url)
        if url not in objects:
            raise httpx.HTTPStatusError("401", request=httpx.Request("GET", url), response=httpx.Response(401))
        with open(path, "wb") as f:
            f.write(objects[url])
        return hashlib.sha256(objects[url]).hexdigest()

    monkeypatch.setattr(recompute_pool_draw, "download", download)
    return fetched


async def test_anyone_recomputes_the_code_draw_from_the_public_stage_files(monkeypatch, tmp_path, capsys):
    from ops.tools.side_tournament import recompute_pool_draw

    base, objects = _public_code_set(monkeypatch)
    fetched = _serve(monkeypatch, objects)
    source = recompute_pool_draw.public_stage_source("code", recompute_pool_draw.bucket_file_urls(base), str(tmp_path))
    assert sorted(fetched) == sorted(objects)  # manifest, questions file and audit, each once, no credential
    _stage_set(monkeypatch, "code", CODE_ROWS, CODE_ROWS, audit=_audit(CODE_EXCLUDED))
    validator_side = await driver.load_stage_manifest_source(None, stages.Stage.CODE)
    assert [c.id for c in source.candidates] == [c.id for c in validator_side.candidates]
    assert source.pool_excluded == validator_side.pool_excluded == CODE_EXCLUDED and source.source_ref == "side-code:v1"

    seed = pool.derive_seed("secret", TID, "code")
    splits = pool.draw_stage_pool(validator_side.candidates, seed, "code", exclude=validator_side.pool_excluded)
    entry = dict(stage="code", seed=seed, build_id=None, source_ref="side-code:v1",
                 pool_excluded_sha256=pool.excluded_ids_sha256(validator_side.pool_excluded),
                 candidates_sha256=pool.candidate_ids_sha256(validator_side.candidates),
                 split_sizes={k: len(v) for k, v in splits.items() if v})  # fmt: skip
    rows = [dict(stage="code", split=k, question_id=q) for k, ids in splits.items() for q in ids]
    assert recompute_pool_draw.run({"stages": [entry]}, recompute_pool_draw.bucket_file_urls(base), rows, str(tmp_path)) == 0
    out = capsys.readouterr().out
    assert f"code final: 500 questions, sha256 {recompute_pool_draw.split_sha256(splits['final'])}" in out


async def test_a_public_file_that_is_not_the_pinned_one_or_cannot_be_read_is_a_mismatch(monkeypatch, tmp_path, capsys):
    from ops.tools.side_tournament import recompute_pool_draw

    base, objects = _public_code_set(monkeypatch)
    entry = dict(stage="code", seed="s" * 64, source_ref="side-code:v1")
    questions = next(url for url in objects if url.endswith("questions.jsonl"))
    _serve(monkeypatch, {**objects, questions: objects[questions] + b"\n"})
    with pytest.raises(recompute_pool_draw.DrawMismatch, match="pinned"):
        recompute_pool_draw.public_stage_source("code", recompute_pool_draw.bucket_file_urls(base), str(tmp_path))
    manifest = next(url for url in objects if url.endswith("manifest.json"))
    _serve(monkeypatch, {**objects, manifest: b"{}"})
    with pytest.raises(recompute_pool_draw.DrawMismatch, match="manifest"):
        recompute_pool_draw.public_stage_source("code", recompute_pool_draw.bucket_file_urls(base), str(tmp_path))
    _serve(monkeypatch, {})  # a bucket that answers 401
    assert recompute_pool_draw.run({"stages": [entry]}, recompute_pool_draw.bucket_file_urls(base), None, str(tmp_path)) == 1
    assert "MISMATCH code" in capsys.readouterr().out


async def test_the_recompute_reads_the_stage_files_from_the_public_api_by_default(monkeypatch, tmp_path):
    """Without --base-url the tool reads each file from GET /cascade/stage-files of the public API, for the seeds'
    tournament; with it, from the bucket keys."""
    from ops.tools.side_tournament import recompute_pool_draw

    base, objects = _public_code_set(monkeypatch)
    api = recompute_pool_draw.PUBLIC_API_URL
    kinds = {"manifest.json": "manifest", "questions.jsonl": "questions", "cheatable.json": "pool_audit"}
    served = {
        f"{api}/cascade/stage-files?tournament_id=t-1&stage=code&file={kinds[url.rsplit('/', 1)[1]]}": body
        for url, body in objects.items()
    }
    fetched = _serve(monkeypatch, served)
    urls = recompute_pool_draw.api_file_urls(api, "t-1")
    source = recompute_pool_draw.public_stage_source("code", urls, str(tmp_path))
    assert sorted(fetched) == sorted(served) and source.source_ref == "side-code:v1"

    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps({"tournament_id": "t-1", "stages": []}))
    used = []
    monkeypatch.setattr(recompute_pool_draw, "run", lambda seeds, urls, rows, scratch, stage_rules=False: used.append(urls) or 0)
    monkeypatch.setattr("sys.argv", ["recompute_pool_draw", str(seeds)])
    with pytest.raises(SystemExit):
        recompute_pool_draw.main()
    dataset = stages.stage_dataset(stages.Stage.CODE)
    assert used[0](dataset, "questions") == f"{api}/cascade/stage-files?tournament_id=t-1&stage=code&file=questions"
    monkeypatch.setattr("sys.argv", ["recompute_pool_draw", str(seeds), "--base-url", base])
    with pytest.raises(SystemExit):
        recompute_pool_draw.main()
    assert used[1](dataset, "manifest") == f"{base}/side/datasets/code/v1/manifest.json"


@pytest.mark.parametrize(
    "audit, audit_sha256",
    [
        (_audit(CODE_EXCLUDED), "0" * 64),  # not the pinned file
        (_audit(CODE_EXCLUDED, questions_sha256="9" * 64), None),  # an audit of another questions file
        (_audit(CODE_EXCLUDED, complete=False), None),  # a slice
        (b"{not json", None),
        (MISSING, None),  # pinned but not in the bucket
    ],
    ids=["sha256-mismatch", "questions-sha256-mismatch", "incomplete", "unreadable", "missing"],
)
async def test_a_bad_or_missing_code_pool_audit_holds_every_pool(world, monkeypatch, audit, audit_sha256):
    from validator.tasks.datasets.fetch import DataFetchError

    _stage_set(monkeypatch, "code", CODE_ROWS, CODE_ROWS, audit=audit, audit_sha256=audit_sha256)
    with pytest.raises(DataFetchError):
        await driver.load_stage_manifest_source(SimpleNamespace(), stages.Stage.CODE)
    _real_code_loader(world, monkeypatch)
    world.add(A)
    assert await step(world) == "pool-hold"
    assert not world.pool  # no stage drawn, the code pool never without its exclusions
    _stage_set(monkeypatch, "code", CODE_ROWS, CODE_ROWS, audit=_audit(CODE_EXCLUDED))  # fixed: the next step draws
    assert await step(world) == "pool"
    assert not {r["question_id"] for r in world.pool if r["stage"] == "code"} & CODE_EXCLUDED


async def test_stages_without_a_pinned_audit_draw_without_exclusions(monkeypatch):
    _stage_set(monkeypatch, "if", [_if_row("i1", "lantern")], [_if_row("i2", "orchid")])
    assert (await driver.load_stage_source(SimpleNamespace(), "if")).pool_excluded == frozenset()
    _stage_set(monkeypatch, "maths", [_maths_row("t2", "7", ["x"])], [_maths_row("t1", "42")])
    assert (await driver.load_stage_source(SimpleNamespace(), "maths")).pool_excluded == frozenset()


def _if_row(qid, keyword):
    extra = {"id": qid, "instruction_ids": ["keywords:existence"], "kwargs": [{"keywords": [keyword]}]}
    return {"prompt": f"Write about {qid}.", "extra": json.dumps(extra)}


async def test_the_if_pool_source_is_the_stage_file_set(monkeypatch):
    _stage_set(monkeypatch, "if", [_if_row("i1", "lantern"), _if_row("i2", "harbour")], [_if_row("i3", "orchid")])
    source = await driver.load_stage_source(SimpleNamespace(), "if")

    assert source.build_id is None and source.source_ref == "side-if:v1"
    assert {c.id for c in source.candidates} == {"i1", "i2", "i3"}
    assert source.known_ids == {"i1", "i2", "i3"}  # every question of the one file: answers on any of them are kept
    # the scan's texts: the prompt and the constraint arguments
    assert {c.id: (c.prompt, c.answer) for c in source.candidates}["i3"] == ("Write about i3.", "orchid")


async def test_if_extension_records_come_from_the_tasks_stage_set(monkeypatch):
    from core.models.dataset_models import FileFormat
    from core.models.task_models import TaskStatus
    from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
    from validator.tasks.models import GrpoRawTask
    from validator.tasks.rewards.if_checks import if_constraints_reward_function

    _stage_set(monkeypatch, "if", [_if_row(f"i{n}", "w") for n in range(5)], [_if_row("i9", "w")])
    task = GrpoRawTask(
        task_id=uuid.uuid4(),
        model_id="org/model",
        ds="side-if:v1",
        field_prompt="prompt",
        extra_column="extra",
        reward_functions=[if_constraints_reward_function(1.0)],
        status=TaskStatus.TRAINING,
        is_organic=False,
        account_id=uuid.uuid4(),
        hours_to_complete=2.0,
        created_at=datetime(2027, 1, 1),
        file_format=FileFormat.S3,
        training_data="https://s3/train",
        test_data="https://s3/test",
    )
    records = await driver.load_stage_records(None, task, ["i3", "i9", "i1"], stage="if")

    assert sorted(json.loads(r[STANDARD_GRPO_EXTRA_COLUMN])["id"] for r in records) == ["i1", "i3", "i9"]
    task.ds = "side-if:v0"
    with pytest.raises(ValueError, match="side-if:v0"):
        await driver.load_stage_records(None, task, ["i3"], stage="if")

    # a task read back from the database names the standard extra column; the stage files still carry the raw "extra"
    task = task.model_copy(update={"ds": "side-if:v1", "extra_column": STANDARD_GRPO_EXTRA_COLUMN})
    records = await driver.load_stage_records(None, task, ["i3", "i9", "i1"], stage="if")
    assert sorted(json.loads(r[STANDARD_GRPO_EXTRA_COLUMN])["id"] for r in records) == ["i1", "i3", "i9"]


# --- The loop -------------------------------------------------------------------------------------------------------------


async def test_cycle_isolates_a_failing_tournament_and_skips_other_types(world, monkeypatch):
    seen = []

    async def boom(tid, config, now=None):
        seen.append(tid)
        raise RuntimeError("boom")

    monkeypatch.setattr(driver, "run_side_tournament_step", boom)
    await driver.run_side_tournament_cycle(world.config)  # must not raise
    assert seen == [TID]
    driver.publish.publish_completed_winner.assert_awaited_once_with(world.config)  # the completed winner, each cycle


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


def _maths_row(qid, answer, rollouts=None):
    row = {"prompt": f"What is {qid}?", "extra": json.dumps({"answer": answer, "task_id": qid})}
    if rollouts is not None:
        row.update(rollouts=[{"output": text, "reward": 1.0, "round": "r1"} for text in rollouts], sft=[])
    return row


async def test_the_maths_pool_source_is_the_stage_file_set(monkeypatch):
    """The maths stage reads its frozen file set (no content service): extra is the Affine build's JSON string, the gold
    answer reaches the scan index, known_ids are every question of its one file."""
    _stage_set(monkeypatch, "maths", [_maths_row("t2", "7", ["x"])], [_maths_row("t1", "42")])
    for source in (await driver.load_stage_source(SimpleNamespace(), "maths"), await driver.load_pool_source(SimpleNamespace())):
        assert source.build_id is None and source.source_ref == "side-maths:v1"
        texts = {c.id: (c.prompt, c.answer) for c in source.candidates}
        assert texts == {"t1": ("What is t1?", "42"), "t2": ("What is t2?", "7")}
        assert source.known_ids == {"t1", "t2"}
        assert {c.id: c.grading_extra() for c in source.candidates}["t1"] == {"answer": "42"}


async def test_maths_rollouts_come_from_the_stage_questions_file(monkeypatch):
    train = [_maths_row(f"t{n}", "1", [f"out {n} a", f"out {n} b"]) for n in range(5)] + [_maths_row("t9", "1", [])]
    _stage_set(monkeypatch, "maths", train, [_maths_row("e1", "2")])
    chunks = list(await driver.load_rollout_chunks(None, "side-maths:v1", {"t1", "t3", "t9", "e1"}, chunk_rows=1))
    assert chunks == [{"t1": ["out 1 a", "out 1 b"]}, {"t3": ["out 3 a", "out 3 b"]}]
    with pytest.raises(ValueError, match="side-maths:v0"):  # the maths pool was drawn from another set
        await driver.load_rollout_chunks(None, "side-maths:v0", {"t1"})


# --- Crown benchmark contamination (contamination.py) ---------------------------------------------------------------------

BENCH_ITEM = (
    "Which of the following best explains why the quarterly yield of the fictional Zanthor bond rose sharply after "
    "the central bank of Veltria lowered its overnight lending rate? Options: A B C D E F G H I J"
)


def _bench(monkeypatch, **pools):
    from ops.tools.benchmarks.common import BenchmarkItem
    from validator.side_tournament import contamination

    loaders = {
        name: (lambda texts=texts: [BenchmarkItem(id=f"b{n}", prompt=t) for n, t in enumerate(texts)])
        for name, texts in pools.items()
    }
    monkeypatch.setattr(contamination, "LOADERS", loaders)
    return contamination


async def test_scan_drops_rows_matching_a_crown_benchmark_and_holds_a_heavy_entry(world, monkeypatch):
    contamination = _bench(monkeypatch, mmlu_pro=[BENCH_ITEM])
    monkeypatch.setattr(contamination, "HOLD_MIN_ROWS", 2)

    async def hold(tid, hotkey, reason, db):  # the same condition as the real UPDATE
        if world.submissions[hotkey]["code_review"] not in copy_stage.HOLDABLE:
            return False
        world.submissions[hotkey].update(code_review="needs_review", code_review_reason=reason)
        return True

    monkeypatch.setattr(side_sql, "hold_clean_side_submission", hold)
    world.add(A)
    world.add(B)
    assert await step(world) == "pool"
    pool_ids = {r["question_id"] for r in world.pool if r["stage"] == "maths"}
    kept = [c.id for c in QUESTIONS["maths"] if c.id not in pool_ids]
    for hotkey, copies in ((A, 2), (B, 1)):
        answers = [{"id": kept[n], "completion": f"Recall: {BENCH_ITEM} So B."} for n in range(copies)]
        answers.append({"id": kept[5], "completion": "an honest row"})
        world.objects[reveal.raw_object_key(TID, hotkey, "maths")] = json.dumps(answers).encode()
    assert await step(world) == "r1-created"
    for hotkey, copies in ((A, 2), (B, 1)):
        row = world.files[(hotkey, "maths")]
        assert row["rows_dropped_scan"] == copies
        assert row["benchmark_scan"]["rows_matched"] == copies and row["benchmark_scan"]["benchmarks"] == {"mmlu_pro": copies}
        final = json.loads(world.objects[reveal.cleaned_object_key(TID, hotkey, "maths")])
        assert [r["id"] for r in final] == [kept[5]]
    assert world.submissions[A]["code_review"] == "needs_review"
    assert world.submissions[A]["code_review_reason"].startswith("benchmark scan: 2 answers rows match")
    assert world.submissions[B]["code_review"] is None  # one matched row: dropped, not held (no review yet)
    assert world.created(1) == [B]  # the held entry is out of round 1


async def test_the_maths_and_if_pools_never_draw_a_question_overlapping_a_crown_benchmark(monkeypatch):
    _bench(
        monkeypatch,
        mmlu_pro=[BENCH_ITEM],
        lcb=["Count the indices i of a string S of length N such that the substring at i reads the same both ways"],
    )
    train = [_maths_row("t1", "1"), {"prompt": f"Solve: {BENCH_ITEM}", "extra": json.dumps({"answer": "B", "task_id": "t2"})}]
    _stage_set(monkeypatch, "maths", train, [_maths_row("e1", "2")])
    source = await driver.load_stage_source(SimpleNamespace(), "maths")
    assert source.pool_excluded == {"t2"} and {c.id for c in source.candidates} == {"t1", "t2", "e1"}
    _stage_set(monkeypatch, "if", [_if_row("i1", "lantern")], [{**_if_row("i2", "orchid"), "prompt": BENCH_ITEM}])
    assert (await driver.load_stage_source(SimpleNamespace(), "if")).pool_excluded == {"i2"}


async def test_a_drawn_questions_twins_are_dropped_from_the_answers(monkeypatch):
    """An answers row on another id with the drawn question's prompt (case, whitespace aside) is
    dropped, as the train file drops it (round_test_set.side_round_split)."""
    rows = [_maths_row(qid, "1") for qid in ("t1", "t2", "t3")]
    rows.append({"prompt": "  what IS t1? ", "extra": json.dumps({"answer": "1", "task_id": "t9"})})
    source = driver.pool_source_of_rows("maths", ((r["prompt"], r["extra"]) for r in rows), "side-maths:v1")
    assert sorted(qid for _, qid in source.shared_prompts) == ["t1", "t9"]
    run = driver._Run(TID, SimpleNamespace(psql_db=None))
    run.pool_rows["maths"] = [{"question_id": "t1", "split": "r2"}]
    run._sources["maths"] = source
    assert await run.dropped_ids("maths") == {"t1", "t9"}
    run.pool_rows["maths"] = [{"question_id": "t2", "split": "r2"}]
    assert await run.dropped_ids("maths") == {"t2"}


def test_the_recompute_tool_draws_the_mmlu_pro_term_from_the_published_if_seed(monkeypatch):
    from ops.tools.benchmarks.common import BenchmarkItem
    from ops.tools.side_tournament import recompute_pool_draw
    from validator.side_tournament import gates

    data = {"question": "Q", "answer": "B", "n_options": 4, "category": None}
    items = [BenchmarkItem(f"{i}", f"Q{i}", {**data, "question": f"Q{i}"}) for i in range(12)]
    monkeypatch.setitem(gates.GATE_SIZES, "mmlu_pro", 4)
    loaders = {"mmlu_pro": lambda: items}
    seeds = {"stages": [{"stage": "maths", "seed": "m-seed"}, {"stage": "if", "seed": "if-seed"}]}
    term = recompute_pool_draw.mmlu_pro_term_draw(seeds, build=lambda seed: gates.build_mmlu_pro_term_set(seed, loaders))
    stored = gates.build_mmlu_pro_term_set("if-seed", loaders)
    assert term["set_hash"] == stored.set_hash and term["excluded_set_hash"] == stored.excluded_set_hash
    assert term["question_ids"] == sorted(stored.question_ids) and term["seed"] == gates.term_draw_seed("if-seed")
    with pytest.raises(recompute_pool_draw.DrawMismatch, match="no IF stage"):
        recompute_pool_draw.mmlu_pro_term_draw({"stages": [{"stage": "maths", "seed": "m"}]})
