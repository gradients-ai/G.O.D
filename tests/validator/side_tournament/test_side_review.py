"""Code review of side tournament entrants before round 1: config selection by type, prompt text, verdict handling."""

import json

import pytest

import validator.side_tournament.review as review
from core.models.tournament_models import TournamentType
from validator.infrastructure import challenger_code_review as cr
from validator.tournament.models import IntegrityVerdict


CONFIG = cr._load_config()


def test_config_selection_by_type():
    base = CONFIG["system_prompt"]
    assert cr._system_prompt(CONFIG, TournamentType.TEXT.value) == base
    assert cr._system_prompt(CONFIG, TournamentType.ENVIRONMENT.value) == base
    image = cr._system_prompt(CONFIG, TournamentType.IMAGE.value)
    assert image.startswith(base) and "Image tournament rules" in image and "Affine answers side tournament" not in image
    side = cr._system_prompt(CONFIG, TournamentType.AFFINE_ANSWERS.value)
    assert side == f"{base}\n\n{CONFIG['side_rules']}" and "Image tournament rules" not in side


def test_side_rules_allow_only_the_answers_file():
    rules = CONFIG["side_rules"]
    assert "ANSWERS_PATH" in rules
    allowed, forbidden = rules.split("Everything else outside the data")
    assert "ANSWERS_PATH" in allowed and "do NOT flag" in allowed
    phrases = ("Reading any other file", "question banks", "answer tables", "Affine public pool")
    for phrase in (*phrases, "encoded/compressed blobs", "Fetching data"):
        assert phrase in forbidden
    assert "any path other than ANSWERS_PATH" in forbidden


async def test_run_claude_sends_the_side_rules(monkeypatch):
    seen = {}

    class Options:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    async def fake_review_query(query, result_message, prompt, options, **kwargs):
        seen["prompt"] = prompt
        return json.dumps({"verdict": "clean", "confidence": 0.9, "reason": "ok"})

    monkeypatch.setattr(cr, "_import_claude_sdk", lambda: (Options, object, object))
    monkeypatch.setattr(cr, "run_review_query", fake_review_query)
    monkeypatch.setattr(cr, "agent_env", lambda: {})
    monkeypatch.setattr(cr, "confine_to_cwd_hooks", lambda cwd: {})
    verdict = await cr._run_claude(cr.Path("."), TournamentType.AFFINE_ANSWERS.value, [])
    assert not verdict.flagged and not verdict.needs_review
    assert "ANSWERS_PATH" in seen["system_prompt"] and seen["allowed_tools"] == ["Read", "Glob", "Grep"]
    assert "affine_answers" in seen["prompt"]


class _Db:
    def __init__(self, rows):
        self.rows = {row["hotkey"]: row for row in rows}
        self.writes = []


@pytest.fixture
def store(monkeypatch):
    db = _Db(
        [
            {"hotkey": hotkey, "repo": f"https://example.invalid/{hotkey}", "commit_hash": "a" * 40}
            for hotkey in ("ok", "bad", "unsure", "boom")
        ]
    )

    async def get(tournament_id, psql_db):
        return list(db.rows.values())

    async def update(tournament_id, hotkey, status, reason, psql_db):
        db.writes.append((hotkey, status, reason))
        db.rows[hotkey].update(code_review=status, code_review_reason=reason)

    sent = []

    async def send(url, message):
        sent.append(message)

    monkeypatch.setattr(review, "get_side_submissions", get)
    monkeypatch.setattr(review, "update_side_submission_code_review", update)
    monkeypatch.setattr(review, "send_to_discord", send)
    db.sent = sent
    return db


def _reviewer(calls):
    async def reviewer(participant, tournament_type):
        calls.append((participant.hotkey, tournament_type, participant.training_repo, participant.training_commit_hash))
        if participant.hotkey == "boom":
            raise RuntimeError("clone failed")
        return {
            "ok": IntegrityVerdict(flagged=False, needs_review=False, confidence=0.9, reason="fine"),
            "bad": IntegrityVerdict(flagged=True, needs_review=False, confidence=0.9, reason="ships bank", evidence=["a.py:3"]),
            "unsure": IntegrityVerdict(flagged=False, needs_review=True, confidence=0.4, reason="opaque dep"),
        }[participant.hotkey]

    return reviewer


async def test_verdict_handling_holds_only_that_miner(store):
    calls = []
    result = await review.review_side_submissions("t1", object(), "http://discord", _reviewer(calls))

    assert result.allowed == ["ok"]
    assert set(result.held) == {"bad", "unsure", "boom"} and result.excluded == {}
    assert "ships bank" in result.held["bad"] and "a.py:3" in result.held["bad"]
    assert "clone failed" in result.held["boom"]
    assert {(hotkey, status) for hotkey, status, _ in store.writes} == {
        ("ok", "clean"),
        ("bad", "pending"),
        ("unsure", "needs_review"),
        ("boom", "error"),
    }
    assert all(call[1] == "affine_answers" and call[3] == "a" * 40 for call in calls)
    assert len(store.sent) == 3 and all("--side agree t1" in message for message in store.sent)


async def test_resolved_and_held_reviews_are_not_rerun(store):
    store.rows["ok"].update(code_review="clean")
    store.rows["bad"].update(code_review="accepted", code_review_reason="agreed")
    store.rows["unsure"].update(code_review="needs_review", code_review_reason="opaque dep")
    store.rows["boom"].update(code_review="rejected")
    calls = []

    result = await review.review_side_submissions("t1", object(), None, _reviewer(calls))

    assert calls == [] and store.writes == [] and store.sent == []
    assert sorted(result.allowed) == ["boom", "ok"]
    assert result.excluded == {"bad": "agreed"} and result.held == {"unsure": "opaque dep"}


async def test_no_discord_url_still_records(store):
    result = await review.review_side_submissions("t1", object(), None, _reviewer([]))
    assert store.sent == [] and len(result.held) == 3 and len(store.writes) == 4


def test_review_migration_is_an_up_down_pair():
    from pathlib import Path

    text = (Path(__file__).parents[3] / "validator/db/migrations/20261224140000_side_submissions_code_review.sql").read_text()
    up, down = text.split("-- migrate:down")
    for column in ("code_review", "code_review_reason"):
        assert f"ADD COLUMN IF NOT EXISTS {column} TEXT" in up
        assert f"DROP COLUMN IF EXISTS {column};" in down
