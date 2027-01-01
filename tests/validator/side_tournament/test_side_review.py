"""Code review of side tournament entrants before round 1: config selection by type, prompt text, verdict handling."""

import json

import pytest

import validator.side_tournament.review as review
from core.models.tournament_models import TournamentType
from validator.infrastructure import challenger_code_review as cr
from validator.tournament.models import IntegrityVerdict
from validator.tournament.models import TournamentParticipant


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

    async def participants(tournament_id, psql_db):
        return [TournamentParticipant(tournament_id=tournament_id, hotkey="ok", github_token="ghp_secret")]

    db.stage_rows = []
    db.stage_writes = []

    async def get_answers(tournament_id, psql_db, stage=None, hotkey=None):
        return [
            dict(row)
            for row in db.stage_rows
            if (stage is None or row["stage"] == stage) and (hotkey is None or row["hotkey"] == hotkey)
        ]

    async def update_stage(tournament_id, hotkey, stage, status, reason, commit, psql_db):
        db.stage_writes.append((hotkey, stage, status, commit))
        row = next(r for r in db.stage_rows if r["hotkey"] == hotkey and r["stage"] == stage)
        row.update(code_review=status, code_review_reason=reason, code_review_commit=commit)

    monkeypatch.setattr(review, "get_side_submissions", get)
    monkeypatch.setattr(review, "get_side_submission_answers", get_answers)
    monkeypatch.setattr(review, "update_side_answers_code_review", update_stage)
    monkeypatch.setattr(review, "get_tournament_participants", participants)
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


def test_the_side_prompt_is_not_a_round_2_prompt_and_the_main_one_is_unchanged():
    side = cr._user_prompt_template(CONFIG, TournamentType.AFFINE_ANSWERS.value)
    assert "round-2" not in side and "round 2" not in side.lower() and "before round 1" in side
    for tournament_type in (TournamentType.TEXT, TournamentType.IMAGE, TournamentType.ENVIRONMENT):
        main = cr._user_prompt_template(CONFIG, tournament_type.value)
        assert main is CONFIG["user_prompt_template"]
        assert main.startswith("Review ./challenger for a {tournament_type} round-2 entrant.\n")
    stage_line = "Stage: {side_stage}. The job's answers file at ANSWERS_PATH is {side_answers_file}.\n"
    assert stage_line in side
    assert (
        side.replace(stage_line, "").replace("entrant (reviewed before round 1)", "round-2 entrant")
        == (CONFIG["user_prompt_template"])
    )


async def test_the_miners_github_token_reaches_the_reviewer(store):
    seen = {}

    async def reviewer(participant, tournament_type):
        seen[participant.hotkey] = participant.github_token
        return IntegrityVerdict(flagged=False, needs_review=False, confidence=0.9, reason="fine")

    await review.review_side_submissions("t1", None, reviewer=reviewer)

    assert seen["ok"] == "ghp_secret" and seen["bad"] is None


@pytest.mark.parametrize(
    "token, detail", [(None, "no GitHub token on file"), ("ghp_secret", "the miner's GitHub token was refused")]
)
async def test_an_unreadable_repo_is_held_with_a_clear_reason(store, token, detail):
    async def reviewer(participant, tournament_type):
        raise RuntimeError("Failed to clone repository for diff report: fatal: could not read Username")

    exc_reason = review._failure_reason(RuntimeError("Failed to clone repository for diff report: x"), token is not None)
    assert exc_reason.startswith("Private repo, no read access") and detail in exc_reason

    result = await review.review_side_submissions("t1", None, reviewer=reviewer)

    assert result.held["bad"].startswith("Private repo, no read access")


# --- Cascade: one review per stage commit ----------------------------------------------------------------------------

A, B = "a" * 40, "b" * 40


def _stage_rows(db, hotkey, commits):
    """side_submission_answers rows of one miner: stage -> its own commit (None: the entry's)."""
    for stage, commit in commits.items():
        db.stage_rows.append({"hotkey": hotkey, "stage": stage, "commit_hash": commit, "code_review": None})


def _cascade(store, hotkeys=("ok",)):
    for hotkey in list(store.rows):
        if hotkey not in hotkeys:
            del store.rows[hotkey]


def _stage_reviewer(calls, verdicts=None):
    async def reviewer(participant, tournament_type, side_stage=None):
        calls.append((participant.hotkey, participant.training_commit_hash, side_stage))
        return (verdicts or {}).get(
            participant.training_commit_hash, IntegrityVerdict(flagged=False, needs_review=False, confidence=0.9, reason="fine")
        )

    return reviewer


async def test_a_commit_already_reviewed_is_not_reviewed_again_for_a_stage(store):
    _cascade(store)
    store.rows["ok"].update(code_review="clean", code_review_reason="fine")  # the entry's commit A, reviewed
    _stage_rows(store, "ok", {"if": None, "maths": A, "code": None})
    calls = []

    results = await review.review_side_stages("t1", object(), "http://discord", _stage_reviewer(calls))

    assert calls == [] and store.sent == []
    assert {stage: result.allowed for stage, result in results.items()} == {"if": ["ok"], "maths": ["ok"], "code": ["ok"]}
    assert sorted(store.stage_writes) == [("ok", s, "clean", A) for s in ("code", "if", "maths")]
    assert all(review.stage_review_passed(store.rows["ok"], row) for row in store.stage_rows)


async def test_a_new_stage_commit_is_reviewed_once_and_named(store):
    _cascade(store)
    store.rows["ok"].update(code_review="clean")
    _stage_rows(store, "ok", {"if": None, "maths": B, "code": B})
    calls = []
    flagged = IntegrityVerdict(flagged=True, needs_review=False, confidence=0.9, reason="reads the other stage's file")

    results = await review.review_side_stages("t1", object(), "http://discord", _stage_reviewer(calls, {B: flagged}))

    # B is reviewed once (for maths, the first stage using it); code takes that verdict
    assert calls == [("ok", B, "maths")]
    assert results["if"].allowed == ["ok"]
    assert "reads the other stage" in results["maths"].held["ok"]
    assert results["code"].held["ok"].startswith("same commit as the maths stage")
    assert len(store.sent) == 1
    assert "round 2 (maths stage" in store.sent[0] and "--side --round 2 agree t1 ok" in store.sent[0]
    maths = next(r for r in store.stage_rows if r["stage"] == "maths")
    assert not review.stage_review_passed(store.rows["ok"], maths)

    # run again: nothing is reviewed again, nobody is told again
    again = await review.review_side_stages("t1", object(), "http://discord", _stage_reviewer(calls, {B: flagged}))
    assert calls == [("ok", B, "maths")] and len(store.sent) == 1 and "ok" in again["code"].held


async def test_the_final_stage_commit_notification_names_the_final(store):
    _cascade(store)
    store.rows["ok"].update(code_review="clean")
    _stage_rows(store, "ok", {"code": B})
    unsure = IntegrityVerdict(flagged=False, needs_review=True, confidence=0.4, reason="opaque")

    await review.review_side_stage("t1", "code", object(), "http://discord", _stage_reviewer([], {B: unsure}))

    assert "the final (round 4)" in store.sent[0] and "--round 4" in store.sent[0] and "code stage commit" in store.sent[0]


async def test_a_stage_commit_changed_after_review_is_reviewed_again(store):
    _cascade(store)
    store.rows["ok"].update(code_review="clean")
    _stage_rows(store, "ok", {"code": None})
    store.stage_rows[0].update(code_review="clean", code_review_commit=A)
    store.stage_rows[0]["commit_hash"] = B  # the stage now trains from another commit
    calls = []

    assert not review.stage_review_passed(store.rows["ok"], store.stage_rows[0])
    await review.review_side_stage("t1", "code", object(), None, _stage_reviewer(calls))

    assert calls == [("ok", B, "code")] and review.stage_review_passed(store.rows["ok"], store.stage_rows[0])


async def test_the_entry_review_reuses_a_stage_review_of_its_commit(store):
    _cascade(store)
    _stage_rows(store, "ok", {"if": None})
    await review.review_side_stage("t1", "if", object(), None, _stage_reviewer(calls := []))
    assert calls == [("ok", A, "if")]

    result = await review.review_side_submissions("t1", object(), None, _reviewer(entry_calls := []))

    assert entry_calls == [] and result.allowed == ["ok"]
    assert store.rows["ok"]["code_review"] == "clean" and "same commit as the if stage" in store.rows["ok"]["code_review_reason"]


async def test_a_copy_check_hold_on_the_entry_is_not_a_review_of_the_commit(store):
    _cascade(store)
    store.rows["ok"].update(code_review="needs_review", code_review_reason="maths: copy check: 60% near-copies of x")
    _stage_rows(store, "ok", {"if": None})
    calls = []

    result = await review.review_side_stage("t1", "if", object(), None, _stage_reviewer(calls))

    assert calls == [] and result.allowed == ["ok"]  # the commit's review was clean: the hold only replaces clean
    assert not review.stage_review_passed(store.rows["ok"], store.stage_rows[0])  # but the entry is still held


async def test_rejected_entries_and_stage_files_are_not_reviewed(store):
    _cascade(store, ("ok", "bad"))
    store.rows["bad"].update(rejected_at="2027-01-01")
    _stage_rows(store, "ok", {"if": B})
    _stage_rows(store, "bad", {"if": B})
    store.stage_rows[0]["rejected_at"] = "2027-01-01"
    calls = []

    result = await review.review_side_stage("t1", "if", object(), None, _stage_reviewer(calls))

    assert calls == [] and result == review.SideReviewResult()


def test_the_side_prompt_names_the_stage_and_its_answers_file():
    side = cr._user_prompt_template(CONFIG, TournamentType.AFFINE_ANSWERS.value)
    for stage, where, kind in (
        ("if", "round 1", "IF responses"),
        ("maths", "round 2", "maths answers"),
        ("code", "the final", "code solutions"),
    ):
        text = side.format(tournament_type="affine_answers", requested_datasets="none", **cr.side_stage_prompt_values(stage))
        assert f"Stage: {stage} ({where}; SIDE_STAGE={stage})" in text
        assert f"the {stage} stage's answers file ({kind}), not any other stage's" in text
    legacy = side.format(tournament_type="affine_answers", requested_datasets="none", **cr.side_stage_prompt_values(None))
    assert "single-stage" in legacy
    assert "SIDE_STAGE" in CONFIG["side_rules"] and "round 1 IF, round 2 maths, the final code" in CONFIG["side_rules"]
    # the main tournaments' prompt ignores the stage fields
    main = cr._user_prompt_template(CONFIG, TournamentType.TEXT.value)
    assert main.format(tournament_type="text", requested_datasets="none", **cr.side_stage_prompt_values("if")) == main.format(
        tournament_type="text", requested_datasets="none"
    )


async def test_run_claude_puts_the_stage_in_the_prompt(monkeypatch):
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
    await cr._run_claude(cr.Path("."), TournamentType.AFFINE_ANSWERS.value, [], side_stage="code")
    assert "Stage: code (the final; SIDE_STAGE=code)" in seen["prompt"]
