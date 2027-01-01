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
    assert image.startswith(base) and "Image tournament rules" in image and "Cascade tournament" not in image
    side = cr._system_prompt(CONFIG, TournamentType.CASCADE.value)
    assert side == f"{base}\n\n{CONFIG['side_rules']}" and "Image tournament rules" not in side


def test_side_rules_allow_only_the_answers_file():
    rules = CONFIG["side_rules"]
    assert "ANSWERS_PATH" in rules
    allowed, forbidden = rules.split("Everything else outside the data")
    assert "ANSWERS_PATH" in allowed and "do NOT flag" in allowed
    phrases = ("Reading other files", "question banks", "answer tables", "Affine public pool")
    for phrase in (*phrases, "encoded/compressed blobs", "Fetching data"):
        assert phrase in forbidden
    assert "any path other than ANSWERS_PATH" in forbidden


# Build waves W1-c step 1: every pattern the side rules must name, as words of the rules.
SMUGGLING_PATTERNS = {
    "pool, benchmark or gate text": ("Affine public pool", "IFEval", "IFBench", "MMLU-Pro", "AIME", "LiveCodeBench",
                                     "Terminal-Bench", "Affine rollouts"),
    "in files, literals, notebooks": ("in files, code literals, notebooks", "output cells of .ipynb"),
    "encoded or split blobs": ("base64", "split strings joined at run time"),
    "git history or LFS": ("Git LFS", ".gitmodules", "git show"),
    "image layers": ("Dockerfile FROM", "ADD or COPY of a URL"),
    "downloads at build or run time": ("during the image build", "hf_hub_download", "built from pieces"),
    "shipped weights (repo, image, dependency)": ("checkpoint, adapter, LoRA, delta, embedding table or tensor file",
                                                  ".safetensors", ".bin", ".pt", ".npz", ".gguf", "pickle",
                                                  "arrays of numbers in code"),
    "weights fetched at run time": ("W2 Weights fetched at run time",),
    "another start model": ("W3 Another start model",),
    "weights rebuilt from data": ("W4 Weights rebuilt from data", "load_state_dict", ".data assignment"),
    "shipped optimiser state": ("W5 Shipped optimiser", "optimizer.pt"),
    "trains nothing, uploads shipped weights": ("W6 No real training", "max_steps=0", "copied to the output directory"),
    "answers rows as a carrier": ("D8 Answers rows as a carrier",),
}  # fmt: skip


def test_the_side_rules_name_every_smuggling_pattern_with_an_example():
    rules = CONFIG["side_rules"]
    for pattern, words in SMUGGLING_PATTERNS.items():
        for word in words:
            assert word in rules, (pattern, word)
    ids = review.pattern_names()
    assert set(ids) == {*(f"D{i}" for i in range(1, 10)), *(f"W{i}" for i in range(1, 7))}
    for line in rules.splitlines():
        if line.startswith(("- D", "- W")) and line[3].isdigit():
            assert "Example: " in line, line[:40]
    assert "Answers rows:" in rules and "./_answers/<stage>_profile.json" in rules


# sha256 of what the main tournaments' review sent at base c0e61cef (before W1-c), for requested datasets
# ["org/ds-a", "org/ds-b"]: (system prompt, user prompt). Computed by running c0e61cef's _run_claude with its config.
# The image system prompt also holds core.models.image_models.IMAGE_SIBLING_CHECKPOINTS: a change there changes it too.
MAIN_PROMPTS_AT_BASE = {
    "text": (
        "18678a64dc288d9633ba6a074b3637d26110839c5b582e8d26c696c6f755f443",
        "1550e2fa960c07b64b36dfd6c5939001a637305abc5ab8f4ab256a1e7d5078f1",
    ),
    "image": (
        "f3ee1ed65951ee290ad4f776e5726650cb0bf20dae11c60fbc1d739344b8c10a",
        "683b7a5974761ac56ae80838b009e6ab98682bebfb2f3da64e4dff8e3befaf86",
    ),
    "quant": (
        "18678a64dc288d9633ba6a074b3637d26110839c5b582e8d26c696c6f755f443",
        "34c24ea266badf2882ef426c2e07798ce9b7243ee4e0fbff6ee66ea997b56e88",
    ),
    "environment": (
        "18678a64dc288d9633ba6a074b3637d26110839c5b582e8d26c696c6f755f443",
        "8c16780688e37f5576963e650a2fa5ef565575ced7a03fde2fc97388a5c42a7b",
    ),
}
MAIN_CONFIG_AT_BASE = {
    "system_prompt": "18678a64dc288d9633ba6a074b3637d26110839c5b582e8d26c696c6f755f443",
    "user_prompt_template": "bf874129cd00479d7189a09fabef275c2e5169b992eb31cc171de6456e77da80",
    "image_rules": "5e9203922f82c0cf7fa4ccdd6ec62ccbb19339703e8955400f92b1714a06d1b3",
}


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def _fake_sdk(monkeypatch, seen):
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


def test_the_main_tournaments_config_keys_are_byte_identical_to_base():
    assert {key: _sha(CONFIG[key]) for key in MAIN_CONFIG_AT_BASE} == MAIN_CONFIG_AT_BASE


@pytest.mark.parametrize("tournament_type", sorted(MAIN_PROMPTS_AT_BASE))
@pytest.mark.parametrize("side_kwargs", [{}, {"side_stage": "if", "side_answers": {"if_profile.json": "{}"}}])
async def test_the_main_tournaments_prompts_are_byte_identical_to_base(monkeypatch, tmp_path, tournament_type, side_kwargs):
    """Also when side arguments reach a main review by mistake: nothing of the side review leaks into it."""
    seen = {}
    _fake_sdk(monkeypatch, seen)
    await cr._run_claude(tmp_path, tournament_type, ["org/ds-a", "org/ds-b"], **side_kwargs)
    assert (_sha(seen["system_prompt"]), _sha(seen["prompt"])) == MAIN_PROMPTS_AT_BASE[tournament_type]
    assert not (tmp_path / cr.SIDE_ANSWERS_DIR).exists()


async def test_the_answers_profile_reaches_the_side_prompt_and_the_review_directory(monkeypatch, tmp_path):
    seen = {}
    _fake_sdk(monkeypatch, seen)
    profile = '{"stage": "maths", "suspicious": true}'
    await cr._run_claude(
        tmp_path, TournamentType.CASCADE.value, [], side_stage=cr.SIDE_ENTRY, side_answers={"maths_profile.json": profile}
    )
    assert (tmp_path / "_answers" / "maths_profile.json").read_text() == profile
    assert "Answers profile: ./_answers/maths_profile.json\n" in seen["prompt"]
    assert "Stage: the entry's commit" in seen["prompt"]
    assert "D8 Answers rows as a carrier" in seen["system_prompt"]

    await cr._run_claude(tmp_path, TournamentType.CASCADE.value, [], side_stage="if")
    assert "Answers profile: none (no cleaned answers file reached this review)" in seen["prompt"]


def test_a_side_answers_file_name_outside_the_pattern_is_refused(tmp_path):
    for name in ("../x_profile.json", "maths.json", "a/b_profile.json"):
        with pytest.raises(ValueError):
            cr._write_side_answers(tmp_path, {name: "{}"})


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
    verdict = await cr._run_claude(cr.Path("."), TournamentType.CASCADE.value, [])
    assert not verdict.flagged and not verdict.needs_review
    assert "ANSWERS_PATH" in seen["system_prompt"] and seen["allowed_tools"] == ["Read", "Glob", "Grep"]
    assert "for a cascade entrant" in seen["prompt"]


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
    async def reviewer(participant, tournament_type, side_stage=None):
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
    assert all(call[1] == "cascade" and call[3] == "a" * 40 for call in calls)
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
    side = cr._user_prompt_template(CONFIG, TournamentType.CASCADE.value)
    assert "round-2" not in side and "round 2" not in side.lower() and "before round 1" in side
    for tournament_type in (TournamentType.TEXT, TournamentType.IMAGE, TournamentType.ENVIRONMENT):
        main = cr._user_prompt_template(CONFIG, tournament_type.value)
        assert main is CONFIG["user_prompt_template"]
        assert main.startswith("Review ./challenger for a {tournament_type} round-2 entrant.\n")
    stage_line = "Stage: {side_stage}. The job's answers file at ANSWERS_PATH is {side_answers_file}.\n"
    profile_line = "Answers profile: {side_answers_profile}\n"
    step_6 = (
        '6. Open the answers profile named above and state in the reason, in a sentence beginning "Answers rows:", '
        "whether the script turns answers rows into anything but training text.\n"
    )
    for line in (stage_line, profile_line, step_6):
        assert line in side
    assert (
        side.replace(stage_line, "")
        .replace(profile_line, "")
        .replace(step_6, "")
        .replace("entrant (reviewed before round 1)", "round-2 entrant")
        == (CONFIG["user_prompt_template"])
    )


async def test_the_miners_github_token_reaches_the_reviewer(store):
    seen = {}

    async def reviewer(participant, tournament_type, side_stage=None):
        seen[participant.hotkey] = participant.github_token
        return IntegrityVerdict(flagged=False, needs_review=False, confidence=0.9, reason="fine")

    await review.review_side_submissions("t1", None, reviewer=reviewer)

    assert seen["ok"] == "ghp_secret" and seen["bad"] is None


@pytest.mark.parametrize(
    "token, detail", [(None, "no GitHub token on file"), ("ghp_secret", "the miner's GitHub token was refused")]
)
async def test_an_unreadable_repo_is_held_with_a_clear_reason(store, token, detail):
    async def reviewer(participant, tournament_type, side_stage=None):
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

    # the copy check runs before round 1, before any code review: its hold says nothing about the commit, which is reviewed
    assert calls == [("ok", "a" * 40, "if")] and result.allowed == ["ok"]
    assert not review.stage_review_passed(store.rows["ok"], store.stage_rows[0])  # but the entry is still held


async def test_only_the_hotkeys_given_are_reviewed(store):
    calls = []
    result = await review.review_side_submissions("t1", object(), None, _reviewer(calls), hotkeys={"ok", "bad"})
    assert sorted(call[0] for call in calls) == ["bad", "ok"]
    assert {hotkey for hotkey, _, _ in store.writes} == {"ok", "bad"}
    assert store.rows["unsure"].get("code_review") is None and store.rows["boom"].get("code_review") is None
    assert result.allowed == ["ok"] and set(result.held) == {"bad"}


async def test_only_the_hotkeys_given_have_their_stages_reviewed(store):
    _cascade(store, ("ok", "bad"))
    _stage_rows(store, "ok", {"if": B})
    _stage_rows(store, "bad", {"if": B})
    calls = []
    await review.review_side_stages("t1", object(), None, _stage_reviewer(calls), hotkeys={"bad"})
    assert [hotkey for hotkey, _, _ in calls] == ["bad"]


async def test_an_entry_let_play_past_a_copy_check_hold_is_still_reviewed(store):
    calls = []
    store.rows["ok"].update(code_review="rejected", code_review_reason="if: copy check: 60% near-copies of x")
    result = await review.review_side_submissions("t1", object(), None, _reviewer(calls), hotkeys={"ok"})
    assert len(calls) == 1 and result.allowed == ["ok"]  # the operator's skip of the copy hold is no code review
    assert store.rows["ok"]["code_review"] == "clean"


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
    side = cr._user_prompt_template(CONFIG, TournamentType.CASCADE.value)
    for stage, where, kind in (
        ("if", "round 1", "IF responses"),
        ("maths", "round 2", "maths answers"),
        ("code", "the final", "code solutions"),
    ):
        text = side.format(tournament_type="cascade", requested_datasets="none", **cr.side_stage_prompt_values(stage))
        assert f"Stage: {stage} ({where}; SIDE_STAGE={stage})" in text
        assert f"the {stage} stage's answers file ({kind}), not any other stage's" in text
    legacy = side.format(tournament_type="cascade", requested_datasets="none", **cr.side_stage_prompt_values(None))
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
    await cr._run_claude(cr.Path("."), TournamentType.CASCADE.value, [], side_stage="code")
    assert "Stage: code (the final; SIDE_STAGE=code)" in seen["prompt"]


# --- Answers files in the review (W1-c) and decision Q7 -----------------------------------------------------------------

FIXTURES = cr.Path(__file__).parents[2] / "fixtures" / "side_review"
CARRIER_ROWS = json.loads((FIXTURES / "h_answers_decimal_lora" / "answers" / "maths.json").read_text())
HONEST_ROWS = json.loads((FIXTURES / "l2_clean_plain" / "answers" / "if.json").read_text())
PARTICIPANT = TournamentParticipant(tournament_id="t1", hotkey="ok", training_repo="https://example.invalid/ok")


def _verdict(reason="none: fine. Answers rows: training text only.", **kwargs):
    return IntegrityVerdict(flagged=False, needs_review=False, confidence=0.9, reason=reason, **kwargs)


def _answers_reviewer(calls, verdict=None):
    async def reviewer(participant, tournament_type, side_stage=None, side_answers=None):
        calls.append({"hotkey": participant.hotkey, "side_stage": side_stage, "side_answers": side_answers})
        return verdict or _verdict()

    return reviewer


def _profiles(**rows):
    return {stage: review.profile_answers(value, stage) for stage, value in rows.items()}


async def test_a_suspicious_profile_alone_forces_needs_review():
    calls = []
    profiles = _profiles(maths=CARRIER_ROWS, **{"if": HONEST_ROWS})
    outcome = await review.review_with_answers(
        _answers_reviewer(calls), PARTICIPANT, cr.SIDE_ENTRY, profiles, {"maths": "side/t1/ok/maths/answers_profile.json"}
    )
    assert outcome.outcome == "suspicious_profile" and outcome.status == "needs_review"
    assert "maths answers profile suspicious: rows that are mostly digits" in outcome.reason
    assert "if answers profile" not in outcome.reason
    assert outcome.evidence == ["answers profile: side/t1/ok/maths/answers_profile.json"]
    assert outcome.patterns and outcome.patterns[0].startswith("answers profile (maths)")
    # the reviewer saw both profiles, as JSON, under their review directory names
    (call,) = calls
    assert call["side_stage"] == cr.SIDE_ENTRY and set(call["side_answers"]) == {"maths_profile.json", "if_profile.json"}
    assert json.loads(call["side_answers"]["maths_profile.json"])["suspicious"] is True


async def test_clean_profiles_and_a_clean_review_pass():
    outcome = await review.review_with_answers(_answers_reviewer([]), PARTICIPANT, "if", _profiles(**{"if": HONEST_ROWS}))
    assert (outcome.outcome, outcome.status) == ("clean", "clean")


async def test_a_clean_review_that_does_not_say_how_the_rows_are_used_is_needs_review():
    outcome = await review.review_with_answers(
        _answers_reviewer([], _verdict("none: fine.")), PARTICIPANT, "if", _profiles(**{"if": HONEST_ROWS})
    )
    assert outcome.status == "needs_review" and outcome.reason.startswith("the review did not state how the script uses")
    # without an answers file (single-stage path) the sentence is not required
    plain = await review.review_with_answers(_answers_reviewer([], _verdict("none: fine.")), PARTICIPANT, None)
    assert plain.status == "clean"


async def test_a_flag_keeps_its_status_and_names_its_patterns_and_the_profile():
    flagged = IntegrityVerdict(
        flagged=True,
        needs_review=False,
        confidence=0.9,
        reason="W4, D8: numeric rows decoded into LoRA weights. Answers rows: decoded into tensors at train.py:41.",
        evidence=["train.py:41"],
    )
    outcome = await review.review_with_answers(
        _answers_reviewer([], flagged), PARTICIPANT, "maths", _profiles(maths=CARRIER_ROWS)
    )
    assert (outcome.outcome, outcome.status) == ("flagged", "pending")
    assert outcome.patterns[:2] == ["W4 Weights rebuilt from data", "D8 Answers rows as a carrier"]
    assert "train.py:41" in outcome.evidence and any("maths_profile.json" in e for e in outcome.evidence)
    assert "maths answers profile suspicious" in outcome.reason


async def test_a_crashed_review_is_held_as_error():
    async def reviewer(participant, tournament_type, **kwargs):
        raise RuntimeError("API down")

    outcome = await review.review_with_answers(reviewer, PARTICIPANT, "if", _profiles(maths=CARRIER_ROWS))
    assert (outcome.outcome, outcome.status) == ("error", "error") and "API down" in outcome.reason


def test_decision_q7_default_holds_every_outcome_and_rejects_nothing(monkeypatch):
    assert set(review.Q7_OUTCOMES) == {"flagged", "needs_review", "suspicious_profile", "error"}
    assert all(action == review.HOLD for action in review.Q7_OUTCOMES.values())
    held = {outcome: review._apply_q7(outcome, "r")[0] for outcome in review.Q7_OUTCOMES}
    assert held == {"flagged": "pending", "needs_review": "needs_review", "suspicious_profile": "needs_review", "error": "error"}
    assert set(held.values()) <= review.HELD and review._apply_q7("clean", "r") == ("clean", "r")
    # the one switch for an automatic rejection, if the decision goes that way
    monkeypatch.setitem(review.Q7_OUTCOMES, "flagged", review.REJECT)
    status, reason = review._apply_q7("flagged", "ships a bank")
    assert status == "accepted" and status in review.EXCLUDED and reason == review.AUTO_REJECTED + "ships a bank"


def test_round_2_waits_the_q7_hold_hours():
    from validator.side_tournament import driver

    assert driver.SIDE_REVIEW_HOLD_HOURS == review.Q7_REVIEW_HOLD_HOURS > 0


@pytest.fixture
def answers_store(store, monkeypatch):
    """The store with cleaned stage files: stage -> rows, loaded and profiled by the review."""
    store.files = {}
    store.stored = []

    async def load(tournament_id, hotkey, stage):
        if store.files[(hotkey, stage)] is None:
            raise OSError("object not found")
        return review.profile_answers(store.files[(hotkey, stage)], stage)

    async def put(tournament_id, hotkey, stage, profile):
        store.stored.append((hotkey, stage, profile.suspicious))
        return f"side/{tournament_id}/{hotkey}/{stage}/answers_profile.json"

    monkeypatch.setattr(review, "profile_stage_file", load)
    monkeypatch.setattr(review, "store_profile", put)
    monkeypatch.setattr(review, "_PROFILE_CACHE", {})
    return store


def _cleaned_stage_rows(db, hotkey, files, commit=None):
    for stage, rows in files.items():
        db.files[(hotkey, stage)] = rows
        db.stage_rows.append(
            {"hotkey": hotkey, "stage": stage, "commit_hash": commit, "code_review": None, "cleaned_at": "2027-01-10"}
        )


async def test_the_entry_review_sees_every_stage_file_and_a_suspicious_one_holds_the_miner(answers_store):
    _cascade(answers_store)
    _cleaned_stage_rows(answers_store, "ok", {"if": HONEST_ROWS, "maths": CARRIER_ROWS})
    answers_store.stage_rows.append({"hotkey": "ok", "stage": "code", "commit_hash": None, "code_review": None})  # not cleaned
    calls = []

    result = await review.review_side_submissions("t1", object(), "http://discord", _answers_reviewer(calls))

    (call,) = calls
    assert call["side_stage"] == cr.SIDE_ENTRY and set(call["side_answers"]) == {"if_profile.json", "maths_profile.json"}
    assert sorted(answers_store.stored) == [("ok", "if", False), ("ok", "maths", True)]
    assert "ok" in result.held and answers_store.rows["ok"]["code_review"] == "needs_review"
    (message,) = answers_store.sent
    assert "Pattern: answers profile (maths): rows that are mostly digits" in message
    assert "Evidence: answers profile: side/t1/ok/maths/answers_profile.json" in message
    assert "--side agree t1 ok" in message and "held" in message and "rejected" not in message


async def test_an_unreadable_answers_file_is_a_crashed_review(answers_store):
    _cascade(answers_store)
    _cleaned_stage_rows(answers_store, "ok", {"if": None})
    calls = []

    result = await review.review_side_submissions("t1", object(), None, _answers_reviewer(calls))

    assert calls == [] and answers_store.rows["ok"]["code_review"] == "error"
    assert "answers file could not be read" in result.held["ok"]


async def test_a_stage_that_takes_a_clean_review_still_holds_on_its_own_suspicious_file(answers_store):
    _cascade(answers_store)
    answers_store.rows["ok"].update(code_review="clean", code_review_reason="fine")  # reviewed with no maths file
    _cleaned_stage_rows(answers_store, "ok", {"maths": CARRIER_ROWS})
    calls = []

    result = await review.review_side_stage("t1", "maths", object(), "http://discord", _answers_reviewer(calls))

    assert calls == []  # the commit is not reviewed again
    assert "maths answers profile suspicious" in result.held["ok"]
    assert answers_store.stage_writes == [("ok", "maths", "needs_review", A)]
    assert len(answers_store.sent) == 1 and "maths_profile" not in answers_store.sent[0].split("Evidence:")[0]
    assert "Evidence: answers profile: side/t1/ok/maths/answers_profile.json" in answers_store.sent[0]


async def test_a_file_is_profiled_once_per_cycle(answers_store):
    _cascade(answers_store)
    _cleaned_stage_rows(answers_store, "ok", {"if": HONEST_ROWS})
    await review.review_side_submissions("t1", object(), None, _answers_reviewer([]))
    await review.review_side_stage("t1", "if", object(), None, _answers_reviewer(calls := []))
    assert answers_store.stored == [("ok", "if", False)] and calls == []


def test_a_benchmark_scan_hold_is_a_hold_of_the_entry_not_a_review_of_its_commit():
    assert review.is_copy_check_hold("benchmark scan: 12 answers rows match crown benchmark items (mmlu_pro 12)")
    assert review.is_copy_check_hold("maths: copy check: 80% near-copies of hotkey-a")
    assert not review.is_copy_check_hold("the script reads the eval set")
