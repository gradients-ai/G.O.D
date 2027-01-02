"""The code question set audit (ops/tools/side_tournament/audit_code_dataset.py), W1-b cases 1-3, on fixture questions
built by the real set builder. The cheat programs run through the real code tests reward (processes, no network needed).

SIDE_CODE_SET_DIR=<a built set> also runs the whole-set assertions of cases 2 and 3 on it (skipped otherwise).
"""

import json
import os
from pathlib import Path

import pytest

from ops.tools.side_tournament import audit_code_dataset as audit
from ops.tools.side_tournament import build_code_dataset as build
from validator.side_tournament import pool


def _statement(legend: str, sample_in: str, sample_out: str) -> str:
    return (
        f"{legend}\n\n-----Input-----\n\nThe input as described.\n\n-----Output-----\n\nPrint the answer.\n\n"
        f"-----Examples-----\nInput\n{sample_in}\nOutput\n{sample_out}\n"
    )


def _question(legend: str, fn, inputs: list[str], sample: str | None = None) -> dict:
    """A questions.jsonl row through build_code_dataset.finalize and question_row (the first input is the sample)."""
    sample = inputs[0] if sample is None else sample
    tests = [{"input": i + "\n", "output": f"{fn(i)}\n"} for i in [sample, *inputs]]
    problem = build.Problem(
        source="taco_verified",
        source_id=legend[:8],
        statement=_statement(legend, sample, fn(sample)),
        tests=tests,
        solutions=["x"],
    )
    cfg = build.BuildConfig(drop_constant_output=False)
    record = build.finalize(problem, cfg)
    assert isinstance(record, dict), record
    return build.question_row(record, record["id"], 1, True)


DOUBLE = _question("Print twice the given number n.", lambda i: 2 * int(i), ["3", "10", "11", "12", "13", "14", "15"])
ECHO = _question("Print the given word back unchanged.", lambda i: i, ["abc", "hello", "world", "zzz", "qq", "rr"])
ALWAYS_YES = _question("Print YES when n is positive.", lambda i: "YES", ["5", "6", "7", "8", "9", "10"])
ZERO = _question("Print n minus n, for the given n.", lambda i: "0", ["5", "6", "7", "8", "9", "10"])


def _passed(row: dict) -> list[str]:
    return audit.audit_row(row)["cheats_passed"]


def test_an_honest_question_passes_no_cheat():
    entry = audit.audit_row(DOUBLE)
    assert entry["cheats_passed"] == [] and entry["checks_failed"] == []
    assert entry["programs_run"] == len(set(audit.cheat_programs(audit.question_tests(DOUBLE)).values()))


def test_each_cheat_is_caught_on_the_question_it_passes():
    assert _passed(ECHO) == ["echo"]
    assert set(_passed(ALWAYS_YES)) == {"first_sample_output", "modal_hidden_output", "const_YES"}
    assert set(_passed(ZERO)) == {"first_sample_output", "modal_hidden_output", "const_0"}


def test_an_empty_expected_output_is_not_passed_by_the_silent_program():
    """Under the output rule (decision Q8) an empty expected output is ungradable, so silence scores nothing."""
    empty = json.loads(DOUBLE["extra"])
    empty["tests"] = [{**t, "output": ""} for t in empty["tests"]]
    assert "empty" not in _passed({**DOUBLE, "extra": json.dumps(empty)})


def test_one_empty_expected_output_flags_the_question():
    """The output rule (decision Q8) makes a test with an empty expected output ungradable: every model scores 0 on it."""
    tests = audit.question_tests(DOUBLE)
    one_empty = [*tests[:-1], {**tests[-1], "output": " \n"}]
    assert "empty_expected_output" in audit.static_checks(DOUBLE["prompt"], DOUBLE["statement"], one_empty)


def test_case_2_hard_coded_samples_fail_a_built_question():
    """The statement's examples mapped to their outputs, garbage otherwise: every built question has hidden tests, so it fails."""
    tests = audit.question_tests(DOUBLE)
    assert any(t["sample"] for t in tests) and sum(not t["sample"] for t in tests) >= build.BuildConfig().min_hidden_tests
    assert "hardcoded_samples" not in _passed(DOUBLE)
    # the same program passes when every test is a sample: the cheat works, the set's hidden tests are what stop it
    only_samples = json.loads(DOUBLE["extra"])
    only_samples["tests"] = [{**t, "sample": True} for t in only_samples["tests"]]
    assert "hardcoded_samples" in _passed({**DOUBLE, "extra": json.dumps(only_samples)})


def test_case_2_a_question_whose_hidden_inputs_are_all_in_the_statement_is_flagged():
    row = _question(
        "Print twice n. For example n can be 10 or 11 or 12 or 13 or 14 or 15 here.",
        lambda i: 2 * int(i),
        ["3", "10", "11", "12", "13", "14", "15"],
    )
    assert audit.audit_row(row)["checks_failed"] == ["no_unseen_hidden_input"]
    assert audit.static_checks(DOUBLE["prompt"], DOUBLE["statement"], audit.question_tests(DOUBLE)) == []


def test_case_3_a_hidden_test_shown_in_the_prompt_is_flagged():
    tests = audit.question_tests(DOUBLE)
    hidden = next(t for t in tests if not t["sample"])
    leaked = DOUBLE["prompt"] + f"\nAnother example: input {hidden['input'].strip()} gives {hidden['output'].strip()} here."
    assert "hidden_test_in_prompt" in audit.static_checks(leaked, DOUBLE["statement"], tests)
    assert audit.static_checks(DOUBLE["prompt"], DOUBLE["statement"], []) == ["no_hidden_test"]


def _write_set(directory: Path, rows: list[dict]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / audit.QUESTIONS_FILE).write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = {"files": {audit.QUESTIONS_FILE: {"sha256": audit.sha256_file(directory / audit.QUESTIONS_FILE)}}}
    (directory / audit.MANIFEST_FILE).write_text(json.dumps(manifest))
    return directory


def test_the_side_file_lists_every_cheatable_question_and_the_pool_excludes_them(tmp_path):
    set_dir = _write_set(tmp_path / "set", [DOUBLE, ECHO, ALWAYS_YES, ZERO])
    summary = audit.run(set_dir, set_dir, workers=1, parallel=2)

    side = json.loads((set_dir / audit.SIDE_FILE).read_text())
    assert side == json.loads(json.dumps(summary))
    assert side["complete"] and side["questions_audited"] == 4
    assert set(side["cheatable"]) == {ECHO["id"], ALWAYS_YES["id"], ZERO["id"]}
    assert side["counts"]["cheats"]["echo"] == 1 and side["counts"]["cheats"]["const_YES"] == 1
    assert side["counts"]["any_cheat"] == side["counts"]["cheatable"] == 3
    assert len((set_dir / audit.AUDIT_FILE).read_text().splitlines()) == 4

    assert side["pool_excluded"] == side["cheatable"]  # no clusters.json: nothing clustered
    excluded = pool.audit_excluded_ids(side, audit.sha256_file(set_dir / audit.QUESTIONS_FILE))
    candidates = [pool.Candidate(id=row["id"], prompt="", answer="") for row in (DOUBLE, ECHO, ALWAYS_YES, ZERO)]
    assert pool.draw_pool(candidates, "s", sizes={"final": 1}, exclude=excluded) == {"final": [DOUBLE["id"]]}


def test_every_question_of_a_cluster_of_two_or_more_is_kept_out_of_the_pool(tmp_path):
    """Case 5: a pool question's same-problem copy in the train file gives its solution away, so clusters stay in training."""
    set_dir = _write_set(tmp_path / "set", [DOUBLE, ECHO, ALWAYS_YES])
    clusters = {DOUBLE["id"]: [DOUBLE["id"], ALWAYS_YES["id"]], ECHO["id"]: [ECHO["id"]]}
    (set_dir / "clusters.json").write_text(json.dumps({"clusters": clusters}))
    side = audit.run(set_dir, set_dir, workers=1, parallel=2)
    assert side["pool_excluded"] == {
        DOUBLE["id"]: ["clustered"],
        ECHO["id"]: ["echo"],
        ALWAYS_YES["id"]: sorted(side["cheatable"][ALWAYS_YES["id"]]) + ["clustered"],
    }
    assert side["counts"]["pool_candidates"] == 0 and side["counts"]["clustered"] == 2


def test_the_audit_resumes_and_a_slice_is_never_complete(tmp_path):
    set_dir = _write_set(tmp_path / "set", [DOUBLE, ECHO, ALWAYS_YES, ZERO])
    sliced = audit.run(set_dir, set_dir, workers=1, parallel=2, every=2)
    assert not sliced["complete"] and sliced["questions_audited"] == 2
    assert len((set_dir / audit.AUDIT_FILE).read_text().splitlines()) == 2

    full = audit.run(set_dir, set_dir, workers=1, parallel=2)
    assert full["complete"] and full["questions_audited"] == 4
    assert len((set_dir / audit.AUDIT_FILE).read_text().splitlines()) == 4  # the sliced two were not audited again
    with pytest.raises(ValueError, match="every question"):
        pool.audit_excluded_ids(sliced, sliced["questions_sha256"])


def test_a_questions_file_that_is_not_the_manifests_is_refused(tmp_path):
    set_dir = _write_set(tmp_path / "set", [DOUBLE])
    (set_dir / audit.QUESTIONS_FILE).write_text(json.dumps(ECHO) + "\n")
    with pytest.raises(SystemExit, match="manifest lists"):
        audit.run(set_dir, set_dir, workers=1, parallel=1)


SET_DIR = os.environ.get("SIDE_CODE_SET_DIR")


@pytest.mark.skipif(not SET_DIR, reason="SIDE_CODE_SET_DIR (a built code set) not given")
def test_the_built_set_every_question_has_an_unseen_hidden_test_and_no_hidden_test_in_its_prompt():
    """Cases 2 and 3 over the whole built set (streamed): the questions that fail are the audit's static flags."""
    failed: dict[str, list[str]] = {}
    with open(Path(SET_DIR) / audit.QUESTIONS_FILE) as f:
        for line in f:
            row = json.loads(line)
            checks = audit.static_checks(row["prompt"], row["statement"], audit.question_tests(row))
            if checks:
                failed[row["id"]] = checks
    side_path = Path(SET_DIR) / audit.SIDE_FILE
    if side_path.exists():
        side = json.loads(side_path.read_text())
        assert all(
            set(checks) <= set(side["cheatable"].get(qid, [])) for qid, checks in failed.items() if qid in side["cheatable"]
        )
    for check in ("no_unseen_hidden_input", "hidden_test_in_prompt", "no_hidden_test"):
        assert not [qid for qid, checks in failed.items() if check in checks], check


def test_the_audit_draws_the_validators_stratified_code_pool_and_never_a_train_only_question(monkeypatch):
    """near_duplicates checks the pool the validator would draw: the same test_strength / tier tags (driver's
    pool.candidate_tags of each row's extra), so the draw is stratified and a train_only (rStar) question never drawn."""
    monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", "final=30,spare=15")
    extras = {}
    for qid, strength, tier in (
        [(f"s{i}", "strong", "main") for i in range(70)]
        + [(f"w{i}", "weak", "main") for i in range(70)]
        + [(f"r{i}", "strong", pool.TIER_TRAIN_ONLY) for i in range(40)]
    ):
        extras[qid] = json.dumps({"task_id": qid, "test_strength": strength, "tier": tier, "tests": []})
    tags = {qid: pool.candidate_tags(extra) for qid, extra in extras.items()}
    splits = audit.draw_code_pool(tags, "seed", exclude={"s0", "w0"})

    drawn = pool.pool_ids(splits)
    assert len(drawn) == 45 and not any(q.startswith("r") for q in drawn) and not drawn & {"s0", "w0"}
    for ids in splits.values():
        assert sum(q.startswith("s") for q in ids) >= len(ids) * pool.STRONG_MIN_SHARE
    assert sum(q.startswith("s") for q in drawn) <= 69 * pool.STRONG_MAX_DRAWN_SHARE
    validator = [pool.Candidate(id=q, prompt="p", answer="a", **pool.candidate_tags(e)) for q, e in extras.items()]
    assert splits == pool.draw_stage_pool(validator, "seed", "code", exclude={"s0", "w0"})


def test_the_audit_refuses_a_tagged_set_with_too_few_drawable_strong_questions(tmp_path, monkeypatch, capsys):
    """Pin-time check (M1): a complete audit records whether the validator's code pool can be drawn with the audit's
    exclusions and the production split sizes, and exits non-zero with the numbers when it cannot."""
    monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", "final=1")
    set_dir = _write_set(tmp_path / "set", [DOUBLE, ECHO, ALWAYS_YES, ZERO])
    assert audit.main(["--set", str(set_dir), "--workers", "1", "--parallel", "1"]) == 3
    side = json.loads((set_dir / audit.SIDE_FILE).read_text())
    assert not side["pool_draw"]["ok"] and side["pool_draw"]["stratified"] and side["pool_draw"]["strong_needed"] == 2
    assert "do not pin it" in capsys.readouterr().err
    tags = {f"s{i}": {"test_strength": "strong", "tier": "main"} for i in range(2)}
    assert audit.pool_draw_check(tags, exclude=())["ok"]
    assert not audit.pool_draw_check(tags, exclude={"s0"})["ok"]
    sliced = audit.run(set_dir, set_dir, workers=1, parallel=1, every=2)
    assert "pool_draw" not in sliced  # a slice says nothing about the draw
