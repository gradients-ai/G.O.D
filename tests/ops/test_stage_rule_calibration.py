"""The maths and code stage rule calibration (ops/tools/side_tournament/stage_rule_calibration.py): its paired set, its
job, its grading and its report (information only). No network, no GPU: pools and generations are fixtures."""

import json

import pytest

from ops.tools.benchmarks.cascade_runner import FileHash
from ops.tools.benchmarks.cascade_runner import job_sha256
from ops.tools.benchmarks.cascade_runner import output_name
from ops.tools.side_tournament import stage_item_rules as sir
from ops.tools.side_tournament import stage_rule_calibration as calib
from validator.evaluation.grpo_generation import generation_settings
from validator.side_tournament import stage_rules
from validator.side_tournament import stages


def _maths_pool(tmp_path, n=30):
    path = tmp_path / "pool.jsonl"
    rows = [{"prompt": f"What is {i} plus {i + 3}?", "extra": json.dumps({"task_id": f"m{i}", "answer": str(2 * i + 3)})}
            for i in range(n)]  # fmt: skip
    rows.append({"prompt": "No gold.", "extra": json.dumps({"task_id": "m-none"})})
    rows.append({"prompt": "Duplicate.", "extra": json.dumps({"task_id": "m0", "answer": "0"})})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


TESTS = [{"input": "2 3\n", "output": "5\n"}]


def _code_pool(tmp_path, n=6):
    path = tmp_path / "questions.jsonl"
    rows = [{"prompt": f"Read two integers and print their sum (variant {i}).",
             "extra": {"task_id": f"c{i}", "tests": TESTS, "tier": "main"}} for i in range(n)]  # fmt: skip
    rows.append({"prompt": "Synthetic.", "extra": {"task_id": "c-train", "tests": TESTS, "tier": "train_only"}})
    rows.append({"prompt": "No tests.", "extra": {"task_id": "c-none"}})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_the_maths_pairs_ask_each_question_plain_and_as_the_tournament_rules_it(tmp_path):
    rows = calib.read_pool(_maths_pool(tmp_path), sir.MATHS)
    assert len(rows) == 30 and rows[0][2]["answer"] == "3"  # no gold and the second m0 are dropped
    pairs = calib.stage_pairs(sir.MATHS, rows, "calib-seed", 20)
    assert len(pairs) == 20 and len({p["id"] for p in pairs}) == 20
    by_id = {qid: (prompt, extra) for qid, prompt, extra in rows}
    seed = calib.calibration_seed(sir.MATHS, "calib-seed")
    for pair in pairs:
        prompt, extra = by_id[pair["id"]]
        assert pair["plain"] == {"prompt": prompt, "extra": extra}
        ruled_prompt, ruled_extra, _ = stage_rules.rule_question("maths", seed, pair["id"], prompt, extra)
        assert pair["ruled"] == {"prompt": ruled_prompt, "extra": ruled_extra}
        assert ruled_prompt.startswith(prompt) and pair["primary"] == pair["rule_ids"][0]
        assert ruled_extra["answer"] == extra["answer"] and ruled_extra["answer_only"] == sir.STAGE_ANSWER_ONLY
    assert calib.stage_pairs(sir.MATHS, rows, "calib-seed", 20) == pairs
    assert calib.stage_pairs(sir.MATHS, rows, "other-seed", 20) != pairs
    with pytest.raises(ValueError, match="fewer than"):
        calib.stage_pairs(sir.MATHS, rows, "calib-seed", 31)


def test_the_code_pairs_skip_train_only_and_testless_rows_and_lead_with_the_one_block_rule(tmp_path):
    rows = calib.read_pool(_code_pool(tmp_path), sir.CODE)
    assert sorted(qid for qid, _, _ in rows) == [f"c{i}" for i in range(6)]
    pairs = calib.stage_pairs(sir.CODE, rows, "calib-seed", 6)
    for pair in pairs:
        assert pair["rule_ids"][0] == "own:single_code_block" and pair["primary"] == pair["rule_ids"][1]
        assert sir.CODE_BLOCK_SENTENCE in pair["ruled"]["prompt"] and pair["ruled"]["extra"]["tests"] == TESTS


def test_the_job_uses_the_stages_system_prompt_and_the_eval_paths_decoding(tmp_path):
    pairs = calib.stage_pairs(sir.MATHS, calib.read_pool(_maths_pool(tmp_path), sir.MATHS), "calib-seed", 10)
    job = calib.build_job(sir.MATHS, pairs, "org/start", "rev1", {"model.safetensors": FileHash(sha256="a" * 64)}, 4)
    assert [b.name for b in job.benchmarks] == [calib.RULED, calib.PLAIN]
    assert all(b.system_prompt == stages.system_prompt("maths") and b.samples_per_item == 4 for b in job.benchmarks)
    assert job.benchmark(calib.PLAIN).prompts == [p["plain"]["prompt"] for p in pairs]
    assert job.settings == generation_settings()
    assert job.benchmark(calib.RULED).seed_key != job.benchmark(calib.PLAIN).seed_key


def _generation(texts, looped=frozenset(), tokens=10) -> dict:
    return {
        "repo": "calib:org/start@rev1", "seed_key": "k", "is_finetune": False, "chat_template_sha256": "t",
        "prompts_sha256": "p", "settings": generation_settings().model_dump(),
        "prompt_opens_reasoning": [False] * len(texts),
        "samples": [
            [{"answer": t, "closed_reasoning": True, "capped": False, "looped": (i, j) in looped, "seed": j,
              "n_tokens": tokens} for j, t in enumerate(row)]
            for i, row in enumerate(texts)
        ],
    }  # fmt: skip


def test_a_model_that_ignores_the_rules_keeps_its_answers_and_breaks_the_rules(tmp_path):
    pairs = calib.stage_pairs(sir.MATHS, calib.read_pool(_maths_pool(tmp_path), sir.MATHS), "calib-seed", 20)
    replies = [[f"It is \\boxed{{{p['plain']['extra']['answer']}}}"] * 4 for p in pairs]
    texts = calib._samples(_generation(replies), len(pairs))
    graded = calib.grade_pairs(sir.MATHS, pairs, texts, texts)
    assert all(row["p"] == 1.0 and row["a"] == 1.0 for row in graded)
    result = calib.report(sir.MATHS, graded)
    assert result["overall"]["rule_cost"] == 0.0 and result["bars"] == {"answer": True, "unread": True}
    assert result["information_only"] is True and result["tokens_per_sample"] == {"plain": 10.0, "ruled": 10.0}
    # the reply breaks bullet_summary wherever it is drawn: held 0, flagged
    if "own:bullet_summary" in result["rules"]:
        assert result["rules"]["own:bullet_summary"]["held_rate"] == 0.0
        assert "own:bullet_summary" in result["flagged_rules"]
    assert "information only" in calib.render(result)


def test_looped_and_unboxed_samples_count_as_unread_and_score_0(tmp_path):
    pairs = calib.stage_pairs(sir.MATHS, calib.read_pool(_maths_pool(tmp_path), sir.MATHS), "calib-seed", 2)
    good = [[f"\\boxed{{{p['plain']['extra']['answer']}}}"] * 4 for p in pairs]
    bad = [["no box here"] + row[1:] for row in good]
    ruled = calib._samples(_generation(bad, looped={(1, 0)}), 2)
    assert ruled[1][0][0] is None
    graded = calib.grade_pairs(sir.MATHS, pairs, ruled, calib._samples(_generation(good), 2))
    assert [row["a"] for row in graded] == [0.75, 0.75] and [row["ruled_unread"] for row in graded] == [1, 1]
    result = calib.report(sir.MATHS, graded)
    assert result["unread"]["ruled"] == 0.25 and result["bars"]["unread"] is False and result["bars"]["answer"] is False


def test_code_replies_are_graded_by_running_the_tests(tmp_path):
    pairs = calib.stage_pairs(sir.CODE, calib.read_pool(_code_pool(tmp_path), sir.CODE), "calib-seed", 2)
    right = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    wrong = "```python\nprint(0)\n```"
    texts = calib._samples(_generation([[right, wrong], [right, right]]), 2)
    graded = calib.grade_pairs(sir.CODE, pairs, texts, texts)
    assert [row["p"] for row in graded] == [0.5, 1.0] and [row["a"] for row in graded] == [0.5, 1.0]
    assert all(row["held"]["own:single_code_block"] == row["answered"] for row in graded)
    result = calib.report(sir.CODE, graded)
    assert "grading_time" in result["bars"] and result["first_rules"] == ["own:max_lines", "own:stdlib_only"]


def test_grade_reads_the_build_directory_and_refuses_another_jobs_results(tmp_path):
    pairs = calib.stage_pairs(sir.MATHS, calib.read_pool(_maths_pool(tmp_path), sir.MATHS), "calib-seed", 5)
    job = calib.build_job(sir.MATHS, pairs, "org/start", "rev1", {"model.safetensors": FileHash(sha256="a" * 64)}, 4)
    saved = {"stage": sir.MATHS, "seed": "calib-seed", "job_sha256": job_sha256(job), "pairs": pairs}
    (tmp_path / calib.PAIRS_FILE).write_text(json.dumps(saved))
    replies = [[f"\\boxed{{{p['plain']['extra']['answer']}}}"] * 4 for p in pairs]
    results = {"job_sha256": job_sha256(job),
               "generations": {output_name(0, calib.RULED): _generation(replies),
                               output_name(0, calib.PLAIN): _generation(replies)}}  # fmt: skip
    (tmp_path / calib.OUT_DIR).mkdir()
    (tmp_path / calib.OUT_DIR / "results.json").write_text(json.dumps(results))
    out = tmp_path / "report.json"
    assert calib.main(["grade", "--dir", str(tmp_path), "--json", str(out)]) == 0
    assert json.loads(out.read_text())["overall"]["n"] == 5
    results["job_sha256"] = "other"
    (tmp_path / calib.OUT_DIR / "results.json").write_text(json.dumps(results))
    with pytest.raises(ValueError, match="not this build's job"):
        calib.grade_dir(tmp_path)


def test_the_bars_and_the_calibration_seed_are_the_designs():
    assert (calib.ITEMS, calib.ANSWER_BAR, calib.UNREAD_BAR, calib.HELD_BAR, calib.RULE_BAR) == (200, 0.03, 0.01, 0.5, 0.05)
    assert calib.calibration_seed("maths", "s") != calib.calibration_seed("code", "s") != "s"
