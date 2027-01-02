"""The rule-cost calibration tool (ops/tools/side_tournament/rule_cost_calibration.py): its paired set, its job, its
per-sample grading and its report with the bars (information only). No network, no GPU: pools and generations are
fixtures."""

import json

import pytest

from ops.tools.benchmarks import mmlu_pro
from ops.tools.benchmarks.cascade_runner import FileHash
from ops.tools.benchmarks.cascade_runner import job_sha256
from ops.tools.benchmarks.cascade_runner import output_name
from ops.tools.side_tournament import answer_item_rules as air
from ops.tools.side_tournament import rule_cost_calibration as calib
from tests.validator.side_tournament.test_r1_answer_items import LOADERS
from tests.validator.side_tournament.test_rule_cost import checkable
from validator.evaluation.grpo_generation import generation_settings
from validator.side_tournament import gates


def _pool_file(tmp_path, n=20):
    path = tmp_path / "pool.jsonl"
    lines = [json.dumps({"prompt": p, "extra": json.dumps(e)}) for _, p, e in checkable(n)]
    lines += [json.dumps({"prompt": "Write a poem.", "extra": json.dumps({"id": f"if-plain-{i}"})}) for i in range(5)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _pairs(tmp_path, n_checkable=10):
    pairs = calib.mcq_pairs("calib-seed", LOADERS)
    return pairs + calib.checkable_pairs(calib.read_checkable(_pool_file(tmp_path)), "calib-seed", n_checkable)


def test_every_mcq_item_of_the_draw_is_asked_both_ways_on_its_own_seed(tmp_path):
    pairs = calib.mcq_pairs("calib-seed", LOADERS)
    assert len(pairs) == 450 and len({p["id"] for p in pairs}) == 450
    assert {p["part"] for p in pairs} == {"mmlu_pro", "supergpqa"} and sum(p["part"] == "mmlu_pro" for p in pairs) == 300
    by_id = {item.id: item for item in LOADERS["mmlu_pro"]()}
    for pair in pairs:
        plain, ruled = pair["plain"], pair["ruled"]
        assert "instruction_ids" not in plain["extra"] and plain["prompt"].endswith(mmlu_pro.PROMPT_SUFFIX)
        assert ruled["extra"]["instruction_ids"] == pair["rule_ids"] and pair["primary"] == pair["rule_ids"][0]
        assert plain["extra"]["answer"] == ruled["extra"]["answer"]  # the same question, the same option order
        if pair["part"] == "mmlu_pro":
            assert plain["prompt"] == by_id[pair["id"]].prompt
    assert calib.mcq_pairs("calib-seed", LOADERS) == pairs
    # the calibration seed is not a tournament's: no week's term draws these items in this order
    week = gates.build_mcq_term_set("calib-seed", LOADERS)
    assert [p["id"] for p in pairs] != list(week.question_ids)


def test_the_checkable_questions_come_from_the_if_pool_both_ways(tmp_path):
    rows = calib.read_checkable(_pool_file(tmp_path))
    assert len(rows) == 20  # the plain IF rows are not checkable
    pairs = calib.checkable_pairs(rows, "calib-seed", 10)
    assert len(pairs) == 10 and all(p["part"] == gates.CHECKABLE_PART for p in pairs)
    by_id = {qid: (prompt, extra) for qid, prompt, extra in rows}
    for pair in pairs:
        prompt, extra = by_id[pair["id"]]
        assert pair["ruled"]["prompt"] == prompt and pair["ruled"]["extra"]["instruction_ids"] == extra["instruction_ids"]
        assert pair["plain"]["prompt"] == extra["stem"] + "\n\n" + air.NUMBER_SENTENCE
        assert pair["plain"]["extra"] == {"answer": extra["answer"], "answer_kind": "number"}
    assert calib.checkable_pairs(rows, "calib-seed", 10) == pairs
    with pytest.raises(ValueError, match="fewer than"):
        calib.checkable_pairs(rows, "calib-seed", 21)


def test_the_job_asks_the_ruled_and_the_plain_prompts_with_the_eval_paths_decoding(tmp_path):
    pairs = _pairs(tmp_path)
    files = {"model.safetensors": FileHash(sha256="a" * 64)}
    job = calib.build_job(pairs, "org/start", "rev1", files, 4)
    assert [b.name for b in job.benchmarks] == [calib.RULED, calib.PLAIN]
    assert all(b.question_ids == [p["id"] for p in pairs] and b.samples_per_item == 4 for b in job.benchmarks)
    assert job.benchmark(calib.RULED).prompts == [p["ruled"]["prompt"] for p in pairs]
    assert job.benchmark(calib.PLAIN).prompts == [p["plain"]["prompt"] for p in pairs]
    assert job.settings == generation_settings() and job.original_model == gates.GATE_ORIGINAL_MODEL
    assert job.models[0].repo == "org/start" and job.models[0].revision == "rev1"
    assert job.benchmark(calib.RULED).seed_key != job.benchmark(calib.PLAIN).seed_key


# ---- grading


def _generation(texts: list[list[str]], looped=frozenset()) -> dict:
    settings = generation_settings().model_dump()
    return {
        "repo": "calib:org/start@rev1", "seed_key": "k", "is_finetune": False, "chat_template_sha256": "t",
        "prompts_sha256": "p", "settings": settings, "prompt_opens_reasoning": [False] * len(texts),
        "samples": [
            [{"answer": t, "closed_reasoning": True, "capped": False, "looped": (i, j) in looped, "seed": j}
             for j, t in enumerate(row)]
            for i, row in enumerate(texts)
        ],
    }  # fmt: skip


def _plain_reply(pair):
    gold = pair["plain"]["extra"]["answer"]
    return f"Final answer: {gold}" if pair["part"] == gates.CHECKABLE_PART else f"The answer is ({gold})."


def test_a_model_that_ignores_the_rules_loses_the_answer_only_where_a_rule_moves_it(tmp_path):
    """Always the plain answer sentence: P = 1; under own:json_schema the answer is the JSON's alone, so it is lost there
    (a core rule: flagged); every other rule keeps the answer (A = 1, cost 0) but is broken."""
    pairs = _pairs(tmp_path)
    replies = [[_plain_reply(p)] * 4 for p in pairs]
    graded = calib.grade_pairs(pairs, replies, replies)
    result = calib.report(calib.grade_pairs(pairs, replies, replies))
    assert all(row["p"] == 1.0 for row in graded)
    json_items = [row for row in graded if "own:json_schema" in row["rule_ids"]]
    assert json_items and all(row["a"] == 0.0 for row in json_items)
    others = [row for row in graded if not {"own:json_schema", "detectable_format:json_format"} & set(row["rule_ids"])]
    assert others and all(row["a"] == 1.0 for row in others)
    share = len(json_items) / len(graded)
    assert result["overall"]["rule_cost"] == pytest.approx(share, abs=1e-9) and result["overall"]["plain_mean"] == 1.0
    rule = result["rules"]["own:json_schema"]
    assert rule["rule_cost"] == 1.0 and rule["core"] is True and rule["flagged"] is True
    assert "own:json_schema" in result["flagged_rules"] and result["overall_within_bar"] is False
    assert result["information_only"] is True and result["core_rule_bar"] == calib.CORE_RULE_BAR
    assert result["parts"]["mcq"]["n"] == 450 and result["parts"][gates.CHECKABLE_PART]["n"] == 10
    text = calib.render(result)
    assert "information only" in text and "own:json_schema" in text and "FLAG" in text and "OVER" in text


def test_a_model_that_answers_the_same_both_ways_costs_nothing_and_looped_samples_score_0(tmp_path):
    pairs = [p for p in _pairs(tmp_path) if "own:final_line" in p["rule_ids"] and len(p["rule_ids"]) == 1][:3]
    assert pairs
    replies = []
    for pair in pairs:
        extra = pair["ruled"]["extra"]
        gold = extra["answer"]
        replies.append([f"The answer is ({gold}) because of the reasons given.\nANSWER: {gold}"] * 4)
    graded = calib.grade_pairs(pairs, replies, replies)
    assert all(row["a"] == 1.0 and row["f"] == 1.0 and row["held"]["own:final_line"] == 4 for row in graded)
    result = calib.report(graded)
    assert result["overall"]["rule_cost"] == 0.0 and result["overall_within_bar"] and not result["flagged_rules"]
    assert result["rules"]["own:final_line"]["held_rate"] == 1.0 and result["unread"] == {"plain": 0.0, "ruled": 0.0}
    # a looped sample is not graded (0), as on the eval path, and counts as unread
    texts = calib._texts(_generation(replies, looped={(0, 0)}), len(pairs))
    assert texts[0][0] is None and texts[0][1] == replies[0][1]
    again = calib.grade_pairs(pairs, texts, replies)
    assert again[0]["a"] == 0.75 and again[0]["ruled_unread"] == 1 and again[0]["plain_unread"] == 0


def test_grade_reads_the_build_directory_and_refuses_another_jobs_results(tmp_path):
    pairs = _pairs(tmp_path)[:6]
    job = calib.build_job(pairs, "org/start", "rev1", {"model.safetensors": FileHash(sha256="a" * 64)}, 4)
    (tmp_path / calib.PAIRS_FILE).write_text(json.dumps({"seed": "s", "job_sha256": job_sha256(job), "pairs": pairs}))
    replies = [[_plain_reply(p)] * 4 for p in pairs]
    results = {
        "job_sha256": job_sha256(job),
        "generations": {output_name(0, calib.RULED): _generation(replies), output_name(0, calib.PLAIN): _generation(replies)},
    }
    (tmp_path / calib.OUT_DIR).mkdir()
    (tmp_path / calib.OUT_DIR / "results.json").write_text(json.dumps(results))
    report_path = tmp_path / "report.json"
    assert calib.main(["grade", "--dir", str(tmp_path), "--json", str(report_path)]) == 0
    saved = json.loads(report_path.read_text())
    assert saved["overall"]["n"] == 6 and saved["overall"]["plain_mean"] == 1.0
    results["job_sha256"] = "other"
    (tmp_path / calib.OUT_DIR / "results.json").write_text(json.dumps(results))
    with pytest.raises(ValueError, match="not this build's job"):
        calib.grade_dir(tmp_path)


def test_the_bars_are_fables_and_the_calibration_seed_is_its_own():
    assert calib.OVERALL_BAR == 0.03 and calib.CORE_RULE_BAR == 0.05 and calib.CHECKABLE_ITEMS == 150
    assert calib.CORE_RULE_IDS == {entry.rule_id for entry in air.CORE}
    assert calib.calibration_base("s") != gates.term_draw_seed("s")
