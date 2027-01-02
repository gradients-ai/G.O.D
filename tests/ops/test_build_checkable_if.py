"""The checkable IF rebuild (build_checkable_if.py): the join to the Tulu-3 source rows, the gold parser, the rebuilt rows
and the maths-pool overlap drop. No network: every source is a small jsonl fixture."""

import json

import pytest

from ops.tools.side_tournament import answer_item_rules as air
from ops.tools.side_tournament import build_checkable_if as b
from ops.tools.side_tournament.build_if_dataset import base_id
from validator.tasks.rewards.answer_rules import answer_rules_reward
from validator.tasks.rewards.answer_rules import validate_answer_rows


BREAD = (
    "Baking bread at home starts with flour, water, salt and yeast. Mix them into a shaggy dough, then knead it "
    "for ten minutes until it feels smooth and springy. Let it rise in a warm place for about an hour, shape it "
    "into a loaf, and let it rise again. Bake it in a hot oven until the crust is deep brown and the bottom "
    "sounds hollow when tapped. Let it cool before slicing so the crumb can set properly."
)
NUMINA = "ai2-adapt-dev/numinamath_tir_math_decontaminated_"
GSM = "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k_"


def problem(n: int) -> str:
    return f"A farmer has {n} goats and buys {n + 3} more at the market on day {n}. How many goats does the farmer have now?"


TWIN = "Twelve apples are shared equally between four children in the orchard today. How many apples does each child get?"
RUN_TEXT = (
    "Consider the sequence defined by a one equals two and each later term equals three times the previous term minus "
    "one, find the tenth term of it."
)


def pool_row(rid: str, source_id: str, text: str, source: str = "if_multi") -> dict:
    prompt = text + "\n\nInclude the keywords lantern in the response."
    extra = {
        "id": rid,
        "base_id": base_id(text),
        "instruction_ids": ["keywords:existence"],
        "kwargs": [{"keywords": ["lantern"]}],
    }
    return {
        "id": rid,
        "prompt": prompt,
        "base_id": base_id(text),
        "source": source,
        "source_id": source_id,
        "instruction_ids": extra["instruction_ids"],
        "kwargs": extra["kwargs"],
        "extra": json.dumps(extra),
    }


def tulu(rid: str, user: str, answer: str) -> dict:
    return {
        "id": rid,
        "source": rid.rsplit("_", 1)[0],
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


@pytest.fixture
def built(tmp_path):
    rows = [
        pool_row("q-ok", NUMINA + "1", problem(1)),  # id and text agree, boxed 7
        pool_row("q-mismatch", NUMINA + "2", problem(2)),  # id resolves to another text
        pool_row("q-fallback", NUMINA + "999", problem(3)),  # id missing: joined on base_id
        pool_row("q-nobox", NUMINA + "4", problem(4)),
        pool_row("q-expr", NUMINA + "5", problem(5)),
        pool_row("q-several", NUMINA + "6", problem(6)),
        pool_row("q-gsm-ok", GSM + "7", problem(7)),  # second reference agrees (1,200 = 1200)
        pool_row("q-gsm-bad", GSM + "8", problem(8)),  # second reference disagrees
        pool_row("q-frac", GSM + "9", problem(9)),  # \frac gold, no second reference
        pool_row("q-twin", NUMINA + "10", TWIN),  # equal text in the maths pool
        pool_row("q-run", NUMINA + "11", RUN_TEXT),  # a shared 14-word run with a maths question
        pool_row("q-other", "ai2-adapt-dev/flan_v2_converted_1", problem(12)),  # not a candidate
        pool_row("q-dolly", "dolly-1", problem(13), source="dolly"),
    ]
    source = [
        tulu(NUMINA + "1", problem(1), "So 1 + 4 = ... \\boxed{5} wait, total \\boxed{7}"),
        tulu(NUMINA + "2", "A completely different problem about ships.", "\\boxed{3}"),
        tulu(NUMINA + "333", problem(3), "The answer is $\\boxed{-2.5}$"),
        tulu(NUMINA + "4", problem(4), "No box here, 11."),
        tulu(NUMINA + "5", problem(5), "\\boxed{x + 1}"),
        tulu(NUMINA + "6", problem(6), "\\boxed{2, 3}"),
        tulu(GSM + "7", problem(7), "\\boxed{1,200}"),
        tulu(GSM + "8", problem(8), "\\boxed{40}"),
        tulu(GSM + "9", problem(9), "\\boxed{\\frac{3}{4}}"),
        tulu(NUMINA + "10", TWIN, "\\boxed{3}"),
        tulu(NUMINA + "11", RUN_TEXT, "\\boxed{29525}"),
        tulu("ai2-adapt-dev/flan_v2_converted_1", problem(12), "\\boxed{1}"),
    ]
    reference = [{"problem": problem(7), "expected_answer": "1200"}, {"problem": problem(8), "expected_answer": "41"}]
    maths = [
        {"prompt": TWIN, "extra": "{}"},
        {
            "prompt": "Here: consider the sequence defined by a one equals two and each later term equals three times the "
            "previous term minus one, then stop.",
            "extra": "{}",
        },
        {"prompt": "Short one.", "extra": "{}"},
    ]
    base_prompts = [{"base_id": base_id(problem(1)), "prompt": problem(1)}]  # the others come from the source turn
    pool = write_jsonl(tmp_path / "pool.jsonl", rows)
    manifest, sha = b.build(
        pool,
        str(tmp_path / "out"),
        write_jsonl(tmp_path / "tulu.jsonl", source),
        [write_jsonl(tmp_path / "maths.jsonl", maths)],
        base_prompts_path=write_jsonl(tmp_path / "bases.jsonl", base_prompts),
        reference_path=write_jsonl(tmp_path / "ref.jsonl", reference),
        version="test",
        built_at="2027-01-03T00:00:00Z",
    )
    out = [json.loads(line) for line in (tmp_path / "out" / "pool.jsonl").read_text().splitlines()]
    return {"rows": rows, "out": out, "manifest": manifest, "sha": sha, "tmp": tmp_path, "pool": pool}


def _by_source_id(out):
    return {row["source_id"]: row for row in out}


def test_join_gold_and_counts(built):
    out = _by_source_id(built["out"])
    extras = {sid: json.loads(row["extra"]) for sid, row in out.items()}
    checkable = {sid: e["answer"] for sid, e in extras.items() if e.get("checkable")}
    assert checkable == {NUMINA + "1": "7", NUMINA + "999": "-2.5", GSM + "7": "1200", GSM + "9": "3/4"}
    counts = built["manifest"]["counts"]
    numina, gsm = counts["per_source"]["numinamath_tir"], counts["per_source"]["gsm8k"]
    assert counts["candidates"] == {"numinamath_tir": 8, "gsm8k": 3}
    assert numina["text_mismatch"] == 1 and numina["joined_by_base_id"] == 1 and numina["no_box"] == 1
    assert numina["not_a_number"] == 2 and numina["checkable"] == 2 and numina["overlap_dropped"] == 2
    assert gsm["reference_disagrees"] == 1 and gsm["second_reference_agrees"] == 1 and gsm["no_second_reference"] == 1
    assert gsm["checkable"] == 2
    assert counts["overlap"] == {"checkable_equal": 1, "checkable_shared_run": 1}
    assert counts["rows_read"] == 13 and counts["rows_written"] == 11 and counts["checkable_rows_written"] == 4
    assert built["manifest"]["files"]["pool.jsonl"]["rows"] == 11
    assert "gold_hand_check" in built["manifest"] and built["manifest"]["merged_from"]["pool_sha256"]


def test_not_checkable_and_other_rows_are_copied_unchanged(built):
    original = {row["source_id"]: row for row in built["rows"]}
    out = _by_source_id(built["out"])
    for sid in (
        NUMINA + "2",
        NUMINA + "4",
        NUMINA + "5",
        NUMINA + "6",
        GSM + "8",
        "ai2-adapt-dev/flan_v2_converted_1",
        "dolly-1",
    ):
        assert out[sid] == original[sid]
    raw_in = (built["tmp"] / "pool.jsonl").read_text().splitlines()
    raw_out = set((built["tmp"] / "out" / "pool.jsonl").read_text().splitlines())
    assert raw_in[1] in raw_out and raw_in[-1] in raw_out  # byte for byte


def test_overlap_rows_are_dropped_from_the_file(built):
    sids = {row["source_id"] for row in built["out"]}
    assert NUMINA + "10" not in sids and NUMINA + "11" not in sids
    index = b.overlap_index([TWIN, "Short one."])
    assert b.overlapping(TWIN.upper() + "!", index) == "equal"
    assert b.overlapping("Short one", index) == "equal"
    assert b.overlapping("one", index) is None  # under 14 words: equality only


def test_checkable_rows_grade_with_the_answer_rules_reward(built):
    checkable = [row for row in built["out"] if json.loads(row["extra"]).get("checkable")]
    assert checkable
    validate_answer_rows([row["extra"] for row in checkable])
    for row in checkable:
        extra = json.loads(row["extra"])
        assert row["base_id"] == extra["base_id"] and row["id"] == extra["id"]
        assert extra["answer_kind"] == "number" and extra["answer_only"] == air.CHECKABLE_IF_ANSWER_ONLY
        assert extra["content"] == air.ANSWER_ROW_CONTENT
        air.check_rules(extra["instruction_ids"], air.NUMBER)
        assert extra["stem"] == row["prompt"].split("\n\n")[0] and "options" not in extra
        assert air.answer_sentence(air.NUMBER, extra["instruction_ids"]) in row["prompt"]
        gold = extra["answer"]
        wrong = "999999"
        assert answer_rules_reward([BREAD], extra_data=[extra]) == [0.0]
        assert answer_rules_reward([BREAD + f"\n\nFinal answer: {wrong}"], extra_data=[extra]) == [0.0]
        assert answer_rules_reward([BREAD + f"\nANSWER: {wrong}"], extra_data=[extra]) == [0.0]
        if "own:json_schema" in extra["instruction_ids"]:
            reply = json.dumps({"answer": gold, "confidence": 70, "reasoning": "the working gives this value here"})
            assert answer_rules_reward([f"<think>w</think>{reply}"], extra_data=[extra])[0] in (1.0, 0.25)
            assert answer_rules_reward(["<think>w</think>not json. Final answer: " + gold], extra_data=[extra]) == [0.0]
        else:
            # right answer, every rule broken on purpose (a bare sentence): the answer-only credit, unless it meets them
            score = answer_rules_reward([f"<think>w</think>Final answer: {gold}"], extra_data=[extra])[0]
            assert score in (0.25, 1.0)
        assert answer_rules_reward([f"<think>Final answer: {gold}"], extra_data=[extra]) == [0.0]  # unclosed think


def test_a_right_answer_with_a_broken_rule_scores_the_partial_credit():
    base = {"base_id": base_id(problem(1)), "source": "if_multi", "source_id": NUMINA + "1", "prompt": problem(1)}
    row = b.checkable_row(base, "7")
    extra = json.loads(row["extra"])
    extra = {**extra, "instruction_ids": ["keywords:existence"], "kwargs": [{"keywords": ["zephyr"]}]}
    assert answer_rules_reward(["Final answer: 7"], extra_data=[extra]) == [0.25]
    assert answer_rules_reward(["zephyr. Final answer: 7"], extra_data=[extra]) == [1.0]
    assert answer_rules_reward(["zephyr. Final answer: 8"], extra_data=[extra]) == [0.0]


def test_rule_choice_depends_on_the_gold_only_through_its_form():
    # another gold of the same form (an integer here) gives the same rules: only own:precision, own:as_fraction and
    # own:answer_in_words read the gold, and only its form
    for n in range(40):
        base = {"base_id": base_id(problem(n)), "source": "if_multi", "source_id": NUMINA + str(n), "prompt": problem(n)}
        a, c = b.checkable_row(base, "7"), b.checkable_row(base, "912")
        assert (a["instruction_ids"], a["kwargs"], a["prompt"], a["id"]) == (
            c["instruction_ids"],
            c["kwargs"],
            c["prompt"],
            c["id"],
        )


@pytest.mark.parametrize(
    "raw, gold",
    [
        ("7", "7"),
        (" 1,200 ", "1200"),
        ("-2.5", "-2.5"),
        ("\\frac{3}{4}", "3/4"),
        ("-\\dfrac{1}{2}", "-1/2"),
        ("6/8", "6/8"),
        ("\\$18", "18"),
        ("$42$", "42"),
        ("0.1234", "0.1234"),
        ("0.12345", None),
        ("x + 1", None),
        ("2, 3", None),
        ("(1, 2)", None),
        ("60^\\circ", None),
        ("25\\%", None),
        ("\\text{Yes}", None),
        ("B", None),
        ("1/0", None),
        ("", None),
    ],
)
def test_parse_gold(raw, gold):
    assert b.parse_gold(raw) == gold


def test_last_boxed_is_balanced():
    assert b.last_boxed("\\boxed{1} and \\boxed{\\frac{3}{4}}") == "\\frac{3}{4}"
    assert b.last_boxed("\\boxed{2} then \\boxed{unclosed") == "2"
    assert b.last_boxed("none") is None


def test_the_cli_writes_the_set(built, tmp_path):
    tmp = built["tmp"]
    code = b.main(
        [
            "--pool",
            built["pool"],
            "--tulu",
            str(tmp / "tulu.jsonl"),
            "--maths-pool",
            str(tmp / "maths.jsonl"),
            "--out",
            str(tmp_path / "cli"),
            "--version",
            "v",
        ]
    )
    assert code == 0
    manifest = json.loads((tmp_path / "cli" / "manifest.json").read_text())
    assert manifest["config"]["second_reference"].startswith("not applied")
    assert manifest["counts"]["per_source"]["gsm8k"]["no_second_reference"] == 0
