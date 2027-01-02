"""The checkable IF rebuild (build_checkable_if.py): the join to the Tulu-3 source rows, the gold parser, the rebuilt rows
the gold filters and the maths-pool overlap drop. No network: every source is a small jsonl fixture."""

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


MULTI = "Let a_1 = 2 and a_(n+1) = 2a_n.\n(1) Find a_3.\n(2) Find the sum of the first 4 terms."
COUPONS = (
    "Lucas has 45 coupons and gets five more. His sister Ava has a quarter as many coupons as Lucas. How many coupons do "
    "Lucas and Ava have together?"
)
COUPONS_SOLUTION = (
    "Lucas has 45 + 5 = 50 coupons. Ava has 50 / 4 = 12.5 coupons. Since we can't have a fraction of a coupon, we assume "
    "Ava has 12 coupons. Together they have 50 + 12 = 62 coupons. Thus \\boxed{62}."
)
CUBES = "What is the sum of the cubes of the first three positive integers?"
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
        pool_row("q-multi", NUMINA + "12", MULTI),  # two parts
        pool_row("q-rounded", GSM + "13", COUPONS),  # the solution drops a fraction: 62.5 stored as 62
        pool_row("q-worked", NUMINA + "14", CUBES),  # the code prints 36, the box says 35
        pool_row("q-other", "ai2-adapt-dev/flan_v2_converted_1", problem(12)),  # not a candidate
        pool_row("q-dolly", "dolly-1", problem(13), source="dolly"),
    ]
    source = [
        tulu(NUMINA + "1", problem(1), "```python\nprint(1 + 6)\n```\n```output\n7\n```\nTotal \\boxed{7}"),
        tulu(NUMINA + "2", "A completely different problem about ships.", "\\boxed{3}"),
        tulu(NUMINA + "333", problem(3), "So 3 - 5.5 = -2.5. The answer is $\\boxed{-2.5}$"),
        tulu(NUMINA + "4", problem(4), "No box here, 11."),
        tulu(NUMINA + "5", problem(5), "\\boxed{x + 1}"),
        tulu(NUMINA + "6", problem(6), "\\boxed{2, 3}"),
        tulu(GSM + "7", problem(7), "He has 600 + 600 = 1,200 goats, so \\boxed{1,200}"),
        tulu(GSM + "8", problem(8), "\\boxed{40}"),
        tulu(GSM + "9", problem(9), "That is 3 / 4 = 0.75, so \\boxed{\\frac{3}{4}}"),
        tulu(NUMINA + "10", TWIN, "12 / 4 = 3, so \\boxed{3}"),
        tulu(NUMINA + "11", RUN_TEXT, "```output\n29525\n```\n\\boxed{29525}"),
        tulu(NUMINA + "12", MULTI, "a_3 = 8 and the sum is 2 + 4 + 8 + 16 = 30, so \\boxed{30}"),
        tulu(GSM + "13", COUPONS, COUPONS_SOLUTION),
        tulu(NUMINA + "14", CUBES, "```python\nprint(1 + 8 + 27)\n```\n```output\n36\n```\nThe sum is \\boxed{35}"),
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
    assert counts["candidates"] == {"numinamath_tir": 10, "gsm8k": 4}
    assert numina["text_mismatch"] == 1 and numina["joined_by_base_id"] == 1 and numina["no_box"] == 1
    assert numina["not_a_number"] == 2 and numina["checkable"] == 2 and numina["overlap_dropped"] == 2
    assert gsm["reference_disagrees"] == 1 and gsm["second_reference_agrees"] == 1
    assert gsm["no_second_reference"] == 2  # q-frac and q-rounded: the reference step runs before the gold filters
    assert gsm["checkable"] == 2
    assert counts["overlap"] == {"checkable_equal": 1, "checkable_shared_run": 1}
    assert numina["multi_part"] == 1 and numina["worked_disagrees"] == 1 and gsm["rounded"] == 1
    gold_filtered = counts["gold_filtered"]
    assert gold_filtered["total"] == 3 and gold_filtered["per_source"] == {"numinamath_tir": 2, "gsm8k": 1}
    assert gold_filtered["per_reason"]["multi_part"] == 1 and gold_filtered["per_reason"]["rounded"] == 1
    assert set(gold_filtered["per_reason"]) == set(b.GOLD_FILTER_REASONS)
    assert built["manifest"]["config"]["gold_filters"]["reasons"] == list(b.GOLD_FILTER_REASONS)
    assert counts["rows_read"] == 16 and counts["rows_written"] == 14 and counts["checkable_rows_written"] == 4
    assert built["manifest"]["files"]["pool.jsonl"]["rows"] == 14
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
        NUMINA + "12",
        GSM + "13",
        NUMINA + "14",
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


# ---- gold filters


@pytest.mark.parametrize(
    "stem, reason",
    [
        (problem(1), None),
        (COUPONS, None),
        ("Find the value of $f(1) + f(2)$ when $f(x) = x^2$.", None),  # f(1), f(2) are not part marks
        ("The graph of $y = 2x + 1$ passes through $(a, 5)$. Find $a$.", None),  # a function's graph is given
        ("Ashley has a picture frame that is 8 inches tall. How many inches is half of it?", None),
        ("She sets the table for 6 guests and 2 more arrive. How many places does she set?", None),
        ("Find the arithmetic square root of 49.", None),
        ("Find the sum of all integers $n$ with $n^2 < 10$.", None),
        (MULTI, "multi_part"),
        ("In the sequence $a_n$: (I) find $a_2$; (II) find $a_5$.", "multi_part"),
        ("Given $x + y = 5$: (a) find $x$ when $y = 1$; (b) find $y$ when $x = 1$.", "multi_part"),
        ("Part 1: find $x$ when $2x = 6$.", "multi_part"),
        ("① Find $a$. ② Find $b$.", "multi_part"),
        ("Given $E(X)$. (Ⅰ) Find $E(X)$. (Ⅱ) Find $p$ when $E(X) = 1$.", "multi_part"),
        ("If $2x - a = 0$ and $x = 1$, then $a = \\boxed{2}$.", "answer_in_stem"),
        ("Given $0 < a < 1$, show that $a^2 < 1$ and give the least integer above $a$.", "asks_non_number"),
        ("Then, $n=$ \\_\\_\\_\\_, and the constant term is \\_\\_\\_\\_.", "multi_part"),
        ("How many apples does Ann have? How many pears does Bob have?", "multi_part"),
        ("A shape is made from five unit cubes, as shown. What is its surface area?", "figure"),
        ("In the diagram, $AB = 5$. Find $BC$.", "figure"),
        ("Using the table below, find the total number of pets.", "figure"),
        ("What is $1 + 1$?\n\nA. 1\nB. 2\nC. 3", "multiple_choice"),
        ("What is $1 + 1$? (A) 1 (B) 2 (C) 3", "multiple_choice"),
        ("Ethan has 360 GB at 100 songs per GB and Sophia 20 GB at 500 songs per GB. Who has more songs?", "asks_non_number"),
        ("Prove that the square of an odd number leaves a remainder of 1 when divided by 8.", "asks_non_number"),
        ("Find all primes $p$ such that $p + 4$ and $p + 8$ are prime.", "several_answers"),
        ("Given $a = 3$ and $b = 2$, find the square root of $a + 2b + 9$.", "plus_minus"),
    ],
)
def test_stem_reason(stem, reason):
    assert b.stem_reason(stem) == reason


LIBRARY = (
    "City Library had 17 bookshelves. So, (1/4) * 17 = 0.25 * 17 = 4.25 bookshelves were moved. We can round down to 4. "
    "So University Library now has 36 + 4 = 40 bookshelves. Thus \\boxed{40}."
)


@pytest.mark.parametrize(
    "solution, stem, gold, name, reason",
    [
        ("He has 7 + 3 = 10 goats. Thus \\boxed{10}.", problem(7), "10", b.GSM8K, None),
        ("The total is 500 + 1560 = \\boxed{2060} dollars.", problem(7), "2060", b.GSM8K, None),
        (
            "```python\nprint(sp.Rational(1, 3))\n```\n```output\n0.333333333333333\n```\n\\boxed{\\frac{1}{3}}",
            CUBES,
            "1/3",
            b.NUMINA,
            None,
        ),
        ("```python\nprint(a, b)\n```\n```output\n(1, 28)\n```\nSo $b = \\boxed{28}$", CUBES, "28", b.NUMINA, None),
        (
            "Round 12.46 to the nearest tenth: 12.46 - 0.06 = 12.4... so 12.5 = 12.5, \\boxed{12.5}",
            "Round 12.46 to the nearest tenth.",
            "12.5",
            b.GSM8K,
            None,
        ),
        (COUPONS_SOLUTION, COUPONS, "62", b.GSM8K, "rounded"),
        (LIBRARY, problem(1), "40", b.GSM8K, "rounded"),
        (
            "So 20 + 40 = 60 and $1.1 * 4 / 3 = 1.467$ then 1467 + 150 = 1617, \\boxed{1617}",
            problem(1),
            "1617",
            b.GSM8K,
            "inexact_step",
        ),
        ("The touchdowns are 24 / 7 = 3. Thus \\boxed{3}.", problem(1), "3", b.GSM8K, "inexact_step"),
        ("The square root is $\\pm 7$, the positive root is \\boxed{7}", problem(1), "7", b.NUMINA, "plus_minus"),
        ("So $a = \\boxed{2}$ and $b = \\boxed{3}$.", problem(1), "3", b.NUMINA, "several_answers"),
        (
            "```python\nprint(1 + 8 + 27)\n```\n```output\n36\n```\nThe sum is \\boxed{35}",
            CUBES,
            "35",
            b.NUMINA,
            "worked_disagrees",
        ),
        ("```output\n536.8421052631579\n```\nSo \\boxed{537}", CUBES, "537", b.NUMINA, "worked_disagrees"),
        ("So 50 / 4 = 12.5 and the total is 50 + 12.5 = 62.5. Thus \\boxed{62}.", problem(1), "62", b.GSM8K, "worked_disagrees"),
        ("The answer is \\boxed{8}.", problem(1), "8", b.GSM8K, "no_worked_answer"),
        (
            "She will be 2 * 8 = 16, which is meaningless. Let's rephrase the question: 2 * 14 = 28, so \\boxed{14}.",
            problem(1),
            "14",
            b.GSM8K,
            "solution_doubts",
        ),
        (
            "There are 80 * 20 = 1600 visitors (assuming a 4-week month), so \\boxed{1600}.",
            problem(1),
            "1600",
            b.GSM8K,
            "solution_doubts",
        ),
        ("Let's assume the bookshelf costs x. Then 1100 / 2 = 550, so \\boxed{550}.", problem(1), "550", b.GSM8K, None),
        ("Sammy made 35 - 28 = 7 mistakes. So \\boxed{7}.", problem(1), "7", b.GSM8K, None),
    ],
)
def test_solution_reason(solution, stem, gold, name, reason):
    assert b.solution_reason(solution, stem, gold, name) == reason


@pytest.mark.parametrize(
    "worked, gold, agrees",
    [
        ("62.5", "62", False),
        ("62", "62", True),
        ("62.0", "62", True),
        ("6.666666666666667", "6.67", False),
        ("6.666666666666667", "20/3", True),
        ("-1.06504239000616e-16", "0", True),
        ("Fraction(207, 110)", "207/110", True),
        ("1/3", "1/3", True),
        ("{m: 23, y: 1}", "23", True),
        ("[-1, 2]", "9", False),
        ("x + 1", "2", False),
    ],
)
def test_worked_agrees_uses_the_maths_comparer(worked, gold, agrees):
    assert b.worked_agrees(worked, gold) is agrees


def test_inexact_step_checks_plain_arithmetic_only():
    assert b.inexact_step("So 3 * 4 = 12 and $1,200 + $300 = $1,500.") is None
    assert b.inexact_step("(2/3) * 72 = 0.6666666666666666 * 72 = 48") is None  # float noise, not a rounding
    assert b.inexact_step("a_{10} + 1 = 79") is None  # a symbol in the step
    assert b.inexact_step("So 120 + 2x - 4 = 240") is None  # 2x is a term, not 2 times -4
    assert b.inexact_step("$3 \\cdot 20 + 7 = 67$") is None  # the step starts with a symbol
    assert b.inexact_step("230 / 3 = 76.67 minutes") == "230 / 3 = 76.67"
    assert b.inexact_step("1 + 2 = 3, then 3 x 16 = 432") == "3 x 16 = 432"
    assert b.inexact_step("The average is 62 miles / 3 = 20.67 miles.") == "62 / 3 = 20.67"  # unit words read past
    assert b.inexact_step("$1.1 billion * 4/3 = $1.467 billion") == "$1.1 * 4/3 = $1.467"
    assert b.inexact_step("We divide by 6. 32 / 6 = 5.33 ounces") == "32 / 6 = 5.33"  # the full stop is not the step's
    assert b.inexact_step("It is 320 miles / 40 miles per hour = 8 hours.") is None
    assert b.inexact_step("So 2 x 3 = 6 and 4 apples = 4") is None


@pytest.mark.parametrize(
    "gold, repeating",
    [("5.33", True), ("26.67", True), ("2.833", True), ("0.17", True), ("5.3", False), ("5.5", False), ("136.08", False)]
    + [("34.56", False), ("12", False), ("16/3", False), ("0.3333", True), ("1.50", False)],
)
def test_repeating_decimal(gold, repeating):
    assert b.repeating_decimal(gold) is repeating


def test_a_rounded_third_is_filtered_for_gsm8k_only():
    solution = "Each collects 53 / 3 on average, so \\boxed{17.67}."
    assert b.solution_reason(solution, problem(1), "17.67", b.GSM8K) == "repeating_decimal"
    assert b.solution_reason(solution, "Round it to the nearest hundredth.", "17.67", b.GSM8K) != "repeating_decimal"


@pytest.mark.parametrize(
    "boxes, gold, reason",
    [
        (["7"], "7", None),
        (["\\frac{14}{2}", "7.0"], "7", None),
        (["\\$51"], "51", None),
        (["3", "-3"], "3", "cot_disagrees"),  # two CoT answers for one text
        (["0.489"], "43/88", "cot_disagrees"),  # rounded: no float tolerance
        (["1 \\text{ or } 5"], "5", "cot_disagrees"),
        ([None], "5", "cot_disagrees"),
        ([], "5", "cot_unmatched"),
        (None, "5", "cot_unmatched"),
    ],
)
def test_cot_reason(boxes, gold, reason):
    assert b.cot_reason(boxes, gold) == reason


def test_the_cot_source_filters_numina_rows_only(built, tmp_path):
    tmp = built["tmp"]
    cot = [
        {"problem": problem(1).upper(), "solution": "So the farmer has $\\boxed{\\frac{14}{2}}$ goats."},  # agrees
        {"problem": problem(7), "solution": "\\boxed{5}"},  # a GSM8K-style problem: not read
        # problem(3) (q-fallback, gold -2.5) has no CoT problem: cot_unmatched
    ]
    manifest, _ = b.build(
        built["pool"],
        str(tmp_path / "cot"),
        str(tmp / "tulu.jsonl"),
        [str(tmp / "maths.jsonl")],
        base_prompts_path=str(tmp / "bases.jsonl"),
        reference_path=str(tmp / "ref.jsonl"),
        version="test",
        built_at="2027-01-03T00:00:00Z",
        cot_path=write_jsonl(tmp_path / "cot.jsonl", cot),
    )
    out = _by_source_id([json.loads(line) for line in (tmp_path / "cot" / "pool.jsonl").read_text().splitlines()])
    checkable = {sid for sid, row in out.items() if json.loads(row["extra"]).get("checkable")}
    assert checkable == {NUMINA + "1", GSM + "7", GSM + "9"}
    assert out[NUMINA + "999"] == {row["source_id"]: row for row in built["rows"]}[NUMINA + "999"]  # a plain IF row
    numina = manifest["counts"]["per_source"]["numinamath_tir"]
    assert numina["cot_matched"] == 1 and numina["cot_unmatched"] == 1 and numina["cot_disagrees"] == 0
    assert manifest["counts"]["gold_filtered"]["per_reason"]["cot_unmatched"] == 1
    assert manifest["config"]["numina_cot"].startswith(b.NUMINA)
    assert built["manifest"]["config"]["numina_cot"].startswith("not applied")


def test_cot_files_checks_the_pinned_revision(tmp_path):
    (tmp_path / "train-00000-of-00005.parquet").write_bytes(b"not the pinned file")
    files = b.cot_files(str(tmp_path), "some-other-revision")
    assert files == {"train-00000-of-00005.parquet": b._sha256(str(tmp_path / "train-00000-of-00005.parquet"))}
    with pytest.raises(b.CheckableBuildError):
        b.cot_files(str(tmp_path), b.NUMINA_COT_REVISION)


def test_a_solution_that_will_not_split_an_item_is_rounded():
    solution = "Half of 27 is 27 / 2 = 13.5, and since cupcakes can't be split, they sold 13. So 27 - 13 = 14, \\boxed{14}."
    assert b.solution_reason(solution, problem(1), "14", b.GSM8K) == "rounded"
