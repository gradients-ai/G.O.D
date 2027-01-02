"""Offline tests of the code builder's merge of problem copies (strong tests, borrowed references), grader verify with
its fallback to a problem's own tests, test_strength, the train-only tier (rStar-Coder) and the open-r1 adapter."""

import json
from pathlib import Path

import pytest

from ops.tools.side_tournament import build_code_dataset as b
from ops.tools.side_tournament import code_joined_sources as joined


MAX_SOL = "input()\nprint(max(map(int, input().split())))"
SLOW_SOL = "import sys, time\ns = sys.stdin.read()\nif len(s) > 5000:\n    time.sleep(1.0)\nprint(max(map(int, s.split()[1:])))"

LEGENDS = {
    "strong": "Vasya keeps a row of shelves with books of various heights and wants to know how tall the tallest book on "
    "his shelves is, so that he can buy a new bookcase that fits every one of them comfortably.",
    "lender": "A gardener measured the heights of the sunflowers along a fence during a long summer and now asks you to "
    "report the height of the highest sunflower among all of the measured ones in the garden.",
    "borrower": "The town of Flowerton holds a contest for the tallest sunflower every single August; the jury measured "
    "every entry and wants the winning height printed so the mayor can hand out the ribbon.",
    "conflict": "The museum guard walks past glass cases holding gems of different weights; tell him the weight of the "
    "heaviest gem so the insurance company can price the whole collection before the night shift.",
    "slow": "Petya collects stamps from many countries and has written down the price of each stamp in his album; he wants "
    "to know the price of the most expensive stamp so he can insure the whole album against theft.",
}
SYNTH = (
    "A courier company tracks parcel weights during a busy morning shift; given the list of weights recorded by the "
    "scanner, print the weight of the heaviest parcel so that the loading crew can pick the right trolley for it."
)


def statement(legend: str) -> str:
    return (
        f"{legend}\n\n-----Input-----\n\nThe first line contains n, the second line n integers.\n\n-----Output-----\n\n"
        "Print the largest of them.\n\n-----Examples-----\nInput\n3\n1 5 2\nOutput\n5\n"
    )


def small_tests() -> list[tuple[str, str]]:
    rows = [[1, 5, 2], [7, 3], [4, 4, 9, 1], [10, 20, 30, 5], [6], [8, 2, 8], [3, 1, 2]]
    return [("3\n1 5 2\n", "5\n")] + [(f"{len(r)}\n{' '.join(map(str, r))}\n", f"{max(r)}\n") for r in rows]


def large_tests(base: int) -> list[tuple[str, str]]:
    out = []
    for k in range(3):
        values = [(i * 7919 + k + base) % 100003 for i in range(3000)]
        out.append((f"{len(values)}\n{' '.join(map(str, values))}\n", f"{max(values)}\n"))
    return out


def taco_row(pid: int, legend: str, tests, solution: str | None, url: str) -> dict:
    io = {"inputs": [i for i, _ in tests], "outputs": [o for _, o in tests]}
    return {
        "id": pid,
        "question": statement(legend),
        "solutions": [solution] if solution else [],
        "starter_code": "",
        "input_output": json.dumps(io),
        "url": url,
        "name": None,
        "source": "codeforces",
    }


def ccplus_row(problem_id: str, legend: str, tests, solution: str | None) -> dict:
    return {
        "source": "Codeforces",
        "id": problem_id,
        "title": None,
        "description": statement(legend),
        "checker": None,
        "true_positive_rate": 1.0,
        "true_negative_rate": 1.0,
        "test_cases": [{"input": i, "output": o} for i, o in tests],
        "correct_submissions": [{"code": solution, "language": "py3"}] if solution else [],
    }


def rstar_row(qid: str, question: str, seed: str | None, solutions: list[str]) -> dict:
    tests = small_tests()
    return {
        "question_id": qid,
        "question": question,
        "inputs": json.dumps([i for i, _ in tests]),
        "outputs": json.dumps([o for _, o in tests]),
        "solutions": solutions,
        "seed_question": seed,
        "seed_source": "codeforces",
    }


def write_sources(root: Path) -> dict[str, Path]:
    cf = "https://codeforces.com/problemset/problem/"
    taco = [
        taco_row(1, LEGENDS["strong"], small_tests(), MAX_SOL, cf + "1500/A"),
        taco_row(2, LEGENDS["borrower"], small_tests(), None, cf + "1600/B"),
        taco_row(3, LEGENDS["conflict"], small_tests(), MAX_SOL, cf + "1700/C"),
        taco_row(4, LEGENDS["slow"], small_tests(), SLOW_SOL, cf + "1800/D"),
    ]
    wrong = [(i, "999\n") for i, _ in small_tests()[1:3]]
    ccplus = [
        ccplus_row("1500_A", LEGENDS["strong"], small_tests()[:3] + large_tests(1), MAX_SOL),
        ccplus_row("1600_B", LEGENDS["lender"], small_tests() + large_tests(2), MAX_SOL),
        ccplus_row("1700_C", LEGENDS["conflict"] + " Weights are in grams.", wrong + large_tests(3), MAX_SOL),
        ccplus_row("1800_D", LEGENDS["slow"], small_tests()[:2] + large_tests(4), SLOW_SOL),
    ]
    rstar = [
        rstar_row("synthetic_1", SYNTH, None, []),  # no reference: kept unverified (train-only)
        rstar_row(
            "synthetic_2",
            SYNTH.replace("courier", "postal").replace("morning", "evening") + " " * 3,
            statement(LEGENDS["lender"]),
            [],
        ),
        rstar_row("synthetic_3", "Print the largest number of a list. " + SYNTH.replace("parcel", "box"), None, [MAX_SOL]),
    ]
    paths = {"taco_verified": root / "taco.json", "ccplus": root / "ccplus.jsonl", "rstar_synthetic": root / "rstar.jsonl"}
    paths["taco_verified"].write_text(json.dumps(taco))
    paths["ccplus"].write_text("".join(json.dumps(r) + "\n" for r in ccplus))
    paths["rstar_synthetic"].write_text("".join(json.dumps(r) + "\n" for r in rstar))
    lcb = root / "lcb.jsonl"
    lcb.write_text(
        json.dumps({"question_title": "Other", "question_content": "Trains leave every hour.", "platform": "atcoder",
                    "question_id": "abc999_c", "contest_date": "2023-08-21", "private_test_cases": "x"}) + "\n"
    )  # fmt: skip
    paths["lcb"] = lcb
    return paths


def config(**overrides) -> b.BuildConfig:
    base = dict(
        min_hidden_tests=3,
        max_tests=6,
        large_tests=2,
        strong_input_chars=10_000,
        timeout_s=4.0,
        workers=2,
        verify=True,
        reference_budget_s=1.2,
        train_only_without_reference=True,
        cluster_warn_share=1.0,
        cluster_fail_share=1.0,
    )
    return b.BuildConfig(**{**base, **overrides})


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> tuple[dict, dict[str, dict]]:
    root = tmp_path_factory.mktemp("code_merge")
    paths = write_sources(root)
    readers = {name: b.local_reader(b.SOURCES[name], str(paths[name])) for name in ("taco_verified", "ccplus", "rstar_synthetic")}
    manifest = b.build(root / "out", root / "work", config(), readers, {}, lcb_paths=[str(paths["lcb"])])
    rows = [json.loads(line) for line in (root / "out" / "questions.jsonl").read_text().splitlines()]
    return manifest, {(r["source"], r["source_id"]): r for r in rows}


def extra(row: dict) -> dict:
    return json.loads(row["extra"])


def test_exact_copy_merges_the_large_tests_in_and_is_strong(built):
    manifest, rows = built
    row = rows[("taco_verified", "1")]
    assert ("ccplus", "Codeforces/1500_A") not in rows  # one question, the TACO row first
    assert row["test_strength"] == "strong" == extra(row)["test_strength"]
    assert row["max_test_input_chars"] >= 10_000
    assert row["tests_from"] == ["ccplus", "taco_verified"]
    assert sum(len(t["input"]) >= 10_000 for t in extra(row)["tests"]) >= 2  # large_tests
    assert row["num_tests"] <= 6 and row["reference_verified"] is True
    assert manifest["accounting_ok"]


def test_key_mate_lends_tests_and_a_reference(built):
    _, rows = built
    borrower, lender = rows[("taco_verified", "2")], rows[("ccplus", "Codeforces/1600_B")]
    assert borrower["reference_from"] == "ccplus"
    assert borrower["test_strength"] == "strong" and borrower["cluster_id"] == lender["cluster_id"]


def test_copies_that_disagree_do_not_share_tests(built):
    manifest, rows = built
    row = rows[("taco_verified", "3")]
    assert row["test_strength"] == "weak" and row["tests_from"] == ["taco_verified"]
    assert manifest["merge"]["merge_conflicts"] >= 2  # each side refuses the other


def test_a_reference_too_slow_on_the_large_tests_keeps_the_own_tests(built):
    manifest, rows = built
    row = rows[("taco_verified", "4")]
    assert row["test_strength"] == "weak" and row["reference_verified"] is True
    assert max(len(t["input"]) for t in extra(row)["tests"]) < 5000 and row["tests_from"] == ["taco_verified"]
    assert manifest["verify"]["passed_with_own_tests"] >= 1


def test_train_only_rows_are_tagged_and_the_seed_copy_of_a_main_problem_is_dropped(built):
    manifest, rows = built
    synth = rows[("rstar_synthetic", "synthetic_1")]
    assert synth["tier"] == extra(synth)["tier"] == "train_only" and synth["reference_verified"] is None
    assert ("rstar_synthetic", "synthetic_2") not in rows  # its seed is a main problem's statement
    assert manifest["counts"]["train_only_near_main"] == 1
    assert rows[("rstar_synthetic", "synthetic_3")]["reference_verified"] is True
    assert all(r["tier"] == "main" for (source, _), r in rows.items() if source != "rstar_synthetic")
    strength = manifest["test_strength"]
    assert strength["strong"] + strength["weak"] == manifest["counts"]["final"]
    assert strength["by_tier"]["train_only"]["weak"] == 2
    # the pin-time bound: the singleton main questions against the production splits (far too few in a test set)
    draw = manifest["pool_draw"]
    assert not draw["ok"] and draw["sizes"] == {"final": 500, "spare": 500} and "Need 1000" in draw["error"]
    assert draw["drawable"] <= strength["singleton_main"]["strong"] + strength["singleton_main"]["weak"]
    assert any("cannot be drawn" in w for w in manifest["warnings"])


def test_the_validator_never_draws_an_rstar_row_of_the_built_set(built):
    """The built questions file through the validator's pool source (driver.pool_source_of_rows): the rStar rows carry
    tier train_only into their candidates, so a draw of every other question leaves them all in the train file."""
    from validator.side_tournament import driver
    from validator.side_tournament import pool

    _, rows = built
    source = driver.pool_source_of_rows("code", ((r["prompt"], r["extra"]) for r in rows.values()), None)
    rstar = {r["id"] for (src, _), r in rows.items() if src == "rstar_synthetic"}
    assert rstar and {c.id for c in source.candidates if c.tier == pool.TIER_TRAIN_ONLY} == rstar
    drawable = len(rows) - len(rstar)
    drawn = pool.pool_ids(pool.draw_pool(source.candidates, "seed", sizes={"final": drawable}))
    assert drawn == set(r["id"] for r in rows.values()) - rstar
    with pytest.raises(pool.InsufficientCandidatesError):
        pool.draw_pool(source.candidates, "seed", sizes={"final": drawable + 1})


def test_stored_tests_keep_the_largest_within_the_byte_cap():
    cfg = b.BuildConfig(stored_tests=4, max_tests=4, min_hidden_tests=2, max_stored_bytes=25_000)
    hidden = [{"input": "x" * n, "output": "1"} for n in (10, 9_000, 20, 12_000, 30, 11_000, 40)]
    stored = b.stored_hidden(hidden, cfg)
    assert [len(t["input"]) for t in stored] == [10, 12_000, 11_000, 40]  # 9,000 no longer fits; original order
    picked = b.select_tests([{**t, "sample": False} for t in hidden], cfg, 1)
    assert [len(t["input"]) for t in picked] == [10, 20, 12_000, 40]  # the largest, then spread


def test_aligned_sample_keeps_copies_together():
    cfg = b.BuildConfig(sample_mod=7, sample_bucket=3)
    problem = b.Problem(source="x", source_id="1", statement="S", tests=[], solutions=[], key="codeforces/1/A")
    copy = b.Problem(source="y", source_id="2", statement="other", tests=[], solutions=[], key="codeforces/1/A")
    assert b.sampled(problem, cfg) == (b.stable_hash(b.question_id("S")) % 7 == 3 or b.stable_hash("codeforces/1/A") % 7 == 3)
    if b.stable_hash("codeforces/1/A") % 7 == 3:
        assert b.sampled(copy, cfg)
    assert b.sampled(problem, b.BuildConfig())


def test_openr1_adapter():
    row = {
        "id": "1512/F",
        "contest_start_year": 2021,
        "input_mode": "stdio",
        "interaction_format": None,
        "generated_checker": None,
        "title": "Education",
        "description": "Polycarp wants a computer.",
        "input_format": "One integer.",
        "output_format": "One integer.",
        "note": None,
        "examples": [{"input": "1\n", "output": "2\n"}],
        "official_tests": [{"input": "2\n", "output": "4\n"}, {"input": "5 6 7 ...", "output": "1"}],
        "generated_tests": [{"input": "3\n", "output": "6\n"}],
        "solutions": ["print(2 * int(input()))"],
    }
    problem = joined.adapt_openr1(row)
    assert problem.key == "codeforces/1512/F" and problem.solutions == ["print(2 * int(input()))"]
    assert [t["input"] for t in problem.tests] == ["1\n", "2\n", "3\n"]  # the truncated official test is left out
    assert "-----Input-----" in problem.statement and "-----Examples-----" in problem.statement
    assert joined.adapt_openr1({**row, "contest_start_year": 2023}) == "too_recent"
    assert joined.adapt_openr1({**row, "generated_checker": "def check(): ..."}) == "special_judge"
    assert joined.adapt_openr1({**row, "input_mode": "file"}) == "not_stdio"
    assert joined.adapt_openr1({**row, "interaction_format": "Interact."}) == "interactive"


def test_rstar_adapter():
    row = rstar_row("synthetic_9", SYNTH, "Seed text.", ["\x60\x60\x60python\nprint(1)\n\x60\x60\x60"])
    problem = joined.adapt_rstar(row)
    assert problem.tier == "train_only" and problem.seed_statement == "Seed text." and problem.solutions == ["print(1)"]
    assert joined.adapt_rstar({**row, "outputs": json.dumps(["1"])}) == "unparseable"
    no_ref = joined.adapt_rstar({**row, "solutions": []})
    assert b.finalize(no_ref, b.BuildConfig(min_hidden_tests=3)) == "no_python_reference"
    assert isinstance(b.finalize(no_ref, b.BuildConfig(min_hidden_tests=3, train_only_without_reference=True)), dict)


def test_function_call_rows_become_json_stdin_tasks():
    pairs = [["foefet", "toffee"], ["ab", "cc"], ["Buckethead", "DeathCubeK"], ["abc", "cab"], ["x", "y"], ["aa", "a"]]
    io = {"fn_name": "is_anagram", "inputs": pairs, "outputs": [[True], [False], [True], [True], [False], [False]]}
    row = {
        "id": 7,
        "question": "Complete the function to return true if the two arguments are anagrams of each other.",
        "solutions": ["def is_anagram(test, original):\n    return sorted(original.lower()) == sorted(test.lower())\n"],
        "starter_code": "def is_anagram(test, original):",
        "input_output": json.dumps(io),
        "url": "",
    }
    assert b.adapt_taco(row) == "functional"  # off by default
    cfg = b.BuildConfig(function_call=True, min_hidden_tests=3)
    problem = b.adapt_taco(row, cfg)
    assert problem.tests[0] == {"input": '["foefet", "toffee"]\n', "output": "true\n"}
    assert problem.meta["fn_name"] == "is_anagram" and "json.dumps(result)" in problem.meta["prompt_suffix"]
    assert "Starter code" in problem.meta["prompt_suffix"]
    rec = b.finalize(problem, cfg)
    assert all(b.run_tests(rec["solutions"][0], [t], b.BuildConfig(timeout_s=2.0)) for t in rec["tests"])
    passed, _ = b._grader_passes(rec["solutions"][0], rec["tests"])
    assert passed
    row_out = b.question_row({**rec, "tests": rec["tests"]}, rec["id"], 1, True, cfg)
    assert row_out["task_kind"] == "function_call" and row_out["prompt"].endswith(rec["meta"]["prompt_suffix"])
    floats = {**io, "outputs": [[1.5]] * 6}
    assert b.adapt_taco({**row, "input_output": json.dumps(floats)}, cfg) == "functional"  # a float needs a tolerance
    klass = "class Solution:\n    def is_anagram(self, a, b):\n        return sorted(a.lower()) == sorted(b.lower())\n"
    rec2 = b.finalize(b.adapt_taco({**row, "solutions": [klass]}, cfg), cfg)
    assert b._grader_passes(rec2["solutions"][0], rec2["tests"])[0]
