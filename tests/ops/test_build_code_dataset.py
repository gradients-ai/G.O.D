"""Offline tests of the code-stage dataset builder (fixtures only, no network)."""

import dataclasses
import json
from pathlib import Path

import pytest

from ops.tools.side_tournament import build_code_dataset as b


MAX_SOL = "input()\nprint(max(map(int, input().split())))"
VOWEL_SOL = "s = input()\nprint(sum(c in 'aeiou' for c in s))"
EASY_SOL = "n = int(input())\ntotal = 0\nfor i in range(n + 1):\n    total += i\nprint(total)"
HARD_SOL = "n = int(input())\nprint(n * (n + 1) // 2)"
DOUBLE_SOL = "print(2 * int(input()))"
LAMP_SOL = (
    "n = int(input())\ns = input()\n"
    "print(sum(1 for i, c in enumerate(s) if c == 'o' and ((i > 0 and s[i - 1] == 'x') or (i + 1 < n and s[i + 1] == 'x'))))"
)
LAMP_TEXT = (
    "Takahashi is standing in front of a very long corridor with N lamps, numbered 1 through N from the west. "
    "Lamp i is lit if S_i is the character o and dark if it is the character x. "
    "Print the number of lit lamps that are directly next to at least one dark lamp."
)


def statement(legend: str, sample_in: str, sample_out: str) -> str:
    return (
        f"{legend}\n\n-----Input-----\n\nThe first line contains the data described above.\n\n-----Output-----\n\n"
        f"Print the answer.\n\n-----Examples-----\nInput\n{sample_in}\nOutput\n{sample_out}\n"
    )


def taco_row(pid, text, tests, solution, url="", name=None, fn_name=None) -> dict:
    io = {"inputs": [i for i, _ in tests], "outputs": [o for _, o in tests]}
    if fn_name:
        io["fn_name"] = fn_name
    return {
        "id": pid,
        "question": text,
        "solutions": [solution] if solution else [],
        "starter_code": "",
        "input_output": json.dumps(io),
        "url": url,
        "name": name,
        "source": "codeforces",
        "difficulty": "EASY",
    }


def cases(fn, inputs: list[str]) -> list[tuple[str, str]]:
    return [(i + "\n", f"{fn(i)}\n") for i in inputs]


def lamps(i: str) -> int:
    n, s = i.split("\n")
    return sum(1 for k, c in enumerate(s) if c == "o" and ((k > 0 and s[k - 1] == "x") or (k + 1 < int(n) and s[k + 1] == "x")))


def vowels(i: str) -> int:
    return sum(c in "aeiou" for c in i)


MAX_TESTS = [("8\n13 9 2 7 4 11 6 10\n", "13\n"), ("3\n1 2 3\n", "3\n"), ("4\n-5 -2 -9 -1\n", "-1\n")]
MAX_TESTS += [("1\n42\n", "42\n"), ("5\n5 4 3 2 1\n", "5\n")]
TEXTS = {
    "url_task": "Vasya keeps a row of shelves with books of various heights and wants to know how tall the tallest book on "
    "his shelves is, so that he can buy a new bookcase that fits every one of them comfortably.",
    "url_mate": "A gardener measured the heights of the sunflowers along a fence during a long summer and now asks you to "
    "report the height of the highest sunflower among all of the measured ones.",
    "bad_ref": "The museum guard walks past glass cases holding gems of different weights; tell him the weight of the "
    "heaviest gem so the insurance company can price the whole collection.",
    "dup_a": "Count how many vowels appear in the given line of text. The vowels are the letters a, e, i, o and u; every "
    "other character, including spaces, is not a vowel and must be ignored by your program.",
    "dup_b": "Professor Lingua is studying old manuscripts and wants a quick tool: for a single sentence written in "
    "lowercase letters and blanks, report the total number of characters that belong to the set of five classical vowels.",
    "easy": "Little Petya writes the numbers from one up to n on the blackboard, one after another, and then his teacher "
    "asks him to add all of the written numbers together. Help Petya find the total. Here n is at most one thousand.",
    "hard": "A triangular pyramid of oranges has layers; the k-th layer from the top holds exactly k oranges. Given the "
    "number of layers, which may be as large as ten to the eighteenth power, output how many oranges the pyramid holds.",
    "double": "Each pair of socks consists of two socks. Given the number of pairs in the drawer, output how many "
    "individual socks the drawer contains in total, counting every single sock separately from its partner.",
}


def taco_rows() -> list[dict]:
    rows = [
        taco_row(
            1, statement(TEXTS["url_task"], *MAX_TESTS[0]), MAX_TESTS, MAX_SOL, "https://codeforces.com/problemset/problem/1873/A"
        ),
        taco_row(2, statement(TEXTS["url_mate"], *MAX_TESTS[0]), MAX_TESTS, MAX_SOL),
        taco_row(3, statement(TEXTS["bad_ref"], *MAX_TESTS[0]), MAX_TESTS, "print(0)"),
        taco_row(
            4,
            statement(LAMP_TEXT, "5\nooxoo", "2"),
            cases(lamps, ["5\nooxoo", "3\nooo", "4\noxox", "6\nxoooox", "1\no"]),
            LAMP_SOL,
        ),
    ]
    vowel_a = cases(vowels, ["programming contest tasks", "hello world", "xyz", "aeiou aeiou", "queue"])
    vowel_b = cases(vowels, ["programming contest tasks", "banana split", "rhythm", "education", "a e i"])
    rows.append(taco_row(5, statement(TEXTS["dup_a"], "programming contest tasks", "6"), vowel_a, VOWEL_SOL))
    rows.append(taco_row(6, statement(TEXTS["dup_b"], "programming contest tasks", "6"), vowel_b, VOWEL_SOL))
    tri = lambda i: int(i) * (int(i) + 1) // 2  # noqa: E731
    rows.append(taco_row(7, statement(TEXTS["easy"], "4", "10"), cases(tri, ["4", "1", "17", "100", "999", "250"]), EASY_SOL))
    hard_inputs = ["10", str(10**17), "123456789012", "99", str(10**18), "7"]
    rows.append(taco_row(8, statement(TEXTS["hard"], "10", "55"), cases(tri, hard_inputs), HARD_SOL))
    double = cases(lambda i: 2 * int(i), ["3", "1", "50", "1000", "77"])
    rows.append(taco_row(9, statement(TEXTS["double"], "3", "6"), double, DOUBLE_SOL))
    # dropped by the filters
    rows.append(taco_row(10, statement("Print the largest of the numbers, the weak one.", *MAX_TESTS[0]), MAX_TESTS[:3], MAX_SOL))
    special = "Arrange the numbers in any order you like. If there are multiple answers, print any of them."
    rows.append(taco_row(11, statement(special, *MAX_TESTS[0]), MAX_TESTS, MAX_SOL))
    rows.append(taco_row(12, statement("This is an interactive problem. Guess the number.", *MAX_TESTS[0]), MAX_TESTS, MAX_SOL))
    rows.append(taco_row(13, "Implement solve(a, b).", [("1", "2"), ("2", "3"), ("3", "4"), ("4", "5")], "x", fn_name="solve"))
    constant = [("1\n", "YES\n"), ("2\n", "YES\n"), ("3\n", "YES\n"), ("4\n", "YES\n")]
    rows.append(taco_row(14, statement("Answer whether the number is a number.", "1", "YES"), constant, "print('YES')"))
    rows.append(taco_row(15, statement("Print the biggest value with no reference at all.", *MAX_TESTS[0]), MAX_TESTS, None))
    return rows


def deepcoder_rows() -> list[dict]:
    dup = taco_rows()[4]  # the same statement as dup_a: an exact duplicate, merged into the TACO row
    io = json.loads(dup["input_output"])
    reverse = cases(lambda i: i[::-1], ["abc", "racecar!", "hello there", "x", "stressed"])
    reverse_text = statement("Write the given word backwards, last letter first, the way a mirror would show it.", "abc", "cba")
    rows = [
        {"problem": dup["question"], "tests": json.dumps(io), "solutions": json.dumps([VOWEL_SOL])},
        {
            "problem": "Solve the following coding problem using the programming language python:\n\n"
            + reverse_text
            + "\n\nThe input will be stdin and you should print your solution to stdout\n\n\n"
            + "Now solve the problem and return the code.",
            "tests": json.dumps([{"type": "stdin_stdout", "input": i, "output": o} for i, o in reverse]),
            "solutions": json.dumps(["print(input()[::-1])"]),
        },
    ]
    return rows


def lcb_rows() -> list[dict]:
    base = {"contest_date": "2023-08-21T00:00:00", "starter_code": "", "public_test_cases": "[]", "private_test_cases": "xx"}
    return [
        {
            **base,
            "question_title": "A. Short Shelf",
            "question_content": "An unrelated text about shelves and a cat.",
            "platform": "codeforces",
            "question_id": "1873_A",
            "contest_id": "1873",
        },
        {
            **base,
            "question_title": "Lamp Corridor",
            "question_content": LAMP_TEXT,
            "platform": "atcoder",
            "question_id": "abc999_b",
            "contest_id": "abc999",
        },
        {
            **base,
            "question_title": "Trains",
            "question_content": "Trains leave the station every hour on the hour.",
            "platform": "atcoder",
            "question_id": "abc999_c",
            "contest_id": "abc999",
        },
    ]


def write_fixtures(root: Path) -> tuple[Path, Path, Path]:
    taco = root / "taco_verified.json"
    taco.write_text(json.dumps(taco_rows(), indent=2))
    deepcoder = root / "deepcoder_taco.jsonl"
    deepcoder.write_text("".join(json.dumps(r) + "\n" for r in deepcoder_rows()))
    lcb = root / "lcb.jsonl"
    lcb.write_text("".join(json.dumps(r) + "\n" for r in lcb_rows()))
    return taco, deepcoder, lcb


def config(**overrides) -> b.BuildConfig:
    base = dict(
        min_hidden_tests=3,
        max_tests=6,
        timeout_s=2.0,
        workers=2,
        memory_bytes=512 << 20,
        verify=True,
        cross_exec=True,
        cluster_warn_share=1.0,
        cluster_fail_share=1.0,
    )
    return b.BuildConfig(**{**base, **overrides})


def run_build(root: Path, cfg: b.BuildConfig, chunk_rows: int = 4, limit: int | None = None) -> dict:
    taco, deepcoder, lcb = write_fixtures(root)
    readers = {
        "taco_verified": b.local_reader(b.SOURCES["taco_verified"], str(taco)),
        "deepcoder_taco": b.local_reader(b.SOURCES["deepcoder_taco"], str(deepcoder)),
    }
    return b.build(root / "out", root / "work", cfg, readers, {}, limit=limit, chunk_rows=chunk_rows, lcb_paths=[str(lcb)])


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> tuple[dict, Path]:
    root = tmp_path_factory.mktemp("code_build")
    return run_build(root, config()), root / "out"


def ids_by_text() -> dict[str, str]:
    rows = taco_rows()
    names = ["url_task", "url_mate", "bad_ref", "lamp", "dup_a", "dup_b", "easy", "hard", "double"]
    return {name: b.question_id(row["question"]) for name, row in zip(names, rows)}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_manifest_counts_add_up(built):
    manifest, _ = built
    counts = manifest["counts"]
    assert manifest["accounting_ok"]
    assert counts["rows_read"] == 17
    assert counts["dropped_by_filter"] == {
        "unparseable": 0,
        "functional": 1,
        "interactive": 1,
        "special_judge": 1,
        "unvalidated_tests": 0,
        "no_tests": 0,
        "weak_tests": 1,
        "constant_output": 1,
        "no_python_reference": 1,
        "too_recent": 0,
        "not_stdio": 0,
    }
    assert counts["after_filters"] == 11
    assert counts["exact_duplicates"] == 1
    assert counts["reference_failed"] == 1
    assert counts["decontam_lcb_match"] == 2
    assert counts["decontam_cluster"] == 1
    assert counts["final"] == 6
    assert counts["final_clusters"] == 4
    assert manifest["clusters"]["size_distribution"] == {"1": 2, "2": 2}
    assert manifest["config"]["max_tests"] == 6
    assert set(manifest["files"]) == {"questions.jsonl", "clusters.json", "decontamination.jsonl"}


def test_planted_lcb_problems_dropped_by_url_and_ngram_with_their_cluster(built):
    _, out = built
    ids = ids_by_text()
    decontam = {row["id"]: row for row in read_jsonl(out / "decontamination.jsonl")}
    assert [m["how"] for m in decontam[ids["url_task"]]["matches"]] == ["key"]
    assert decontam[ids["url_task"]]["matches"][0]["lcb"] == "1873_A"
    assert [m["how"] for m in decontam[ids["lamp"]]["matches"]] == ["ngram"]
    assert decontam[ids["lamp"]]["matches"][0]["lcb"] == "abc999_b"
    assert decontam[ids["url_mate"]]["reason"] == "cluster_of_lcb_match"
    assert decontam[ids["url_mate"]]["via"] == [ids["url_task"]]
    kept = {row["id"] for row in read_jsonl(out / "questions.jsonl")}
    assert not kept & {ids["url_task"], ids["url_mate"], ids["lamp"], ids["bad_ref"]}


def test_duplicate_pair_and_easy_hard_pair_are_clustered(built):
    manifest, out = built
    ids = ids_by_text()
    rows = {row["id"]: row for row in read_jsonl(out / "questions.jsonl")}
    assert rows[ids["dup_a"]]["cluster_id"] == rows[ids["dup_b"]]["cluster_id"]
    assert rows[ids["easy"]]["cluster_id"] == rows[ids["hard"]]["cluster_id"]
    assert rows[ids["double"]]["cluster_id"] not in (rows[ids["easy"]]["cluster_id"], rows[ids["dup_a"]]["cluster_id"])
    clusters = json.loads((out / "clusters.json").read_text())
    kinds = {(frozenset((e["a"], e["b"])), e["kind"]) for e in clusters["edges"]}
    assert (frozenset((ids["dup_a"], ids["dup_b"])), "sample_pair") in kinds
    assert (frozenset((ids["easy"], ids["hard"])), "cross_exec") in kinds
    edge = next(e for e in clusters["edges"] if e["kind"] == "cross_exec")
    assert edge["solver"] == ids["hard"]  # the hard problem's solution solves the easy one, not the other way round
    assert clusters["aliases"][ids["dup_a"]][0].startswith("deepcoder_taco:")
    assert manifest["clusters"]["cross_exec_candidates"] > 0
    easy_cluster = rows[ids["easy"]]["cluster_id"]
    assert sum(r["cluster_representative"] for r in rows.values() if r["cluster_id"] == easy_cluster) == 1


def test_question_rows_match_the_pool_schema(built):
    _, out = built
    for row in read_jsonl(out / "questions.jsonl"):
        extra = json.loads(row["extra"])
        assert extra["task_id"] == row["id"] == extra["id"]
        assert extra["cluster_id"] == row["cluster_id"]
        assert row["prompt"].startswith(row["statement"]) and row["prompt"].endswith(b.PROMPT_SUFFIX)
        assert 1 <= row["num_tests"] <= 6 and row["num_tests"] == len(extra["tests"])
        assert sum(not t["sample"] for t in extra["tests"]) >= 3
        assert row["num_sample_tests"] == sum(t["sample"] for t in extra["tests"])


def test_build_resumes_from_chunks(tmp_path):
    cfg = config(verify=False, cross_exec=False)
    partial = run_build(tmp_path, cfg, chunk_rows=4, limit=6)
    assert partial["sources"]["taco_verified"]["rows_read"] == 6
    assert not partial["sources"]["taco_verified"]["exhausted"]
    full = run_build(tmp_path, cfg, chunk_rows=4)
    assert full["sources"]["taco_verified"]["rows_read"] == 15
    assert full["sources"]["taco_verified"]["exhausted"]
    assert full["counts"]["rows_read"] == 17 and full["accounting_ok"]
    assert full["counts"]["after_filters"] == 11  # no row read twice


def test_cluster_share_check():
    cfg = b.BuildConfig(cluster_warn_share=0.1, cluster_fail_share=0.3)
    assert b._cluster_check({"a": 1, "b": 1}, 20, cfg)[0] == "ok"
    assert b._cluster_check({"a": 4, "b": 1}, 20, cfg)[0] == "warn"
    assert b._cluster_check({"a": 7, "b": 1}, 20, cfg)[0] == "fail"


# ---- adapters and helpers


def test_weak_and_special_judge_problems_dropped():
    cfg = b.BuildConfig(min_hidden_tests=3)
    weak = b.adapt_taco(taco_row(1, statement("Print the largest number.", *MAX_TESTS[0]), MAX_TESTS[:3], MAX_SOL))
    assert b.finalize(weak, cfg) == "weak_tests"
    text = statement("Print the answer; it is accepted if its absolute or relative error is at most 1e-6.", "1", "1.0")
    floats = b.adapt_taco(taco_row(2, text, [("1", "1.0"), ("2", "1.5"), ("3", "2.5"), ("4", "3.5")], "print(1)"))
    assert b.finalize(floats, cfg) == "special_judge"
    assert b.adapt_taco(taco_row(3, "f", [("1", "1")], "x", fn_name="f")) == "functional"


def test_ccplus_adapter():
    wcmp = '#include "testlib.h"\nint main(){ setName("compare sequences of tokens"); }'
    doubles = '#include "testlib.h"\nint main(){ setName("compare two sequences of doubles, max absolute or relative error"); }'
    row = {
        "source": "Codeforces",
        "id": "1059_D",
        "title": "Nature Reserve",
        "description": "d",
        "checker": wcmp,
        "true_positive_rate": 0.95,
        "true_negative_rate": 0.97,
        "test_cases": [{"input": "1\n", "output": "2\n"}],
        "correct_submissions": [{"code": "print(2)", "language": "py3"}, {"code": "int main(){}", "language": "cpp"}],
    }
    problem = b.adapt_ccplus(row, 0.9)
    assert problem.key == "codeforces/1059/D" and problem.solutions == ["print(2)"] and problem.has_checker
    assert problem.url == "https://codeforces.com/problemset/problem/1059/D"
    assert b.adapt_ccplus({**row, "checker": doubles}, 0.9) == "special_judge"
    assert b.adapt_ccplus({**row, "true_negative_rate": 0.5}, 0.9) == "unvalidated_tests"
    assert b.adapt_ccplus({**row, "true_positive_rate": None}, 0.9) == "unvalidated_tests"


def test_primeintellect_and_deepcoder_adapters():
    info = {"test_cases": [{"type": "stdin_stdout", "input": "1\n", "output": "1\n"}], "language": "javascript"}
    prompt = (
        "Solve the following coding problem using the programming language python:\n\nAdd.\n\n"
        "The input will be stdin and you should print your solution to stdout\n\n\nNow solve the problem and return the code."
    )
    row = {
        "source": "apps",
        "in_source_id": "0",
        "prompt": prompt,
        "gold_standard_solution": "\x60\x60\x60python\nprint(1)\n\x60\x60\x60",
        "verification_info": repr(info),
        "metadata": repr({"difficulty": "interview", "problem_url": "https://codeforces.com/problemset/problem/1259/D"}),
        "problem_id": "vfc_1",
    }
    assert b.adapt_primeintellect(row) == b.OTHER_LANGUAGE
    problem = b.adapt_primeintellect({**row, "verification_info": repr({**info, "language": "python"})})
    assert problem.statement == "Add." and problem.solutions == ["print(1)"]
    assert b.canonical_key(problem.url) == "codeforces/1259/D"
    deep = b.adapt_deepcoder({"problem": prompt, "tests": json.dumps(info["test_cases"]), "solutions": "[]"}, "x")
    assert deep.statement == "Add." and deep.tests == [{"input": "1\n", "output": "1\n"}]


def test_canonical_keys():
    assert b.canonical_key("https://codeforces.com/contest/1873/problem/a") == "codeforces/1873/A"
    assert b.canonical_key("http://codeforces.com/problemset/problem/1873/A") == "codeforces/1873/A"
    assert b.canonical_key("https://atcoder.jp/contests/abc387/tasks/abc387_B") == "atcoder/abc387_b"
    assert b.canonical_key("https://www.codechef.com/problems/invlis") == "codechef/INVLIS"
    assert b.lcb_key({"platform": "codeforces", "question_id": "1873_A"}) == "codeforces/1873/A"
    assert b.lcb_key({"platform": "atcoder", "question_id": "abc387_b"}) == "atcoder/abc387_b"
    assert b.normalise_title("A. Short Sort") == "short sort"


def test_sample_detection_ignores_numbers_in_the_text():
    text = b.norm_ws(statement("There are 5 boxes and 15 balls.", "4", "10"))
    assert b.is_sample({"input": "4\n", "output": "10\n"}, text)
    assert not b.is_sample({"input": "5\n", "output": "30\n"}, text)


def test_json_array_stream_resumes_by_offset(tmp_path):
    path = tmp_path / "rows.json"
    path.write_text(json.dumps([{"id": i, "s": "é" * i} for i in range(5)], indent=1))
    with open(path, "rb") as f:
        items = list(b.iter_json_array(f, read_bytes=7))
    assert [row["id"] for row, _ in items] == [0, 1, 2, 3, 4]
    resumed = list(b.iter_json_array_source(str(path), items[1][1]))
    assert [row["id"] for row, _ in resumed] == [2, 3, 4]


def test_runner_limits_and_empty_environment():
    cfg = b.BuildConfig(timeout_s=1.0, memory_bytes=256 * 2**20, max_output_bytes=2**16)
    one = [{"input": "", "output": "0"}]
    # Python's locale coercion (PEP 538) sets LC_CTYPE in an empty environment; nothing else may be there.
    assert b.run_tests("import os\nprint(len(set(os.environ) - {'LC_CTYPE'}))", one, cfg)
    assert b.run_tests("import os\nprint(len(os.listdir('.')) - 3)", one, cfg)  # solution, input and output files only
    assert not b.run_tests("while True:\n    pass", one, cfg)
    assert not b.run_tests("x = bytearray(2**30)\nprint(0)", one, cfg)
    assert not b.run_tests("while True:\n    print('y' * 1000)", one, cfg)
    assert not b.run_tests("print(1)", one, cfg)
    assert not b.run_tests("import sys\nsys.exit(3)", one, cfg)


def test_ngram_boilerplate_shared_by_many_source_problems_is_not_a_match(tmp_path):
    boiler = "The first line contains a single integer t the number of test cases in the input data"
    lcb = [{"question_id": "x1", "title": "", "key": None, "statement": boiler + ". " + LAMP_TEXT}]
    lcb += [{"question_id": f"y{i}", "title": "", "key": None, "statement": f"Story number {i} about trains."} for i in range(3)]
    directory = tmp_path / "normalized" / "taco_verified"
    directory.mkdir(parents=True)
    texts = [f"Unique legend {i} about apples and pears. " + boiler for i in range(4)] + [LAMP_TEXT]
    test = {"input": "1 2", "output": "3", "sample": False}
    records = [
        {
            "id": f"q{i}",
            "source": "taco_verified",
            "source_id": str(i),
            "title": None,
            "url": None,
            "key": None,
            "statement": text,
            "tests": [test],
            "solutions": ["print(3)"],
            "meta": {},
        }
        for i, text in enumerate(texts)
    ]
    (directory / "chunk-00000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (directory / "chunk-00000.done.json").write_text("{}")
    metas, _ = b.load_metas(tmp_path, ["taco_verified"], b.BuildConfig())
    matches = b.lcb_matches(metas, lcb, b.BuildConfig(), {qid: qid for qid in metas})
    assert set(matches) == {"q4"} and matches["q4"][0]["lcb"] == "x1"


def test_lcb_row_drops_private_tests():
    line = json.dumps(
        {"question_id": "a", "question_content": "c", "public_test_cases": "[]", "private_test_cases": "zz", "metadata": "{}"}
    ).encode()
    assert b._lcb_row(line) == {"question_id": "a", "question_content": "c", "public_test_cases": "[]"}
    assert b._lcb_row(json.dumps({"private_test_cases": "zz", "question_id": "b"}).encode()) == {"question_id": "b"}


def test_the_cross_exec_cache_is_keyed_by_the_code_and_the_tests_it_ran(built):
    """A reused --work never replays a result for other code or other tests: each key carries both digests."""
    _, out = built
    (cache,) = (out.parent / "work").glob("cross_exec-*.jsonl")
    keys = [json.loads(line)["key"] for line in cache.read_text().splitlines()]
    assert keys
    for key in keys:
        pair, code_digest, tests_digest = key.split(":")
        assert ">" in pair and len(code_digest) == len(tests_digest) == 16


def test_the_reference_budget_holds_when_the_merged_tests_are_the_only_tests():
    """A reference slower than reference_budget_s on a problem's only tests is not kept (the grader's limit needs a
    margin under load); with the problem's own tests to fall back on, those are tried without the budget."""
    cfg = b.BuildConfig(grader_verify=False, reference_budget_s=0.0, timeout_s=2.0)
    tests = [{"input": "2\n", "output": "4\n"}]
    rec = {"tests": tests, "solutions": ["print(2 * int(input()))"]}
    assert b._verify_record(rec, cfg) is None
    assert b._verify_record({**rec, "fallback_tests": tests}, cfg)["tests"] == "own"
    assert b._verify_record(rec, dataclasses.replace(cfg, reference_budget_s=60.0))["tests"] == "merged"


def test_parquet_reads_carry_the_token_and_resume_after_a_rate_limit(monkeypatch):
    import fsspec
    from aiohttp.client_exceptions import ClientResponseError

    opened = []
    monkeypatch.setattr(fsspec, "open", lambda url, mode, **kwargs: opened.append((url, kwargs)))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    b._hf_fsspec_open(f"{b.HF}/datasets/x/resolve/main/a.parquet", 1 << 20)
    b._hf_fsspec_open("/local/a.parquet", 1 << 20)
    assert opened[0][1]["headers"] == {"Authorization": "Bearer hf_test"} and "headers" not in opened[1][1]

    calls = []

    def once(urls, columns, cursor, batch_rows, prune):
        calls.append(cursor)
        start = (cursor or {}).get("row", 0)
        for row in range(start + 1, 4):
            if row == 2 and len(calls) == 1:
                raise ClientResponseError(None, (), status=429)
            yield {"n": row}, {"file": 0, "row": row}

    monkeypatch.setattr(b, "_iter_parquet_rows_once", once)
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    assert [r["n"] for r, _ in b.iter_parquet_rows(["u"], ("n",), None)] == [1, 2, 3]
    assert calls == [None, {"file": 0, "row": 1}]  # resumed after the last row given
