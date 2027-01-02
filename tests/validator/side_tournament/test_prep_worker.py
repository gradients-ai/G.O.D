"""prep_worker: one stage answers file cleaned and graded outside the runner, streamed, as a `python -m` worker."""

import json
import os
import resource
import subprocess
import sys

import pytest

from validator.evaluation import constants as vcst
from validator.side_tournament import clean
from validator.side_tournament import grade
from validator.side_tournament import prep_worker


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _stub(completions, extra_data=None):
    return [1.0 if c == e["answer"] else 0.0 for c, e in zip(completions, extra_data)]


def _write(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return str(path)


def _write_extras(path, extras: dict):
    with open(path, "w", encoding="utf-8") as handle:
        for question_id, extra in extras.items():
            handle.write(json.dumps({"id": question_id, "extra": extra}) + "\n")
    return str(path)


@pytest.mark.parametrize("read_bytes", [1, 3, 7, 64, 1 << 20])
def test_the_streamed_list_reads_as_json_loads(tmp_path, read_bytes):
    items = [
        {"id": "a", "completion": "x" * 500},  # longer than every small read
        {"id": "b", "completion": 'quote " and \\\\ and \\u00e9 é \U0001f600'},
        12345,
        -1.5e10,
        "s",
        [1, [2, {"k": None}]],
        True,
        None,
    ]
    text = " \n[ " + " ,\n".join(json.dumps(item, ensure_ascii=False) for item in items) + " ]\n "
    path = _write(tmp_path / "a.json", text)
    assert list(prep_worker.iter_json_list(path, read_bytes=read_bytes)) == json.loads(text)
    assert list(prep_worker.iter_json_list(_write(tmp_path / "e.json", " [ ] "), read_bytes=read_bytes)) == []


@pytest.mark.parametrize(
    "text",
    ['{"id": "a"}', "[1, 2", "[1 2]", "[1,]", "[1] [2]", "", "[", "[1,", "not json", '["unterminated]'],
)
def test_a_file_that_is_not_a_json_list_is_a_format_error(tmp_path, text):
    path = _write(tmp_path / "bad.json", text)
    with pytest.raises(clean.AnswersFormatError):
        list(prep_worker.iter_json_list(path, read_bytes=2))
    with pytest.raises(clean.AnswersFormatError):
        clean.parse_answers(text.encode())  # the same files parse_answers refuses


def test_over_the_cap_and_not_utf8_are_format_errors(tmp_path):
    with pytest.raises(clean.AnswersFormatError, match="over the cap"):
        list(prep_worker.iter_json_list(_write(tmp_path / "big.json", "[1, 2, 3]"), max_bytes=4))
    path = tmp_path / "latin.json"
    path.write_bytes(b'["\xff"]')
    with pytest.raises(clean.AnswersFormatError, match="UTF-8"):
        list(prep_worker.iter_json_list(str(path)))


def test_clean_and_grade_matches_clean_then_grade_rows(tmp_path):
    answers = [
        {"id": "t1", "completion": "4"},
        {"id": "t1", "completion": "5", "score": 1.0},
        {"id": "p1", "completion": "4"},  # pool question
        {"id": "nope", "completion": "4"},  # unknown id
        {"id": "t2", "completion": "A" * 300},  # blob
        {"id": "t2", "completion": "y​"},  # zero-width stripped, then right
        "not a row",
        {"id": "t3", "completion": "no extra for t3"},
    ] * 3
    extras = {"t1": {"answer": "4"}, "t2": {"answer": "y"}, "p1": {"answer": "4"}}
    raw = _write(tmp_path / "raw.json", json.dumps(answers))

    out, reports = prep_worker.clean_and_grade(
        raw, {"t1", "t2", "t3"}, {"p1"}, "maths", _write_extras(tmp_path / "extras.jsonl", extras), grader=_stub, piece_rows=5
    )

    expected, expected_clean = clean.clean_answers(answers, {"t1", "t2", "t3"}, {"p1"})
    expected_grade = grade.grade_rows("maths", expected, extras, grader=_stub)
    with open(out, encoding="utf-8") as handle:
        assert json.load(handle) == expected
    assert reports.clean == expected_clean and reports.grade == expected_grade
    assert out == raw + ".cleaned.json"
    assert sorted(os.listdir(tmp_path)) == ["extras.jsonl", "raw.json", "raw.json.cleaned.json"]  # no spool left


def test_a_grading_failure_writes_nothing(tmp_path):
    raw = _write(tmp_path / "raw.json", json.dumps([{"id": "t", "completion": "a"}]))
    extras = _write_extras(tmp_path / "extras.jsonl", {"t": {"answer": "a"}})

    def broken(completions, extra_data=None):
        raise grade.GraderFailed("child died")

    with pytest.raises(grade.GraderFailed):
        prep_worker.clean_and_grade(raw, {"t"}, set(), "if", extras, grader=broken)
    assert sorted(os.listdir(tmp_path)) == ["extras.jsonl", "raw.json"]


def test_a_file_over_the_row_cap_is_a_format_error(tmp_path):
    raw = _write(tmp_path / "raw.json", json.dumps([{"id": "t", "completion": "a"}] * 6))
    extras = _write_extras(tmp_path / "extras.jsonl", {"t": {"answer": "a"}})
    assert prep_worker.clean_and_grade(raw, {"t"}, set(), "if", extras, grader=_stub, max_rows=6)[1].clean.cleaned == 6
    with pytest.raises(clean.AnswersFormatError, match="over the cap of 5 rows per stage"):
        prep_worker.clean_and_grade(raw, {"t"}, set(), "if", extras, grader=_stub, max_rows=5, piece_rows=2)


def test_grading_stops_at_the_deadline_while_1_pass_rows(tmp_path):
    """Rows that burn their whole time limit stop at the file's deadline: AnswersTooSlow (the driver rejects the file)."""
    import time

    rows = [{"id": "t", "completion": "```\nwhile 1: pass\n```"}] * 50
    raw = _write(tmp_path / "raw.json", json.dumps(rows))
    extras = _write_extras(tmp_path / "extras.jsonl", {"t": {"answer": "x"}})
    calls = []

    def spinning(completions, extra_data=None):
        calls.append(len(completions))
        time.sleep(0.05)  # each batch runs to its time limit
        return [0.0] * len(completions)

    start = time.monotonic()
    with pytest.raises(clean.AnswersTooSlow, match="time budget"):
        prep_worker.clean_and_grade(
            raw, {"t"}, set(), "if", extras, grader=spinning, piece_rows=5, deadline=time.monotonic() + 0.1
        )
    assert time.monotonic() - start < 1.0 and 1 <= len(calls) < 10
    assert sorted(os.listdir(tmp_path)) == ["extras.jsonl", "raw.json"]  # nothing written


def _run_worker(tmp_path, raw, stage, train, pool, extras, env=None):
    train_path = _write(tmp_path / "train.txt", "\n".join(sorted(train)) + "\n")
    pool_path = _write(tmp_path / "pool.txt", "\n".join(sorted(pool)) + "\n")
    command = [sys.executable, "-m", "validator.side_tournament.prep_worker", "--raw", raw, "--stage", stage]
    command += ["--train-ids", train_path, "--pool-ids", pool_path, "--extras", extras]
    done = subprocess.run(command, capture_output=True, text=True, cwd=REPO_ROOT, env=env, timeout=170)
    return done.returncode, json.loads(done.stdout.strip().splitlines()[-1]), done.stderr


def test_the_worker_round_trips_a_10k_row_file(tmp_path):
    """10k IF rows through `python -m ... prep_worker`, graded by the real IF reward in the worker's grading child."""
    n_questions, n_rows = 500, 10_000
    extras = {
        f"q{i}": {"id": f"q{i}", "instruction_ids": ["keywords:existence"], "kwargs": [{"keywords": ["river"]}], "content": False}
        for i in range(n_questions)
    }
    extras_path = _write_extras(tmp_path / "extras.jsonl", {**extras, "p0": extras["q0"]})
    raw = str(tmp_path / "raw.json")
    with open(raw, "w", encoding="utf-8") as handle:  # written row by row, as the worker reads it
        handle.write("[")
        for i in range(n_rows):
            word = "river" if i % 4 == 0 else "stream"
            row = {"id": "p0" if i % 100 == 99 else f"q{i % n_questions}", "completion": f"Row {i}: the {word} runs on."}
            handle.write(("," if i else "") + json.dumps(row))
        handle.write("]")

    code, result, stderr = _run_worker(tmp_path, raw, "if", set(extras), {"p0"}, extras_path)
    peak_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss

    assert code == 0, stderr[-2000:]
    dropped_pool = n_rows // 100
    kept = n_rows - dropped_pool
    assert result["clean"]["rows_submitted"] == n_rows and result["clean"]["dropped_pool"] == dropped_pool
    assert result["clean"]["cleaned"] == kept == result["grade"]["rows_scored"]
    rivers = sum(1 for i in range(n_rows) if i % 4 == 0 and i % 100 != 99)
    assert result["grade"]["rows_correct"] == rivers
    with open(result["cleaned_path"], encoding="utf-8") as handle:
        rows = json.load(handle)
    assert len(rows) == kept and all(row["score"] == (1.0 if "river" in row["completion"] else 0.0) for row in rows)
    assert rows[0] == {"id": "q0", "completion": "Row 0: the river runs on.", "score": 1.0}
    assert peak_kb < 1_000_000  # the worker and its grading child stay small (ru_maxrss in KiB)
    print(f"prep_worker 10k rows: peak child RSS {peak_kb / 1024:.0f} MiB")


def test_the_worker_exit_codes_say_reject_or_retry(tmp_path):
    extras = _write_extras(tmp_path / "extras.jsonl", {"q": {"tests": []}})
    bad = _write(tmp_path / "bad.json", '{"id": "q"}')
    code, result, _ = _run_worker(tmp_path, bad, "code", {"q"}, set(), extras)
    assert (code, result["error"]) == (prep_worker.EXIT_FORMAT, "format")

    good = _write(tmp_path / "good.json", json.dumps([{"id": "q", "completion": "```python\nprint(1)\n```"}]))
    env = {key: value for key, value in os.environ.items() if key != vcst.CODE_GRADER_BACKEND_ENV}
    code, result, _ = _run_worker(tmp_path, good, "code", {"q"}, set(), extras, env=env)
    assert (code, result["error"]) == (prep_worker.EXIT_GRADER_UNAVAILABLE, "grader_unavailable")
    assert not os.path.exists(good + ".cleaned.json")


CAP = clean.MAX_ANSWERS_ROW_CHARS


def _huge_row_file(tmp_path, over: int = 1000, rows_after: int = 3):
    """A JSON list with one small row, a row of CAP + over characters of distinct words, and small rows after it."""
    words = " ".join(f"w{i}" for i in range(CAP // 6))[: CAP + over]
    rows = [{"id": "t", "completion": "a"}, {"id": "t", "completion": words}] + [{"id": "t", "completion": "b"}] * rows_after
    return _write(tmp_path / "huge.json", json.dumps(rows)), len(json.dumps(rows[1]))


@pytest.mark.parametrize("read_bytes", [1 << 20, 4096])
def test_a_row_over_the_row_cap_is_a_format_error_while_it_is_read(tmp_path, read_bytes):
    path, size = _huge_row_file(tmp_path)
    assert size > CAP
    seen = []
    with pytest.raises(clean.AnswersFormatError, match=f"over the cap of {CAP} characters of JSON text per row"):
        for item in prep_worker.iter_json_list(path, read_bytes=read_bytes):
            seen.append(item)
    assert seen == [{"id": "t", "completion": "a"}]  # the huge row never reaches the caller


def test_a_row_at_the_row_cap_is_read(tmp_path):
    row = {"id": "t", "completion": ""}
    row["completion"] = "x" * (CAP - len(json.dumps(row)))
    assert len(json.dumps(row)) == CAP
    path = _write(tmp_path / "at.json", json.dumps([row, {"id": "u", "completion": "y"}]))
    assert [item["id"] for item in prep_worker.iter_json_list(path, read_bytes=4096)] == ["t", "u"]


def test_a_huge_row_never_reaches_the_clean_and_the_file_is_rejected(tmp_path, monkeypatch):
    path, _ = _huge_row_file(tmp_path)
    extras = _write_extras(tmp_path / "extras.jsonl", {"t": {"answer": "a"}})
    cleaned = []
    real = clean.clean_answers
    monkeypatch.setattr(clean, "clean_answers", lambda rows, *a: cleaned.extend(rows) or real(rows, *a))
    with pytest.raises(clean.AnswersFormatError, match="characters of JSON text per row"):
        prep_worker.clean_and_grade(path, {"t"}, set(), "if", extras, grader=_stub)
    assert all(len(row["completion"]) < CAP for row in cleaned)
    assert sorted(os.listdir(tmp_path)) == ["extras.jsonl", "huge.json"]  # nothing written


def test_the_row_cap_is_the_documented_one():
    assert CAP == 1_000_000
    doc = open(os.path.join(REPO_ROOT, "docs/miner_cascade.md"), encoding="utf-8").read()
    assert "1,000,000 characters of JSON text per row" in doc


def test_a_code_file_is_graded_in_turn_over_its_ids_across_pieces(tmp_path, monkeypatch):
    """Review M3: a file that opens with many rows of one slow question still gets its other questions graded within its
    grading time; the rows left keep no score, the file keeps its order and is not rejected."""
    from tests.validator.side_tournament.test_grade import HeldRunner
    from validator.evaluation import code_grader

    runner = HeldRunner(1000.0)
    monkeypatch.setattr(code_grader, "code_grading_runner", lambda: runner)
    monkeypatch.setattr(grade, "CODE_FILE_GRADE_BUDGET_S", 500.0)  # one job
    rows = [{"id": "slow", "completion": f"correct {i}"} for i in range(30)] + [{"id": "q", "completion": "correct q"}]
    raw = _write(tmp_path / "raw.json", json.dumps(rows))
    extras = {"slow": {"tests": [{"input": "", "output": "1"}]}, "q": {"tests": []}}
    out, reports = prep_worker.clean_and_grade(raw, {"slow", "q"}, set(), "code", extras, piece_rows=5)
    with open(out, encoding="utf-8") as handle:
        written = json.load(handle)
    assert [row["completion"] for row in written] == [row["completion"] for row in rows]  # the file's order
    assert written[-1]["score"] == 1.0  # q is in the first piece graded, though it is the file's last row
    assert len(runner.jobs) == 1 and reports.grade.rows_scored == 5 and reports.grade.rows_not_graded == 26
    assert [i for i, row in enumerate(written) if "score" in row] == [0, 1, 2, 3, 30]
