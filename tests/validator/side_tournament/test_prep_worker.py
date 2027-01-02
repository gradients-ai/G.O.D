"""prep_worker: one stage answers file cleaned outside the runner, streamed, as a `python -m` worker (never graded)."""

import json
import os
import resource
import subprocess
import sys

import pytest

from validator.side_tournament import clean
from validator.side_tournament import prep_worker


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _write(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return str(path)


@pytest.mark.parametrize("read_bytes", [1, 3, 7, 64, 1 << 20])
def test_the_streamed_list_reads_as_json_loads(tmp_path, read_bytes):
    items = [
        {"id": "a", "completion": "x" * 500},  # longer than every small read
        {"id": "b", "completion": 'quote " and \\\\ and \\u00e9 é \U0001f600'},
        12345,
        -1.5e8,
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


def test_clean_file_matches_clean_answers_and_keeps_the_miners_own_scores(tmp_path):
    answers = [
        {"id": "t1", "completion": "4"},
        {"id": "t1", "completion": "5", "score": 1.0},  # the miner's own score, kept as sent
        {"id": "t1", "completion": "6", "score": -37},  # any finite number up to 1e9
        {"id": "t1", "completion": "7", "score": 1e9},
        {"id": "t1", "completion": "7", "score": 1e300},  # over 1e9: bad row
        {"id": "t1", "completion": "8", "score": "high"},  # not a number: bad row
        {"id": "t1", "completion": "9", "score": True},  # a bool is not a number here
        {"id": "t1", "completion": "0", "score": None},
        {"id": "p1", "completion": "4"},  # pool question
        {"id": "nope", "completion": "4"},  # unknown id
        {"id": "t2", "completion": "A" * 300},  # blob
        {"id": "t2", "completion": "y​"},  # zero-width stripped
        "not a row",
        {"id": "t3", "completion": "no extra for t3", "extra": "dropped"},
    ] * 3
    raw = _write(tmp_path / "raw.json", json.dumps(answers))

    out, reports = prep_worker.clean_file(raw, {"t1", "t2", "t3"}, {"p1"}, piece_rows=5)

    expected, expected_clean = clean.clean_answers(answers, {"t1", "t2", "t3"}, {"p1"})
    with open(out, encoding="utf-8") as handle:
        written = json.load(handle)
    assert written == expected and reports.clean == expected_clean
    assert [row.get("score") for row in written[:5]] == [None, 1.0, -37, 1e9, None]
    assert "score" not in written[0] and written[3] == {"id": "t1", "completion": "7", "score": 1e9}
    assert expected_clean.dropped_invalid_schema == 5 * 3
    assert out == raw + ".cleaned.json"
    assert sorted(os.listdir(tmp_path)) == ["raw.json", "raw.json.cleaned.json"]  # no partial file left


@pytest.mark.parametrize(
    "score",
    ["1" * 4300, "1" * 11, "-1000000001", "1e10", "NaN", "Infinity", "-Infinity", "1.0" + "0" * 30, "true", '"1"'],
)
def test_a_score_that_could_carry_data_makes_a_bad_row(tmp_path, score):
    text = '[{"id": "t1", "completion": "a", "score": %s}, {"id": "t1", "completion": "b", "score": -1e9}]' % score
    raw = _write(tmp_path / "raw.json", text)
    out, reports = prep_worker.clean_file(raw, {"t1"}, set())
    with open(out, encoding="utf-8") as handle:
        written = handle.read()
    assert json.loads(written) == [{"id": "t1", "completion": "b", "score": -1e9}]  # strict JSON, the bad row dropped
    assert reports.clean.dropped_invalid_schema == 1
    assert clean.clean_answers(clean.parse_answers(text.encode()), {"t1"}, set())[1].dropped_invalid_schema == 1


def test_a_score_of_32_characters_up_to_1e9_is_kept():
    text = '[{"id": "t1", "completion": "a", "score": 0.%s}, {"id": "t1", "completion": "b", "score": 1000000000}]' % ("1" * 30)
    cleaned, report = clean.clean_answers(clean.parse_answers(text.encode()), {"t1"}, set())
    assert [row["score"] for row in cleaned] == [pytest.approx(0.1111111111111111), 1000000000]
    assert report.dropped_invalid_schema == 0


def test_a_file_over_the_row_cap_is_a_format_error(tmp_path):
    raw = _write(tmp_path / "raw.json", json.dumps([{"id": "t", "completion": "a"}] * 6))
    assert prep_worker.clean_file(raw, {"t"}, set(), max_rows=6)[1].clean.cleaned == 6
    with pytest.raises(clean.AnswersFormatError, match="over the cap of 5 rows per stage"):
        prep_worker.clean_file(raw, {"t"}, set(), max_rows=5, piece_rows=2)


def test_cleaning_stops_at_the_deadline_and_writes_nothing(tmp_path):
    import time

    raw = _write(tmp_path / "raw.json", json.dumps([{"id": "t", "completion": "a"}] * 50))
    with pytest.raises(clean.AnswersTooSlow, match="time budget"):
        prep_worker.clean_file(raw, {"t"}, set(), piece_rows=5, deadline=time.monotonic() - 1)
    assert sorted(os.listdir(tmp_path)) == ["raw.json"]


def _run_worker(tmp_path, raw, train, pool, env=None):
    train_path = _write(tmp_path / "train.txt", "\n".join(sorted(train)) + "\n")
    pool_path = _write(tmp_path / "pool.txt", "\n".join(sorted(pool)) + "\n")
    command = [sys.executable, "-m", "validator.side_tournament.prep_worker", "--raw", raw]
    command += ["--known-ids", train_path, "--pool-ids", pool_path]
    done = subprocess.run(command, capture_output=True, text=True, cwd=REPO_ROOT, env=env, timeout=170)
    return done.returncode, json.loads(done.stdout.strip().splitlines()[-1]), done.stderr


def test_the_worker_round_trips_a_10k_row_file(tmp_path):
    """10k rows through `python -m ... prep_worker`: cleaned, in the file's order, the miner's scores kept."""
    n_questions, n_rows = 500, 10_000
    train = {f"q{i}" for i in range(n_questions)}
    raw = str(tmp_path / "raw.json")
    with open(raw, "w", encoding="utf-8") as handle:  # written row by row, as the worker reads it
        handle.write("[")
        for i in range(n_rows):
            row = {"id": "p0" if i % 100 == 99 else f"q{i % n_questions}", "completion": f"Row {i}: the river runs on."}
            if i % 4 == 0:
                row["score"] = i / 7
            handle.write(("," if i else "") + json.dumps(row))
        handle.write("]")

    code, result, stderr = _run_worker(tmp_path, raw, train, {"p0"})
    peak_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss

    assert code == 0, stderr[-2000:]
    dropped_pool = n_rows // 100
    kept = n_rows - dropped_pool
    assert result == {"cleaned_path": result["cleaned_path"], "clean": result["clean"]}
    assert result["clean"]["rows_submitted"] == n_rows and result["clean"]["dropped_pool"] == dropped_pool
    assert result["clean"]["cleaned"] == kept
    with open(result["cleaned_path"], encoding="utf-8") as handle:
        rows = json.load(handle)
    assert len(rows) == kept
    assert rows[0] == {"id": "q0", "completion": "Row 0: the river runs on.", "score": 0.0}
    assert rows[1] == {"id": "q1", "completion": "Row 1: the river runs on."}
    assert peak_kb < 1_000_000  # the worker stays small (ru_maxrss in KiB)


def test_the_worker_exit_codes_say_reject_or_retry(tmp_path):
    bad = _write(tmp_path / "bad.json", '{"id": "q"}')
    code, result, _ = _run_worker(tmp_path, bad, {"q"}, set())
    assert (code, result["error"]) == (prep_worker.EXIT_FORMAT, "format")
    code, result, _ = _run_worker(tmp_path, str(tmp_path / "missing.json"), {"q"}, set())
    assert (code, result["error"]) == (prep_worker.EXIT_FAILED, "failed")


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
    cleaned = []
    real = clean.clean_answers
    monkeypatch.setattr(clean, "clean_answers", lambda rows, *a: cleaned.extend(rows) or real(rows, *a))
    with pytest.raises(clean.AnswersFormatError, match="characters of JSON text per row"):
        prep_worker.clean_file(path, {"t"}, set())
    assert all(len(row["completion"]) < CAP for row in cleaned)
    assert sorted(os.listdir(tmp_path)) == ["huge.json"]  # nothing written


def test_the_row_cap_is_the_documented_one():
    assert CAP == 1_000_000
    doc = open(os.path.join(REPO_ROOT, "docs/miner_cascade.md"), encoding="utf-8").read()
    assert "1,000,000 characters of JSON text per row" in doc
