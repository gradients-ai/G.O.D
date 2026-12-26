import json

import pytest

from validator.side_tournament import clean


def test_parse_cap_and_schema():
    assert clean.parse_answers(b'[{"id": "a", "completion": "x"}]') == [{"id": "a", "completion": "x"}]
    with pytest.raises(clean.AnswersFormatError):
        clean.parse_answers(b"x" * 11, max_bytes=10)
    with pytest.raises(clean.AnswersFormatError):
        clean.parse_answers(b'{"id": 1}')
    with pytest.raises(clean.AnswersFormatError):
        clean.parse_answers(b"not json")
    assert clean.MAX_ANSWERS_BYTES == 500 * 1024 * 1024
    assert clean.parse_answers(json.dumps([]).encode(), max_bytes=2) == []


def test_each_drop_reason():
    rows = [
        {"id": "ok", "completion": "fine"},
        {"id": "ok", "completion": "second"},  # second row of the same id: kept
        {"id": "ok2"},  # schema
        "junk",  # schema
        {"id": 5, "completion": "x"},  # schema
        {"id": "nope", "completion": "x"},  # unknown
        {"id": "pool1", "completion": "x"},  # pool
        {"id": "b64", "completion": "see " + "A" * clean.BASE64_BLOB_MIN_CHARS},
        {"id": "hex", "completion": "ab12" * (clean.HEX_BLOB_MIN_CHARS // 4)},
    ]
    valid = {"ok", "ok2", "b64", "hex", "pool1"}
    out, rep = clean.clean_answers(rows, valid, {"pool1"})
    assert out == [{"id": "ok", "completion": "fine"}, {"id": "ok", "completion": "second"}]
    assert (rep.rows_submitted, rep.dropped_invalid_schema, rep.dropped_unknown_id) == (9, 3, 1)
    assert (rep.dropped_pool, rep.dropped_blob, rep.cleaned) == (1, 2, 2)


def test_short_runs_kept():
    out, rep = clean.clean_answers([{"id": "a", "completion": "A" * 199 + " " + "B" * 199}], {"a"}, set())
    assert rep.cleaned == 1 and len(out) == 1


def test_zero_width_and_control_stripped():
    text = "he​l‍lo﻿\x00\x07 a\nb\tc"
    assert clean.strip_hidden_chars(text) == "hello a\nb\tc"
    out, _ = clean.clean_answers([{"id": "a", "completion": text}], {"a"}, set())
    assert out[0]["completion"] == "hello a\nb\tc"


def test_blob_hidden_by_zero_width_is_still_caught():
    sneaky = "​".join("A" * 250)
    _, rep = clean.clean_answers([{"id": "a", "completion": sneaky}], {"a"}, set())
    assert rep.dropped_blob == 1


def test_filter_train_rows():
    rows = [
        {"extra": {"task_id": "q1", "answer": "x"}},
        {"extra": {"task_id": "q2", "answer": "y"}},
        {"extra": {"answer": "z"}},
        {},
    ]
    kept = clean.filter_train_rows(rows, {"q1"})
    assert kept == rows[1:]
