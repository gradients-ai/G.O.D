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
    assert clean.MAX_ANSWERS_BYTES == 1024 * 1024 * 1024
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


def test_base64_cut_into_pieces_is_a_blob():
    """W1-b case 6: a blob cut into pieces under BASE64_BLOB_MIN_CHARS, joined by quotes, + or newlines, is still one."""
    import base64

    b64 = base64.b64encode(bytes(range(256)) * 2).decode()
    for sep in ('"\n    "', '" + "', "\n", '", "'):
        pieces = sep.join(b64[k : k + 150] for k in range(0, len(b64), 150))
        assert clean.has_blob(f'data = ("{pieces}")'), sep
    for sep in ('"\n    "', "\n"):
        assert clean.has_blob(sep.join(b64[k : k + 20] for k in range(0, 400, 20)))


def test_honest_text_in_pieces_is_not_a_blob():
    words = "the quick brown fox jumps over the lazy dog " * 40
    code = "\n".join(f"compute_value_{k} = helper_function_number_{k}(array_of_values)" for k in range(40))
    digits = ", ".join(str(10**17 + k) for k in range(40))
    identifiers = " ".join(["averyverylongidentifiername"] * 20)
    for text in (words, code, digits, identifiers):
        assert not clean.has_blob(text)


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


def test_strip_hidden_chars_matches_the_per_character_rule():
    import random
    import unicodedata

    def reference(text):
        return "".join(
            ch
            for ch in text
            if ch in ("\n", "\t") or (ch not in clean._ZERO_WIDTH and unicodedata.category(ch) not in ("Cc", "Cf"))
        )

    rng = random.Random(7)
    samples = ["plain ascii\ttext\nline", "a​b­c\x00d\x7fe⁠f﻿g", "\U000e0001tag\U000e007f", ""]
    samples += ["".join(chr(rng.randrange(0x110000)) for _ in range(400)).encode("utf-8", "replace").decode() for _ in range(20)]
    for text in samples:
        assert clean.strip_hidden_chars(text) == reference(text)


@pytest.mark.parametrize(
    "value, ok",
    [(0, True), (-1e9, True), (10**9, True), (0.5, True), (10**9 + 1, False), (1e300, False), (float("nan"), False),
     (float("inf"), False), (True, False), ("1", False), (None, False), (10**4000, False)],
)  # fmt: skip
def test_a_score_is_a_finite_number_up_to_1e9(value, ok):
    assert clean.valid_score(value) is ok
