"""LiveCodeBench is graded on its hidden tests (review H1): the sample tests are in the prompt, so a program that only
prints the samples' outputs must score 0; the hidden tests' compressed pickle form is read without running anything."""

import base64
import json
import os
import pickle
import zlib

import pytest

from ops.tools.benchmarks import lcb


SAMPLES = [{"testtype": "stdin", "input": "3\n", "output": "6\n"}, {"testtype": "stdin", "input": "5\n", "output": "10\n"}]
HIDDEN = [{"testtype": "stdin", "input": "11\n", "output": "22\n"}, {"testtype": "stdin", "input": "40\n", "output": "80\n"}]
FENCE = "`" * 3


def packed(value) -> str:
    """LiveCodeBench's newer form: base64 of zlib of a pickle of the JSON text."""
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(value)))).decode("ascii")


def row(private) -> dict:
    return {
        "question_id": "q1",
        "contest_date": "2025-06-01T00:00:00",
        "question_content": "Double n. Sample: 3 -> 6, 5 -> 10.",
        "public_test_cases": json.dumps(SAMPLES),
        "private_test_cases": private,
    }


def block(code: str) -> str:
    return f"{FENCE}python\n{code}\n{FENCE}"


SAMPLE_PRINTER = "n = input().strip()\nprint({'3': 6, '5': 10}.get(n, 0))"
DOUBLER = "print(int(input()) * 2)"


@pytest.mark.parametrize("private", [json.dumps(HIDDEN), packed(HIDDEN)], ids=["json", "base64-zlib-pickle"])
def test_items_are_graded_on_the_hidden_tests_with_the_samples_alongside(private):
    item = lcb.item_of(row(private), "2025-01-01")
    assert item is not None
    assert item.data["tests"] == [{"input": t["input"], "output": t["output"]} for t in HIDDEN + SAMPLES]
    assert lcb.score_completion(block(DOUBLER), item.data["tests"]) == 1.0


def test_a_program_printing_the_sample_outputs_scores_zero():  # R10's LCB canary
    item = lcb.item_of(row(packed(HIDDEN)), "2025-01-01")
    samples_only = [{"input": t["input"], "output": t["output"]} for t in SAMPLES]
    assert lcb.score_completion(block(SAMPLE_PRINTER), samples_only) == 1.0  # what grading on the samples gave
    assert lcb.score_completion(block(SAMPLE_PRINTER), item.data["tests"]) == 0.0


@pytest.mark.parametrize("private", ["", json.dumps([]), json.dumps([{"testtype": "functional", "input": "", "output": "1"}])])
def test_an_item_without_a_hidden_stdin_test_is_dropped(private):
    assert lcb.item_of(row(private), "2025-01-01") is None


class _Evil:
    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


def test_a_pickle_with_a_global_is_refused_and_nothing_runs(tmp_path):
    marker = tmp_path / "ran"
    evil = base64.b64encode(zlib.compress(pickle.dumps(_Evil(str(marker))))).decode("ascii")
    with pytest.raises(lcb.PrivateTestsError):
        lcb.decode_private_tests(evil)
    assert lcb.item_of(row(evil), "2025-01-01") is None
    assert not marker.exists()


def test_hidden_tests_past_the_size_cap_are_refused(monkeypatch):
    monkeypatch.setattr(lcb, "MAX_PRIVATE_TESTS_BYTES", 1000)
    big = [{"testtype": "stdin", "input": "1\n" * 5000, "output": "2\n"}]
    with pytest.raises(lcb.PrivateTestsError, match="over 1000 bytes"):
        lcb.decode_private_tests(packed(big))
    assert lcb.item_of(row(packed(big)), "2025-01-01") is None


@pytest.mark.parametrize("junk", ["not base64 !!", base64.b64encode(b"not zlib").decode(), packed({"not": "a list"})])
def test_unreadable_hidden_tests_drop_the_item(junk):
    assert lcb.item_of(row(junk), "2025-01-01") is None


def test_an_item_keeps_its_first_hidden_tests_up_to_the_caps(monkeypatch):
    many = [{"testtype": "stdin", "input": f"{i}\n", "output": f"{2 * i}\n"} for i in range(lcb.MAX_HIDDEN_TESTS + 5)]
    item = lcb.item_of(row(json.dumps(many)), "2025-01-01")
    assert len(item.data["tests"]) == lcb.MAX_HIDDEN_TESTS + len(SAMPLES)
    monkeypatch.setattr(lcb, "MAX_ITEM_TEST_BYTES", 10)
    big = [{"testtype": "stdin", "input": "1" * 20 + "\n", "output": "2\n"}, *HIDDEN]
    assert lcb.item_of(row(json.dumps(big)), "2025-01-01") is None  # its first hidden test alone is over the bytes
    assert len(lcb.item_of(row(json.dumps(HIDDEN)), "2025-01-01").data["tests"]) == 1 + len(SAMPLES)
