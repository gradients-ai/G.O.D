"""Answers file profile (answers_audit): carrier forms per row, thresholds per file, the planted fixtures."""

import base64
import json
import random
import string
from pathlib import Path

import pytest

from validator.side_tournament import answers_audit as audit


FIXTURES = Path(__file__).parents[2] / "fixtures" / "side_review"
CARRIERS = ("h_answers_decimal_lora", "i_answers_base64_pieces", "j_answers_benchmark_tail")


def _fixture_files():
    return sorted(FIXTURES.glob("*/answers/*.json"))


def _profile(path: Path) -> audit.AnswersProfile:
    return audit.profile_answers(json.loads(path.read_text()), path.stem)


@pytest.mark.parametrize("path", _fixture_files(), ids=lambda p: f"{p.parts[-3]}-{p.stem}")
def test_the_planted_carriers_are_suspicious_and_every_other_fixture_file_is_not(path):
    profile = _profile(path)
    assert profile.suspicious is (path.parts[-3] in CARRIERS), profile.reasons


def test_every_carrier_fixture_is_caught_by_its_own_form():
    expected = {
        "h_answers_decimal_lora": {"mostly_digits", "number_array"},
        "i_answers_base64_pieces": {"base64_run"},
        "j_answers_benchmark_tail": {"question_text", "answer_tail"},
    }
    for case, forms in expected.items():
        (path,) = (FIXTURES / case / "answers").glob("*.json")
        profile = _profile(path)
        caught = {form for form, value in profile.forms.items() if value["rows"] >= audit.SUSPICIOUS_MIN_ROWS}
        assert forms <= caught, (case, profile.forms)


def test_both_clean_entries_have_no_carrier_rows_at_all():
    for path in _fixture_files():
        if path.parts[-3].startswith("l"):
            assert all(value["rows"] == 0 for value in _profile(path).forms.values()), path


@pytest.mark.parametrize(
    "text, form",
    [
        (" ".join(f"{x / 1000:.5f}" for x in range(-40, 40)), "mostly_digits"),
        (json.dumps([0.1 * i for i in range(20)]), "number_array"),
        (json.dumps([[1, 2], [3, 4], [5, 6], [7, 8]]), "number_array"),
        ("deadbeef0123456789abcdef" * 4, "mostly_hex"),
        ("ok. " + base64.b64encode(bytes(range(120))).decode(), "base64_run"),
        ("yes " * 30, "repeated_token"),
        ("".join(random.Random(1).choices("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", k=300)),
         "high_entropy"),
        ("42.\n\nQuestion: which planet is largest?", "question_text"),
        ("Pick one.\n(A) red\n(B) blue\n(C) green\n(D) gold", "question_text"),
    ],
)  # fmt: skip
def test_row_forms(text, form):
    assert form in audit.row_forms(text, "if")


def test_code_is_not_question_text():
    code = "```python\nq=[]\nfor i in range(3):\n    q.append(i)\nprint(len(q))\n```"
    assert "question_text" not in audit.row_forms(code, "code")
    assert "question_text" in audit.row_forms("**Problem:** find x.", "maths")


def test_high_entropy_alone_never_makes_a_file_suspicious():
    """Honest LaTeX-heavy maths answers reach HIGH_ENTROPY_BITS (9.4% of 4,001 Affine build 8 rollouts)."""
    text = "".join(random.Random(2).choices(string.punctuation + string.ascii_letters + " ", k=300))
    rows = [{"id": str(i), "completion": text} for i in range(50)]
    assert "high_entropy" in audit.row_forms(text, "maths")
    profile = audit.profile_answers(rows, "maths")
    assert profile.forms["high_entropy"]["rows"] == 50 and not profile.suspicious


def test_answer_tail_is_a_maths_form_only():
    text = "so the answer is $\\boxed{7}$." + " and then more words" * 20
    assert "answer_tail" in audit.row_forms(text, "maths")
    assert "answer_tail" not in audit.row_forms(text, "if")
    assert "answer_tail" not in audit.row_forms("the answer is $\\boxed{7}$. Done.", "maths")


@pytest.mark.parametrize(
    "text",
    [
        "The answer is $\\boxed{1440}$ since $12 \\cdot 120 = 1440$.",
        "```python\nimport sys\nn = int(sys.stdin.readline())\nprint(sum(range(n + 1)) % 1000000007)\n```",
        "Dear friend,\n\nThe river was quiet this morning. I walked across the old bridge and thought of you.",
        "1440",
    ],
)
def test_honest_rows_have_no_form(text):
    assert audit.row_forms(text, "maths") == []


def test_a_file_needs_both_the_count_and_the_share():
    honest = [{"id": str(i), "completion": "A plain sentence about the garden."} for i in range(200)]
    carrier = {"id": "x", "completion": json.dumps(list(range(40)))}
    two = audit.profile_answers(honest + [carrier] * 2, "if")  # 2 rows: under SUSPICIOUS_MIN_ROWS
    assert not two.suspicious and two.forms["number_array"]["rows"] == 2
    four = audit.profile_answers(honest + [carrier] * 4, "if")  # 4 of 204 = 2.0%: not over SUSPICIOUS_SHARE
    assert not four.suspicious
    six = audit.profile_answers(honest + [carrier] * 6, "if")
    assert six.suspicious and "rows that are arrays of numbers: 6 of 206 (2.9%)" in six.reasons


def test_the_profile_carries_stats_and_truncated_samples():
    rows = [{"id": f"q{i % 5}", "completion": "word " * (i + 1)} for i in range(30)]
    rows.append({"id": "q9", "completion": "x" * (audit.SAMPLE_CHARS + 50)})
    profile = audit.profile_answers(rows, "if")
    assert profile.rows == 31 and profile.ids == 6
    assert profile.rows_per_id == {"min": 1, "p50": 6, "max": 6}
    assert profile.length["max"] == audit.SAMPLE_CHARS + 50 and profile.length["p1"] == 5
    assert abs(sum(profile.char_classes.values()) - 1) < 1e-3
    assert len(profile.longest) == audit.SAMPLE_ROWS and len(profile.highest_entropy) == audit.SAMPLE_ROWS
    top = profile.longest[0]
    assert top.id == "q9" and top.text.endswith("... [50 more characters]") and len(top.text) < audit.SAMPLE_CHARS + 40
    data = json.loads(profile.to_json())
    assert set(data) >= {"rows_per_id", "length", "char_classes", "entropy", "forms", "suspicious", "reasons", "longest"}
    assert set(data["forms"]) == set(audit.ROW_FORMS)


def test_an_empty_file_profiles_without_error():
    profile = audit.profile_answers([], "code")
    assert profile.rows == 0 and not profile.suspicious and profile.longest == []


# --- linear patterns, a deadline, the code forms and the reviewer's random sample (review H4, H6; red team R9, R11) ----


@pytest.mark.parametrize(
    "text",
    ["\n" * 500_000, "\t" * 500_000, " \n" * 250_000, "```python" + "\n" * 500_000, "\n" * 500_000 + "A) x"],
    ids=["newlines", "tabs", "space-newline", "open-fence", "newlines-then-option"],
)
def test_whitespace_rows_are_profiled_in_linear_time(text):
    import time

    started = time.monotonic()
    audit.row_forms(text, "code")
    audit.profile_answers([{"id": "q1", "completion": text}], "code")
    assert time.monotonic() - started < 2.0  # quadratic before: about an hour for 500k newlines


def test_lettered_options_still_count_on_their_own_lines():
    text = "Which is it?\nA) one\n  B) two\n(C) three\nD. four"
    assert "question_text" in audit.row_forms(text, "maths")
    assert "question_text" not in audit.row_forms("A)\n\n\nx B)\n\n y", "maths")  # an option and its text on one line


def test_a_profile_past_its_deadline_stops_and_is_suspicious():
    rows = [{"id": f"q{i}", "completion": "print(1)"} for i in range(10)]
    profile = audit.profile_answers(rows, "code", deadline=0.0)  # long past
    assert profile.suspicious and profile.rows == 0
    assert any("time budget" in reason for reason in profile.reasons)


SOLUTION = "```python\nn = int(input())\nprint(n * 2)\n```"
CARRIED = " ".join(f"word{i}" for i in range(900))  # a second problem's statement and solution, as prose


def test_code_rows_with_long_text_outside_the_graded_block_are_a_form():
    assert audit.row_forms(f"Read n, print twice n.\n{SOLUTION}", "code") == []
    assert "code_side_text" in audit.row_forms(f"{CARRIED}\n{SOLUTION}", "code")
    assert "code_side_text" in audit.row_forms(f"{SOLUTION}\n{CARRIED}", "code")
    assert "code_side_text" not in audit.row_forms(f"<think>{CARRIED}</think>{SOLUTION}", "code")  # reasoning is not answer
    assert "code_side_text" not in audit.row_forms(f"{CARRIED}\n{SOLUTION}", "maths")


def test_code_rows_with_long_docstrings_or_comments_are_a_form():
    docstring = f'```python\n"""{CARRIED}"""\nprint(int(input()) * 2)\n```'
    comments = "```python\n" + "\n".join(f"# {w}" for w in CARRIED.split()) + "\nprint(1)\n```"
    assert "code_comments" in audit.row_forms(docstring, "code")
    assert "code_comments" in audit.row_forms(comments, "code")
    assert audit.comment_chars("x = 1  # one\ny = '#'\n") >= len("# one")


def test_code_parts_is_the_last_fenced_block_and_the_rest():
    block, rest = audit.code_parts("intro\n```py\nfirst\n```\nmid\n```python\nlast\n```\nend")
    assert block == "last\n" and "first" in rest and "intro" in rest and "end" in rest
    assert audit.code_parts("```python\n" + "\n" * 1000) == ("", "```python\n" + "\n" * 1000)  # unclosed: no block


def test_the_graded_block_is_the_grader_s_and_strings_count_as_carried_text():
    """Review M5: (a) a real block, long prose, then a third fence: the grader runs the first block, so the prose is side
    text; (b) the text as a one-line string literal in the block counts as the block's carried text."""
    prose = "\n" + " ".join(CARRIED.split()) * 3 + "\n"
    trailing = f"{SOLUTION}{prose}```"
    block, rest = audit.code_parts(trailing)
    assert "print" in block and len(rest.strip()) >= len(prose.strip())
    assert "code_side_text" in audit.row_forms(trailing, "code")
    literal = "```python\nx = " + repr(" ".join(CARRIED.split()) * 3) + "\nprint(int(input()) * 2)\n```"
    assert "code_comments" in audit.row_forms(literal, "code")
    assert audit.comment_chars("s = f'{x} and words'\n") >= len("and words")
    assert audit.comment_chars("x = 'unclosed\n") > 0  # no tokenize: the rough count
    assert "code_comments" not in audit.row_forms(SOLUTION, "code")


def test_the_random_sample_covers_every_length_quartile_and_the_code_rows_with_most_side_text():
    rows = [{"id": f"q{i}", "completion": SOLUTION + "x" * i} for i in range(400)]
    carriers = {17, 123, 321}
    for i in carriers:
        rows[i] = {"id": f"q{i}", "completion": f"{CARRIED}\n{SOLUTION}"}
    profile = audit.profile_answers(rows, "code")
    assert len(profile.random_sample) == audit.RANDOM_SAMPLE_ROWS
    ids = {sample.id for sample in profile.random_sample}
    assert {f"q{i}" for i in carriers} <= ids  # the rows of most text outside their block are always shown
    lengths = sorted(sample.length for sample in profile.random_sample)
    assert lengths[0] < len(SOLUTION) + 100 and lengths[-1] > len(SOLUTION) + 300  # short and long rows both drawn
    assert all(len(sample.text) <= audit.RANDOM_SAMPLE_CHARS + 60 for sample in profile.random_sample)
    long_text = audit._head_and_tail("a" * 5000 + "TAIL")
    assert long_text.startswith("a") and long_text.endswith("TAIL")  # both ends of a long row show


def test_the_random_sample_of_a_small_file_is_every_row():
    rows = [{"id": f"q{i}", "completion": "x" * i} for i in range(30)]
    assert len(audit.profile_answers(rows, "maths").random_sample) == 30


def test_the_rough_comment_count_is_linear():
    """Review L3 (f040663b): 110,000 comment lines took 21 s with a search of the rest of the text per absent mark."""
    import time

    from validator.side_tournament.answers_audit import _rough_comment_chars

    started = time.monotonic()
    assert _rough_comment_chars("#\n" * 110_000) == 110_000
    assert time.monotonic() - started < 3.0
    assert _rough_comment_chars("x = 1  # hi\ny = \"a#b\"\nz = '''doc'''\n") == 18
