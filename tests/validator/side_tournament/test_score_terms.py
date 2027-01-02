"""The score terms of the Cascade rounds (score_terms.py): the weights and their caps, round 1's pooled MCQ items and the
round score; the driver-side evaluation and storage are in test_round_terms.py."""

import importlib

import pytest

from validator.side_tournament import score_terms
from validator.side_tournament import stages


def test_each_term_has_one_named_constant_at_its_decided_or_placeholder_value():
    assert score_terms.TERM_WEIGHTS == {
        "SIDE_R1_MMLU_PRO_WEIGHT": 0.25,
        "SIDE_R2_HELDOUT_IF_WEIGHT": 0.15,  # section 12, decided
        "SIDE_FINAL_HELDOUT_IF_WEIGHT": 0.15,  # section 12, decided
        "SIDE_FINAL_HELDOUT_MATHS_WEIGHT": 0.25,
    }
    for name, weight in score_terms.TERM_WEIGHTS.items():
        assert getattr(score_terms, name) == weight
        assert score_terms.SIDE_TERM_WEIGHT_MIN <= weight <= score_terms.SIDE_TERM_WEIGHT_MAX
    assert (score_terms.SIDE_TERM_WEIGHT_MIN, score_terms.SIDE_TERM_WEIGHT_MAX) == (0.0, 0.5)


def test_the_stages_carry_the_terms_with_their_constants():
    by_round = {item.round_number: {t.benchmark: (t.constant, t.weight) for t in item.score_terms} for item in stages.CASCADE}
    assert by_round == {
        1: {score_terms.MCQ_TERM: (None, None)},  # pooled: no weight
        2: {"heldout:if": ("SIDE_R2_HELDOUT_IF_WEIGHT", score_terms.SIDE_R2_HELDOUT_IF_WEIGHT)},
        4: {
            "heldout:if": ("SIDE_FINAL_HELDOUT_IF_WEIGHT", score_terms.SIDE_FINAL_HELDOUT_IF_WEIGHT),
            "heldout:maths": ("SIDE_FINAL_HELDOUT_MATHS_WEIGHT", score_terms.SIDE_FINAL_HELDOUT_MATHS_WEIGHT),
        },
    }


@pytest.mark.parametrize("weight", [-0.01, 0.51, 1.0, float("nan")])
def test_a_weight_outside_the_caps_is_refused(weight):
    with pytest.raises(ValueError, match="outside"):
        score_terms.check_weight("SIDE_X_WEIGHT", weight)
    with pytest.raises(ValueError, match="outside"):
        score_terms.ScoreTerm("mmlu_pro", weight, "SIDE_X_WEIGHT")


@pytest.mark.parametrize("weight", [0.0, 0.25, 0.5])
def test_the_caps_are_inclusive(weight):
    assert score_terms.check_weight("SIDE_X_WEIGHT", weight) == weight


def test_a_constant_out_of_range_fails_at_import(monkeypatch):
    """The caps are enforced at import: reloading the module with a weight past the cap raises ValueError."""
    source = open(score_terms.__file__).read().replace("SIDE_R2_HELDOUT_IF_WEIGHT = 0.15", "SIDE_R2_HELDOUT_IF_WEIGHT = 0.9")
    namespace = {"__name__": "score_terms_bad"}
    with pytest.raises(ValueError, match="SIDE_R2_HELDOUT_IF_WEIGHT"):
        exec(compile(source, "score_terms_bad", "exec"), namespace)
    importlib.reload(score_terms)  # the real module is untouched


def test_the_combined_score_is_the_test_score_plus_each_weight_times_its_accuracy():
    # R2, worked example: maths test 0.62, held-out IF 0.80, weight 0.15 -> 0.62 + 0.12 = 0.74
    terms = stages.spec(stages.Stage.MATHS).score_terms
    total = score_terms.term_total(terms, {"heldout:if": 0.80})
    assert total == pytest.approx(0.12) and score_terms.round_score(0.62, 500, terms, {"heldout:if": 0.80}) == pytest.approx(0.74)
    final_terms = stages.spec(stages.Stage.CODE).score_terms
    both = score_terms.term_total(final_terms, {"heldout:if": 0.8, "heldout:maths": 0.4})
    assert both == pytest.approx(0.15 * 0.8 + 0.25 * 0.4)


def test_a_missing_or_failed_term_counts_zero():
    terms = stages.spec(stages.Stage.CODE).score_terms
    assert score_terms.term_total(terms, {"heldout:if": 0.8}) == pytest.approx(0.12)
    assert score_terms.term_total(terms, {"heldout:if": None, "heldout:maths": None}) == 0.0


def test_round_1_is_the_mean_over_its_750_questions_each_counting_1():
    (term,) = stages.spec(stages.Stage.IF).score_terms
    assert term.pooled and term.benchmark == score_terms.MCQ_TERM and term.items == score_terms.R1_MCQ_ITEMS == 450
    assert stages.spec(stages.Stage.IF).split_sizes["r1"] + term.items == 750
    terms = (term,)
    # IF test 0.40 on 300 questions, MCQ items 0.60 on 450: (120 + 270) / 750 = 0.52
    assert score_terms.round_score(0.40, 300, terms, {score_terms.MCQ_TERM: 0.60}) == pytest.approx(0.52)
    assert score_terms.round_score(0.40, 300, terms, {score_terms.MCQ_TERM: None}) == pytest.approx(120 / 750)  # 0 each
    accuracy, items = {score_terms.MCQ_TERM: 0.6}, {score_terms.MCQ_TERM: 300}
    assert score_terms.round_score(0.40, 300, terms, accuracy, items) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="question count"):
        score_terms.round_score(0.40, None, terms, {score_terms.MCQ_TERM: 0.6})
    with pytest.raises(ValueError, match="pooled"):
        score_terms.ScoreTerm("x", None)
    assert not hasattr(score_terms, "SIDE_R1_MCQ_WEIGHT")
