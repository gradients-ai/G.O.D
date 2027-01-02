"""The additive score terms of the Cascade rounds (score_terms.py): the weights and their caps, the combined score and the
shift of a model's per-question vector; the driver-side evaluation and storage are in test_round_terms.py."""

import importlib

import pytest

from validator.side_tournament import score_terms
from validator.side_tournament import stages


def test_each_term_has_one_named_constant_at_its_placeholder_value():
    assert score_terms.TERM_WEIGHTS == {
        "SIDE_R1_MMLU_PRO_WEIGHT": 0.25,
        "SIDE_R1_MCQ_WEIGHT": 0.5,
        "SIDE_R2_HELDOUT_IF_WEIGHT": 0.25,
        "SIDE_FINAL_HELDOUT_IF_WEIGHT": 0.25,
        "SIDE_FINAL_HELDOUT_MATHS_WEIGHT": 0.25,
    }
    for name, weight in score_terms.TERM_WEIGHTS.items():
        assert getattr(score_terms, name) == weight
        assert score_terms.SIDE_TERM_WEIGHT_MIN <= weight <= score_terms.SIDE_TERM_WEIGHT_MAX
    assert (score_terms.SIDE_TERM_WEIGHT_MIN, score_terms.SIDE_TERM_WEIGHT_MAX) == (0.0, 0.5)


def test_the_stages_carry_the_terms_with_their_constants():
    by_round = {item.round_number: {t.benchmark: (t.constant, t.weight) for t in item.score_terms} for item in stages.CASCADE}
    assert by_round == {
        1: {score_terms.MCQ_TERM: ("SIDE_R1_MCQ_WEIGHT", score_terms.SIDE_R1_MCQ_WEIGHT)},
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
    source = open(score_terms.__file__).read().replace("SIDE_R2_HELDOUT_IF_WEIGHT = 0.25", "SIDE_R2_HELDOUT_IF_WEIGHT = 0.9")
    namespace = {"__name__": "score_terms_bad"}
    with pytest.raises(ValueError, match="SIDE_R2_HELDOUT_IF_WEIGHT"):
        exec(compile(source, "score_terms_bad", "exec"), namespace)
    importlib.reload(score_terms)  # the real module is untouched


def test_the_combined_score_is_the_test_score_plus_each_weight_times_its_accuracy():
    # R2, worked example: maths test 0.62, held-out IF 0.80, weight 0.25 -> 0.62 + 0.20 = 0.82
    terms = stages.spec(stages.Stage.MATHS).score_terms
    total = score_terms.term_total(terms, {"heldout:if": 0.80})
    assert total == pytest.approx(0.20) and score_terms.combined_score(0.62, total) == pytest.approx(0.82)
    final_terms = stages.spec(stages.Stage.CODE).score_terms
    both = score_terms.term_total(final_terms, {"heldout:if": 0.8, "heldout:maths": 0.4})
    assert both == pytest.approx(0.25 * 0.8 + 0.25 * 0.4)


def test_a_missing_or_failed_term_counts_zero():
    terms = stages.spec(stages.Stage.CODE).score_terms
    assert score_terms.term_total(terms, {"heldout:if": 0.8}) == pytest.approx(0.2)
    assert score_terms.term_total(terms, {"heldout:if": None, "heldout:maths": None}) == 0.0


def test_shifting_adds_the_total_to_every_question_and_moves_the_mean_by_it():
    vectors = {"a": [0.0, 1.0, 0.5], "b": [1.0, 1.0, 1.0]}
    shifted = score_terms.shift_vectors(vectors, {"a": 0.2})
    assert shifted["a"] == pytest.approx([0.2, 1.2, 0.7]) and shifted["b"] == [1.0, 1.0, 1.0]  # no total: unchanged
    assert sum(shifted["a"]) / 3 == pytest.approx(sum(vectors["a"]) / 3 + 0.2)
    assert vectors["a"] == [0.0, 1.0, 0.5]  # the input is not changed
    assert max(shifted["a"]) > 1.0  # nothing clips to [0, 1]
