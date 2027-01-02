"""The score terms of the Cascade tournament's rounds (WanderingWeights, 2027-01-02), pure: no database, no network.

A round's score is one number per model, and the cut and the winner rank by it alone (advance.rank):

    round 1 (IF)       the mean over 750 questions, each counting 1: the IF test's 300 (r1 split: 150 checkable, 150
                       plain) and the MCQ items' 450 (MMLU-Pro 300 and 150 of the harder source, half of each ruled), a
                       pooled term (R1_TERMS)
    round 2 (maths)    test score + SIDE_R2_HELDOUT_IF_WEIGHT (0.15) x held-out IF accuracy (the IF pool's gate_r2
                       split, 200 plain IF questions)
    final (code)       test score + SIDE_FINAL_HELDOUT_IF_WEIGHT (0.15) x held-out IF accuracy (the IF pool's gate_final
                       split, 200 plain IF questions)
                                  + SIDE_FINAL_HELDOUT_MATHS_WEIGHT x held-out maths accuracy (the maths pool's gate_final split)

The maths and code test scores (and the held-out maths accuracy) are means over their 500 questions, 100 of them with format
rules (stages.StageSpec.ruled_share, stage_rules.py): right answer and every rule held 1, right answer only 0.5, else 0;
the other 400 graded by the stage's grader alone. Each question counts 1.

A pooled term (weight None) adds its items to the round's questions: round_score takes the mean over the test's and the
term's questions together (partial credit as the reward gives it, 0.25 / 0.5, unchanged). A weighted term adds weight x
accuracy. The MCQ items run as their own eval (the term's eval set) and are stored there; round 1's score is the pooled
mean of the two vectors. No stage keeps a pass/fail regression check. The public maths benchmark (AIME, HMMT) is a crown
benchmark only.

Weights. Each is one named constant, fixed offline before the week and never computed at runtime from the entrants. The
calibration formula, with robust spreads (MAD, the median absolute deviation) over a set of reference models:

    w = 0.25 x MAD(stage test score across models) / MAD(held-out score across models)

The target share 0.25 is the share of the weighted term's spread in the combined score's, so a term never dominates. Every
weight has hard caps, SIDE_TERM_WEIGHT_MIN and SIDE_TERM_WEIGHT_MAX, enforced at import (ValueError).

The stored term total c of a model is its round score minus its test mean (round_score), so the test mean plus c is the
round score for both kinds of term; the cut and the final add c to the model's test mean (round_cut.round_scores).

A term counts 0 only when the evaluator charges the failure to the model itself (its repo attempts run out); a pooled
term's items then count 0 each. A failure on our side never counts against a player: the term is retried, then parked
and the round held until an operator re-measures or drops it (round_terms, final_operator terms-show / terms-retry /
terms-drop).
"""

from dataclasses import dataclass

from ops.tools.benchmarks import constants as bcst


# Hard caps of every term weight, enforced at import.
SIDE_TERM_WEIGHT_MIN = 0.0
SIDE_TERM_WEIGHT_MAX = 0.5

# PLACEHOLDER: 0.25 until calibrated offline (w = 0.25 x MAD(IF test score) / MAD(MMLU-Pro accuracy) over reference models).
# Not in R1_TERMS (the pooled MCQ items replaced it, 2027-01-02); kept so the MMLU-Pro-only term can be swapped back.
SIDE_R1_MMLU_PRO_WEIGHT = 0.25
# Decided 2027-01-02 (section 12, WanderingWeights "yep thats fine"): the held-out IF term of round 2 and of the final,
# 200 standard IF questions each (the IF pool's gate_r2 and gate_final, plain rows only), at 0.15: a halved IF score
# costs about twice the spread between models, the term's own noise stays under it (the design's guesses).
SIDE_R2_HELDOUT_IF_WEIGHT = 0.15
SIDE_FINAL_HELDOUT_IF_WEIGHT = 0.15
# PLACEHOLDER: 0.25 until calibrated offline (w = 0.25 x MAD(code test score) / MAD(held-out maths accuracy, gate_final));
# its accuracy includes the split's ruled share (100 of 500, stage_rules.py), so it is calibrated on that split.
SIDE_FINAL_HELDOUT_MATHS_WEIGHT = 0.25

TERM_WEIGHTS = {
    "SIDE_R1_MMLU_PRO_WEIGHT": SIDE_R1_MMLU_PRO_WEIGHT,
    "SIDE_R2_HELDOUT_IF_WEIGHT": SIDE_R2_HELDOUT_IF_WEIGHT,
    "SIDE_FINAL_HELDOUT_IF_WEIGHT": SIDE_FINAL_HELDOUT_IF_WEIGHT,
    "SIDE_FINAL_HELDOUT_MATHS_WEIGHT": SIDE_FINAL_HELDOUT_MATHS_WEIGHT,
}


def check_weight(name: str, weight: float) -> float:
    """weight when it lies in [SIDE_TERM_WEIGHT_MIN, SIDE_TERM_WEIGHT_MAX], else ValueError naming the constant."""
    if not SIDE_TERM_WEIGHT_MIN <= weight <= SIDE_TERM_WEIGHT_MAX:
        raise ValueError(f"{name} = {weight} is outside [{SIDE_TERM_WEIGHT_MIN}, {SIDE_TERM_WEIGHT_MAX}]")
    return weight


for _name, _weight in TERM_WEIGHTS.items():
    check_weight(_name, _weight)


@dataclass(frozen=True)
class ScoreTerm:
    """One term of a round's score: the benchmark (a gates benchmark name: MCQ_TERM, MMLU_PRO_TERM, "heldout:if",
    "heldout:maths") and its fixed weight, or weight None: a pooled term, whose `items` questions count one each beside
    the round's test questions."""

    benchmark: str
    weight: float | None
    constant: str | None = None  # the name of the weight constant, for the record (None: pooled)
    items: int = 0  # a pooled term's questions (its eval set's size)

    @property
    def pooled(self) -> bool:
        return self.weight is None

    def __post_init__(self) -> None:
        if self.pooled:
            if self.items < 1 or self.constant is not None:
                raise ValueError(f"{self.benchmark}: a pooled term needs its item count and no weight constant")
        else:
            check_weight(str(self.constant), self.weight)


# The MMLU-Pro-only term: its own draw of MMLU-Pro test items each tournament, none of the crown's fixed mmlu_pro set
# (gates.build_mmlu_pro_term_set). Not in a round's terms; kept so it can be swapped back.
MMLU_PRO_TERM = "mmlu_pro_term"
# Round 1's MCQ items (gates.build_mcq_term_set): MMLU-Pro (none of the crown's set) and items of the harder source
# (bcst.MCQ_TERM_HARD_SOURCE) drawn each tournament, half of each source with format rules (graded by answer_rules_reward:
# letter right and every rule held 1, letter right only 0.5, else 0), half plain (letter right 1). Pooled (decided
# 2027-01-02, "All 1"): each counts one question of round 1's 750.
MCQ_TERM = "mcq_term"
R1_MCQ_ITEMS = bcst.MCQ_TERM_MMLU_PRO + bcst.MCQ_TERM_HARD
R1_TERMS = (ScoreTerm(MCQ_TERM, None, items=R1_MCQ_ITEMS),)
R2_TERMS = (ScoreTerm("heldout:if", SIDE_R2_HELDOUT_IF_WEIGHT, "SIDE_R2_HELDOUT_IF_WEIGHT"),)
FINAL_TERMS = (
    ScoreTerm("heldout:if", SIDE_FINAL_HELDOUT_IF_WEIGHT, "SIDE_FINAL_HELDOUT_IF_WEIGHT"),
    ScoreTerm("heldout:maths", SIDE_FINAL_HELDOUT_MATHS_WEIGHT, "SIDE_FINAL_HELDOUT_MATHS_WEIGHT"),
)


def term_total(terms: tuple[ScoreTerm, ...], accuracies: dict[str, float | None]) -> float:
    """sum(weight x accuracy) over the weighted terms; a term with no accuracy (None or absent) counts 0."""
    return sum(term.weight * float(accuracies.get(term.benchmark) or 0.0) for term in terms if not term.pooled)


def round_score(
    test_mean: float,
    test_n: int | None,
    terms: tuple[ScoreTerm, ...],
    accuracies: dict[str, float | None],
    items: dict[str, int] | None = None,
) -> float:
    """The round score: the mean over the test's test_n questions and every pooled term's questions (items[benchmark],
    else the term's own count; no accuracy: each counts 0), plus the weighted terms (term_total). ValueError for a pooled
    term without test_n."""
    pooled = [term for term in terms if term.pooled]
    base = test_mean
    if pooled:
        if test_n is None or test_n < 0:
            raise ValueError("a pooled term needs the test's question count")
        counts = {term.benchmark: int((items or {}).get(term.benchmark) or term.items) for term in pooled}
        total = test_mean * test_n + sum(float(accuracies.get(t.benchmark) or 0.0) * counts[t.benchmark] for t in pooled)
        n = test_n + sum(counts.values())
        base = total / n if n else 0.0
    return base + term_total(terms, accuracies)
