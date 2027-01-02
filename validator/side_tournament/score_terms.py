"""The additive score terms of the Cascade tournament's rounds (WanderingWeights, 2027-01-02), pure: no database, no network.

A round's score is its stage's test score plus fixed weights times held-out accuracies, as G.O.D main's Affine task adds
its IFEval term (validator/evaluation/constants.py IFEVAL_WEIGHT, grpo_scoring.combine_affine_ifeval: final = A + w x I):

    round 1 (IF)       test score + SIDE_R1_MCQ_WEIGHT x MCQ term accuracy (MMLU-Pro 300 + GPQA 200, half of each ruled)
    round 2 (maths)    test score + SIDE_R2_HELDOUT_IF_WEIGHT x held-out IF accuracy (the IF pool's gate_r2 split)
    final (code)       test score + SIDE_FINAL_HELDOUT_IF_WEIGHT x held-out IF accuracy (the IF pool's gate_final split)
                                  + SIDE_FINAL_HELDOUT_MATHS_WEIGHT x held-out maths accuracy (the maths pool's gate_final split)

No stage keeps a pass/fail regression check. The public maths benchmark (AIME, HMMT) is a crown benchmark only.

Weights. Each is one named constant, fixed offline before the week and never computed at runtime from the entrants.
Round 1's MCQ term weight is a decided constant (2027-01-02: 0.5, the cap), not the formula below: about half of an
honest model's round 1 score comes from items with a checked answer (the checkable half of the IF test and the term). The
calibration formula of the other terms, with robust spreads (MAD, the median absolute deviation) over a set of reference
models:

    w = 0.25 x MAD(stage test score across models) / MAD(held-out score across models)

The target share 0.25 is the share of the weighted term's spread in the combined score's, so a term never dominates. Every
weight has hard caps, SIDE_TERM_WEIGHT_MIN and SIDE_TERM_WEIGHT_MAX, enforced at import (ValueError).

Cut and paired test. The round's cut (extensions.round_cut, advance.cut_round: the paired bootstrap lower bound of the
last kept against the first dropped model) is per question on the round's test split, and the held-out parts are not per
question aligned with it. A model's term total c = sum(weight x accuracy) is added as a constant to every entry of its
per-question test vector (its mean moves by c), so the paired test stays on the test split and the paired differences
shift by the models' term difference (shift_vectors). Nothing clips a vector to [0, 1], so a shifted vector may exceed 1.

A term counts 0 only when the evaluator charges the failure to the model itself (its repo attempts run out). A failure on
our side never counts against a player: the term is retried, then parked and the round held until an operator re-measures
or drops it (round_terms, final_operator terms-show / terms-retry / terms-drop).
"""

from dataclasses import dataclass


# Hard caps of every term weight, enforced at import.
SIDE_TERM_WEIGHT_MIN = 0.0
SIDE_TERM_WEIGHT_MAX = 0.5

# PLACEHOLDER: 0.25 until calibrated offline (w = 0.25 x MAD(IF test score) / MAD(MMLU-Pro accuracy) over reference models).
# Not in R1_TERMS (the MCQ term replaced it, 2027-01-02); kept so the MMLU-Pro-only term can be swapped back.
SIDE_R1_MMLU_PRO_WEIGHT = 0.25
# Decided 2027-01-02 (the design's proposal): round 1's MCQ term. The ruled half tests rule following on purpose.
SIDE_R1_MCQ_WEIGHT = 0.5
# PLACEHOLDER: 0.25 until calibrated offline (w = 0.25 x MAD(maths test score) / MAD(held-out IF accuracy, gate_r2)).
SIDE_R2_HELDOUT_IF_WEIGHT = 0.25
# PLACEHOLDER: 0.25 until calibrated offline (w = 0.25 x MAD(code test score) / MAD(held-out IF accuracy, gate_final)).
SIDE_FINAL_HELDOUT_IF_WEIGHT = 0.25
# PLACEHOLDER: 0.25 until calibrated offline (w = 0.25 x MAD(code test score) / MAD(held-out maths accuracy, gate_final)).
SIDE_FINAL_HELDOUT_MATHS_WEIGHT = 0.25

TERM_WEIGHTS = {
    "SIDE_R1_MMLU_PRO_WEIGHT": SIDE_R1_MMLU_PRO_WEIGHT,
    "SIDE_R1_MCQ_WEIGHT": SIDE_R1_MCQ_WEIGHT,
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
    "heldout:maths") and its fixed weight."""

    benchmark: str
    weight: float
    constant: str  # the name of the weight constant, for the record

    def __post_init__(self) -> None:
        check_weight(self.constant, self.weight)


# The MMLU-Pro-only term: its own draw of MMLU-Pro test items each tournament, none of the crown's fixed mmlu_pro set
# (gates.build_mmlu_pro_term_set). Not in a round's terms; kept so it can be swapped back.
MMLU_PRO_TERM = "mmlu_pro_term"
# Round 1's MCQ term (gates.build_mcq_term_set): MMLU-Pro (none of the crown's set) and GPQA items drawn each tournament,
# half of each source with format rules (graded by answer_rules_reward: letter right and every rule held 1, letter right
# only 0.5, else 0), half plain (letter right 1).
MCQ_TERM = "mcq_term"
R1_TERMS = (ScoreTerm(MCQ_TERM, SIDE_R1_MCQ_WEIGHT, "SIDE_R1_MCQ_WEIGHT"),)
R2_TERMS = (ScoreTerm("heldout:if", SIDE_R2_HELDOUT_IF_WEIGHT, "SIDE_R2_HELDOUT_IF_WEIGHT"),)
FINAL_TERMS = (
    ScoreTerm("heldout:if", SIDE_FINAL_HELDOUT_IF_WEIGHT, "SIDE_FINAL_HELDOUT_IF_WEIGHT"),
    ScoreTerm("heldout:maths", SIDE_FINAL_HELDOUT_MATHS_WEIGHT, "SIDE_FINAL_HELDOUT_MATHS_WEIGHT"),
)


def term_total(terms: tuple[ScoreTerm, ...], accuracies: dict[str, float | None]) -> float:
    """c = sum(weight x accuracy) over terms; a term with no accuracy (None or absent) counts 0."""
    return sum(term.weight * float(accuracies.get(term.benchmark) or 0.0) for term in terms)


def combined_score(test_mean: float, total: float) -> float:
    """The round score: the test score plus the terms' total."""
    return test_mean + total


def shift_vectors(vectors: dict[str, list[float]], totals: dict[str, float]) -> dict[str, list[float]]:
    """Each model's per-question vector with its term total added to every entry (no entry: a total of 0)."""
    return {hotkey: [value + totals.get(hotkey, 0.0) for value in vec] for hotkey, vec in vectors.items()}
