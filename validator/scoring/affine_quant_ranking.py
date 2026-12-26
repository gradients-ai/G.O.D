"""How an Affine compression task (tasks.models.is_affine_quant_task) is ranked and crowned: the one place the rule lives.

Score convention. The quant evaluator's grade mode (evaluation/evaluators/quant_grade.py) stores every Affine result in the
quant convention, lower is better: eval_loss (task_nodes.test_loss) = 1 - pass rate, where pass rate is the mean graded
sample score over the held-out prompts, and per_example_losses = 1 - each prompt's mean sample score. The bf16 model's
reference, measured by the reference pre-pass on the same rows, is stored the same way: reference_loss = 1 - its pass
rate. This is not grpo_absolute's convention (eval_loss = mean score, higher is better); nothing that reads a quant
row ever sees that one. So every quant consumer (ranking, crown, scorecards, reports, the API) reads an Affine row as
it reads any quant row, and pass_rate() turns a stored value back into a pass rate for display.

The rule (the free rule decided by WanderingWeights on 21 Dec 2026: option B, a paired test; change it here):

- Fixed, mixed and MLX tasks: the fixed-track rule unchanged. Rank on r = test_loss / reference_loss, lower first (a
  higher pass rate wins, as a multiple of the bf16 model's failure rate); the boss crown is crown.fixed_head_to_head: the paired
  per-prompt test on the per_example_losses and a scalar at least QUANT_FIXED_BOSS_MIN_IMPROVEMENT better.
- Free tasks: the entry is compared with the bf16 reference run question by question. With d_i = entry pass_i - reference
  pass_i over the held-out questions (pass_i = 1 - per_example_loss_i), the entry fails to qualify only when the one-sided
  AFFINE_FREE_QUALIFY_CONFIDENCE upper bound of mean(d) is below -allowed_pass_rate_drop (the slot's drawn budget read as
  pass-rate points, budget x AFFINE_QUANT_PASS_RATE_POINTS_PER_NAT); otherwise it qualifies. The bound is the boss round's
  seeded paired bootstrap (scoring/paired_bootstrap.py; BOSS_ROUND_BOOTSTRAP_RESAMPLES resamples, BOSS_ROUND_BOOTSTRAP_SEED),
  so every validator reaches the same verdict. A missing reference or entry vector, or vectors of different lengths, is a
  reference that is not ready (quant_ranking.QuantReferenceUnavailable), never a fallback to the flat line. Qualifying
  entries rank on fewest bytes with no byte penalty (a cliff policy, freeform_policy), the others after them closest to the
  line first; the verdict is persisted as passed_bar, which the boss crown (crown.freeform_head_to_head,
  QUANT_FREEFORM_BOSS_BYTE_MARGIN fewer bytes among qualifiers; a challenger that does not qualify never wins), the scorecards
  and the API read. The task's nats penalty curve (knee, curvature, cap) is not used: only its budget. The flat line
  reference_loss + allowed drop (min_pass_rate) is published as an indication only.
- A bf16 model that passes every prompt (reference_loss 0): r's denominator is floored (quant_ranking.MIN_RATIO_REFERENCE_LOSS),
  which keeps the fixed order (lower test_loss first, one reference per task) and the relative crown margin; the free
  rule is a difference and needs no floor.
"""

import numpy as np

import validator.tournament.constants as t_cst
from core.models.quant_models import QuantFreeformPenalty
from core.models.quant_models import QuantPenaltyUnit
from validator.scoring.paired_bootstrap import bootstrap_lower_bounds
from validator.tasks.models import QuantFreeformRawTask
from validator.tasks.models import freeform_penalty_policy
from validator.tasks.models import is_affine_quant_task


# Pass-rate points (fractions of 1) a free Affine entry may fall below the bf16 model per nat of the slot's drawn budget:
# budget 0.03 -> 0.03 below the bf16 model's pass rate; budget 0 -> not below it.
AFFINE_QUANT_PASS_RATE_POINTS_PER_NAT = 1.0
# QuantFreeformPenalty needs a cap above 0, so a budget of 0 allows this drop: far below one sample of one prompt.
AFFINE_QUANT_MIN_PASS_RATE_DROP = 1e-9


# The one-sided confidence of the free qualification bound: the boss round's paired-test level.
AFFINE_FREE_QUALIFY_CONFIDENCE = t_cst.BOSS_ROUND_BOOTSTRAP_CONFIDENCE


def mean_gain_upper_bound(entry_losses: list[float], reference_losses: list[float]) -> float:
    """The one-sided AFFINE_FREE_QUALIFY_CONFIDENCE upper bound of mean(entry pass_i - reference pass_i) over the questions,
    from the seeded paired bootstrap. ValueError for vectors that do not pair (different lengths, empty, non-finite)."""
    entry = np.asarray(entry_losses, dtype=np.float64)
    reference = np.asarray(reference_losses, dtype=np.float64)
    if entry.size == 0 or entry.size != reference.size:
        raise ValueError(f"cannot pair {entry.size} entry and {reference.size} reference per-question values")
    if not (np.isfinite(entry).all() and np.isfinite(reference).all()):
        raise ValueError("a per-question value is not finite")
    # d_i = entry pass_i - reference pass_i = reference_loss_i - entry_loss_i. The bootstrap gives the lower bound of the mean
    # of -d (its gaps); the upper bound of mean(d) is its negation.
    shortfall = entry - reference
    no_wins = np.zeros(entry.size, dtype=bool)
    _, shortfall_lower = bootstrap_lower_bounds(
        gaps=shortfall,
        challenger_wins=no_wins,
        decided=no_wins,
        confidence=AFFINE_FREE_QUALIFY_CONFIDENCE,
        resamples=t_cst.BOSS_ROUND_BOOTSTRAP_RESAMPLES,
        seed=t_cst.BOSS_ROUND_BOOTSTRAP_SEED,
    )
    return -shortfall_lower


def affine_free_qualifies(entry_losses: list[float], reference_losses: list[float], allowed_drop: float) -> bool:
    """The free Affine rule: False only when the test is confident the entry is worse than the reference minus allowed_drop."""
    return not mean_gain_upper_bound(entry_losses, reference_losses) < -allowed_drop


def pass_rate(loss: float) -> float:
    """A stored Affine eval_loss (or reference loss) as the pass rate it encodes."""
    return 1.0 - loss


def drawn_budget(task: QuantFreeformRawTask) -> float:
    """The budget the task's slot drew, as pinned on the task: its penalty knee (nats_penalty_for_budget), or its cap
    for a task pinned as a cliff."""
    return task.penalty_knee if task.penalty_knee is not None else task.bar_cap


def allowed_pass_rate_drop(task: QuantFreeformRawTask) -> float:
    """How far below the bf16 model's pass rate a free Affine entry may be and still qualify."""
    return max(drawn_budget(task) * AFFINE_QUANT_PASS_RATE_POINTS_PER_NAT, AFFINE_QUANT_MIN_PASS_RATE_DROP)


def affine_free_policy(task: QuantFreeformRawTask) -> QuantFreeformPenalty:
    """The free Affine rule as a freeform policy: a cliff at reference_loss + the allowed drop, in pass-rate terms (unit
    PASS_RATE, a difference like NATS), so the level is test_loss - reference_loss = the bf16 model's pass rate - the entry's.
    It is published as such (QuantFreeformRule, QuantTarget): the allowed drop and the pass-rate floor, never as nats."""
    return QuantFreeformPenalty.cliff(allowed_pass_rate_drop(task), unit=QuantPenaltyUnit.PASS_RATE)


def freeform_policy(task: QuantFreeformRawTask) -> QuantFreeformPenalty:
    """The policy a freeform quant task is ranked, published and reported by: affine_free_policy for an Affine task, the
    task's pinned penalty (tasks.models.freeform_penalty_policy) for any other."""
    return affine_free_policy(task) if is_affine_quant_task(task) else freeform_penalty_policy(task)
