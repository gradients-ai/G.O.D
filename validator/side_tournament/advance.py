"""Round advancement and the final gate of the affine-answers side tournament. Pure functions, no I/O.

Scores are accuracies (higher is better), one per-question vector per miner over the same question ids in the same order.
validator.tournament.thresholds.compare_paired_losses is loss based: its gap is boss_loss - challenger_loss, positive when
the challenger is better. Passing the negated accuracies as the losses makes that gap challenger_acc - boss_acc, so a
positive gap and a positive bootstrap lower bound mean the "challenger" is more accurate. The rule is a 99% one-sided bound
with no dead zone and no point floor.
"""

import math

from pydantic import BaseModel

import validator.tournament.constants as t_cst
from validator.tournament.models import PairedTestRule
from validator.tournament.thresholds import compare_paired_losses


ACCURACY_RULE = PairedTestRule(
    deadzone=0.0,
    min_win_rate=None,
    min_mean_gap=0.0,
    gap_floor_scales_with_boss_mean=False,
    mean_gap_test="point_at_least_floor_and_bound_positive",
    confidence=t_cst.BOSS_ROUND_BOOTSTRAP_CONFIDENCE,
    unit="pass_rate",
)
MAX_EXTRA_ADVANCERS = 2


class MinerAdvance(BaseModel):
    hotkey: str
    mean: float
    rank: int
    advanced: bool
    reason: str  # top_half | not_separable | not_separable_cap | separated
    # 99% lower bound of (last qualifier - this miner); None for the qualifiers themselves. <= 0 means not separable.
    lower_bound_vs_cut: float | None


class AdvanceResult(BaseModel):
    miners: list[MinerAdvance]  # best first
    advanced: list[str]
    cut_hotkey: str  # the last top-half qualifier


def accuracy_gap_lower_bound(better_vec: list[float], worse_vec: list[float]) -> float:
    """99% one-sided bootstrap lower bound of mean(better_vec - worse_vec) over the paired questions."""
    result = compare_paired_losses(
        boss_losses=[-x for x in worse_vec], challenger_losses=[-x for x in better_vec], rule=ACCURACY_RULE
    )
    return result.mean_gap_lower_bound


def _mean(vec: list[float]) -> float:
    return sum(vec) / len(vec) if vec else 0.0


def advance_round(vectors: dict[str, list[float]]) -> AdvanceResult:
    """Top half by mean (ceil), plus anyone not separable from the last qualifier, at most MAX_EXTRA_ADVANCERS more."""
    if not vectors:
        raise ValueError("No miners to rank")
    sizes = {len(v) for v in vectors.values()}
    if len(sizes) != 1:
        raise ValueError(f"Per-question vectors must have equal length, got {sorted(sizes)}")
    ranked = sorted(vectors, key=lambda h: (-_mean(vectors[h]), h))
    n_top = math.ceil(len(ranked) / 2)
    cut = ranked[n_top - 1]

    rows: dict[str, MinerAdvance] = {}
    for rank, hotkey in enumerate(ranked[:n_top], start=1):
        rows[hotkey] = MinerAdvance(
            hotkey=hotkey, mean=_mean(vectors[hotkey]), rank=rank, advanced=True, reason="top_half", lower_bound_vs_cut=None
        )
    extras = 0
    for rank, hotkey in enumerate(ranked[n_top:], start=n_top + 1):
        lb = accuracy_gap_lower_bound(vectors[cut], vectors[hotkey])
        if lb > 0:
            advanced, reason = False, "separated"
        elif extras < MAX_EXTRA_ADVANCERS:  # ranked by mean already, so extras are chosen by mean
            advanced, reason = True, "not_separable"
            extras += 1
        else:
            advanced, reason = False, "not_separable_cap"
        rows[hotkey] = MinerAdvance(
            hotkey=hotkey, mean=_mean(vectors[hotkey]), rank=rank, advanced=advanced, reason=reason, lower_bound_vs_cut=lb
        )
    miners = [rows[h] for h in ranked]
    return AdvanceResult(miners=miners, advanced=[m.hotkey for m in miners if m.advanced], cut_hotkey=cut)


class FinalVerdict(BaseModel):
    passed: bool
    mean_gap: float  # challenger - boss
    lower_bound: float


def final_beats_boss(challenger_vec: list[float], boss_vec: list[float]) -> FinalVerdict:
    """Pass when the 99% lower bound of (challenger - boss) is above zero."""
    result = compare_paired_losses(
        boss_losses=[-x for x in boss_vec], challenger_losses=[-x for x in challenger_vec], rule=ACCURACY_RULE
    )
    return FinalVerdict(
        passed=result.mean_gap_lower_bound > 0 and result.mean_gap_nats > 0,
        mean_gap=result.mean_gap_nats,
        lower_bound=result.mean_gap_lower_bound,
    )
