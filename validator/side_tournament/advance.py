"""Round advancement and the final gate of the affine-answers side tournament. Pure functions, no I/O.

Scores are accuracies (higher is better), one per-question vector per miner over the same question ids in the same order.
validator.tournament.thresholds.compare_paired_losses is loss based: its gap is boss_loss - challenger_loss, positive when
the challenger is better. Passing the negated accuracies as the losses makes that gap challenger_acc - boss_acc, so a
positive gap and a positive bootstrap lower bound mean the "challenger" is more accurate. The rule is a 99% one-sided bound
with no dead zone and no point floor; a round's cut runs it at a per-look level (look_confidence).
"""

from typing import Literal

from pydantic import BaseModel

import validator.tournament.constants as t_cst
from validator.side_tournament import stages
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
# The field kept after each cascade round (decisions of 2027-01-01, stages.StageSpec.keep_after): 4 after round 1 (IF), 1
# after round 2 (maths: the challenger of the final; the runner-up is recorded as 2nd). The boss is not in the cut: it plays
# every round as an entrant (driver). The final (code) has no cut.
ROUND_KEEP: dict[int, int] = {item.round_number: item.keep_after for item in stages.CASCADE if item.keep_after is not None}
# The chance of a wrong cut, over every look of one round (looks: see look_confidence).
CUT_FAMILY_ERROR = 1.0 - ACCURACY_RULE.confidence

CutStatus = Literal["no_test", "decided", "undecided", "by_mean"]


def look_confidence(max_looks: int, family_error: float = CUT_FAMILY_ERROR) -> float:
    """The one-sided confidence of each look at a cut when the round may be looked at up to max_looks times.

    An undecided cut adds questions and tests again on all of them, so one round can be tested several times; stopping at
    the first look that separates would make a wrong cut more likely than family_error. Bonferroni: each look runs at
    1 - family_error / max_looks, so the chance that any look separates two equal miners stays at most family_error
    (about 1% overall). max_looks is fixed per round before its first look (extensions.max_looks), never by how many looks
    were actually needed, so the level does not move between looks."""
    if max_looks < 1:
        raise ValueError(f"max_looks must be at least 1, got {max_looks}")
    if not 0.0 < family_error < 1.0:
        raise ValueError(f"family_error must be in (0, 1), got {family_error}")
    return 1.0 - family_error / max_looks


class MinerAdvance(BaseModel):
    hotkey: str
    mean: float
    rank: int  # 1 = best mean
    advanced: bool


class CutResult(BaseModel):
    """One look at a round's cut. status:
    no_test    the field is already at most keep: everyone advances, nothing is tested;
    decided    the paired test separates the last kept miner from the first dropped one: the top keep advance;
    undecided  it does not, and more questions may still be added: nobody advances yet (advanced is empty);
    by_mean    it does not and no question is left to add: the top keep by mean advance anyway."""

    miners: list[MinerAdvance]  # best mean first
    advanced: list[str]
    keep: int
    status: CutStatus
    confidence: float | None  # the per-look confidence used; None when nothing was tested
    lower_bound: float | None  # one-sided lower bound of mean(last kept - first dropped); None when nothing was tested
    n_questions: int
    runner_up: str | None  # with keep == 1: the 2nd by mean (None in a field of one)

    @property
    def decided(self) -> bool:
        return self.status != "undecided"


def accuracy_gap_lower_bound(
    better_vec: list[float], worse_vec: list[float], confidence: float = ACCURACY_RULE.confidence
) -> float:
    """One-sided bootstrap lower bound of mean(better_vec - worse_vec) over the paired questions (99% by default)."""
    rule = ACCURACY_RULE.model_copy(update={"confidence": confidence})
    result = compare_paired_losses(boss_losses=[-x for x in worse_vec], challenger_losses=[-x for x in better_vec], rule=rule)
    return result.mean_gap_lower_bound


def _mean(vec: list[float]) -> float:
    return sum(vec) / len(vec) if vec else 0.0


def cut_round(vectors: dict[str, list[float]], keep: int, confidence: float, last_look: bool) -> CutResult:
    """One look at the cut to the top keep by mean accuracy (ties by hotkey).

    The cut is decided when the paired one-sided lower bound (at confidence) of mean(last kept - first dropped) is above 0.
    When it is not and last_look is False the result is undecided and nobody advances: the caller adds questions and looks
    again. On the last look the top keep by mean advance even without separation. A field of at most keep all advance
    with no test (a round 3 field of one wins)."""
    if keep < 1:
        raise ValueError(f"keep must be at least 1, got {keep}")
    if not vectors:
        raise ValueError("No miners to rank")
    sizes = {len(v) for v in vectors.values()}
    if len(sizes) != 1:
        raise ValueError(f"Per-question vectors must have equal length, got {sorted(sizes)}")
    n_questions = next(iter(sizes))
    ranked = sorted(vectors, key=lambda h: (-_mean(vectors[h]), h))
    runner_up = ranked[1] if keep == 1 and len(ranked) > 1 else None

    def result(n_advanced: int, status: CutStatus, lower_bound: float | None, tested: bool) -> CutResult:
        miners = [
            MinerAdvance(hotkey=h, mean=_mean(vectors[h]), rank=rank, advanced=rank <= n_advanced)
            for rank, h in enumerate(ranked, start=1)
        ]
        return CutResult(
            miners=miners,
            advanced=ranked[:n_advanced],
            keep=keep,
            status=status,
            confidence=confidence if tested else None,
            lower_bound=lower_bound,
            n_questions=n_questions,
            runner_up=runner_up,
        )

    if len(ranked) <= keep:
        return result(len(ranked), "no_test", None, tested=False)
    lower_bound = accuracy_gap_lower_bound(vectors[ranked[keep - 1]], vectors[ranked[keep]], confidence)
    if lower_bound > 0:
        return result(keep, "decided", lower_bound, tested=True)
    if last_look:
        return result(keep, "by_mean", lower_bound, tested=True)
    return result(0, "undecided", lower_bound, tested=True)


class FinalVerdict(BaseModel):  # also each round's head-to-head against the boss (driver.boss_head_to_heads)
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
