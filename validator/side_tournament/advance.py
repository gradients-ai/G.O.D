"""Round advancement and the final gate of the Cascade tournament. Pure functions, no I/O.

A round's cut and ranking (decided 2027-01-02: "just make it top 9 with the score") are by the round's score alone: the
top ROUND_KEEP[round] advance, no paired test and no extra questions. Ties: the higher test mean (round 1: the IF test's
part of its 750 questions; later rounds and the final: the stage's own test split), then a draw seeded by the week's seed
(tie_draw: the stage pool's seed, secret until the tournament is completed, then published).

The boss handling keeps the paired test. Scores are accuracies (higher is better), one per-question vector per model
over the same question ids in the same order. validator.tournament.thresholds.compare_paired_losses is loss based: its
gap is boss_loss - challenger_loss, positive when the challenger is better. Passing the negated accuracies as the losses
makes that gap challenger_acc - boss_acc, so a positive gap and a positive bootstrap lower bound mean the "challenger" is
more accurate. The rule is a 99% one-sided bound with no dead zone and no point floor.
"""

import hashlib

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
# The field kept after each cascade round (decisions of 2027-01-02, stages.StageSpec.keep_after): 9 after round 1 (IF; the
# driver reviews them before round 2 and replaces a caught one by the next in the ranking), 3 after round 2 (maths: the
# three who play the code round). No boss plays a round. The final (code) has no cut: the first of its three is the
# challenger.
ROUND_KEEP: dict[int, int] = {item.round_number: item.keep_after for item in stages.CASCADE if item.keep_after is not None}
# Scores are compared at this many decimals, so two equal scores reached by different sums tie.
SCORE_DECIMALS = 12


class MinerAdvance(BaseModel):
    hotkey: str
    mean: float  # the round score
    test_mean: float  # the tie-break: the mean on the round's own test split
    rank: int  # 1 = best
    advanced: bool


class CutResult(BaseModel):
    """A round's cut: the top keep by score (rank), everyone when the field is at most keep."""

    miners: list[MinerAdvance]  # best first
    advanced: list[str]
    keep: int
    n_questions: int  # the questions each score is over (round 1: 750)
    runner_up: str | None  # with keep == 1: the 2nd (None in a field of one)


def tie_draw(seed: str, hotkey: str) -> str:
    """A model's place in the seeded draw that breaks a tie left by the score and the test mean (lower first)."""
    return hashlib.sha256(f"{seed}:tie:{hotkey}".encode()).hexdigest()


def rank(scores: dict[str, float], test_means: dict[str, float], seed: str) -> list[str]:
    """Hotkeys best first: by score, then by test mean (both higher first, compared at SCORE_DECIMALS), then tie_draw."""
    return sorted(
        scores,
        key=lambda h: (-round(scores[h], SCORE_DECIMALS), -round(test_means.get(h, 0.0), SCORE_DECIMALS), tie_draw(seed, h)),
    )


def cut_round(scores: dict[str, float], test_means: dict[str, float], keep: int, seed: str, n_questions: int = 0) -> CutResult:
    """The cut to the top keep by rank. A field of at most keep all advance. Raises ValueError for keep < 1 or no miner."""
    if keep < 1:
        raise ValueError(f"keep must be at least 1, got {keep}")
    if not scores:
        raise ValueError("No miners to rank")
    ranked = rank(scores, test_means, seed)
    miners = [
        MinerAdvance(hotkey=h, mean=scores[h], test_mean=test_means.get(h, 0.0), rank=i, advanced=i <= keep)
        for i, h in enumerate(ranked, start=1)
    ]
    runner_up = ranked[1] if keep == 1 and len(ranked) > 1 else None
    return CutResult(miners=miners, advanced=ranked[:keep], keep=keep, n_questions=n_questions, runner_up=runner_up)


def accuracy_gap_lower_bound(
    better_vec: list[float], worse_vec: list[float], confidence: float = ACCURACY_RULE.confidence
) -> float:
    """One-sided bootstrap lower bound of mean(better_vec - worse_vec) over the paired questions (99% by default)."""
    rule = ACCURACY_RULE.model_copy(update={"confidence": confidence})
    result = compare_paired_losses(boss_losses=[-x for x in worse_vec], challenger_losses=[-x for x in better_vec], rule=rule)
    return result.mean_gap_lower_bound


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
