"""An absolutely scored GRPO task against the boss, from stored results (round_results.text_task_head_to_head).

The scalar is the mean reward in [0, 1] and each side stores 1 - each prompt's mean sample score with an eval-set
fingerprint. The vectors pair only strictly: both present, the same length and both fingerprints present and equal. A
GRPO task scored within its batch stores no vectors and keeps the scalar rule of text_head_to_head.
"""

import uuid
from datetime import datetime

import numpy as np
import pytest

from core.models.reward_models import RewardFunction
from core.models.task_models import TaskType
from core.models.tournament_models import TournamentType
from validator.db.sql.submissions_and_scoring import StoredLosses
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.models import MinerResultsText
from validator.tasks.models import GrpoRawTask
from validator.tasks.models import evaluation_errors_are_never_the_miners
from validator.tasks.models import is_absolutely_scored_grpo
from validator.tournament import round_results
from validator.tournament.crown import HeadToHeadOutcome
from validator.tournament.task_reads import TaskReads


BOSS, CHALLENGER = EMISSION_BURN_HOTKEY, "5Challenger"
PROMPTS = 1000


def _grpo_task(**columns) -> GrpoRawTask:
    return GrpoRawTask(
        task_id=uuid.uuid4(),
        is_organic=False,
        status="success",
        model_id="org/base",
        ds="org/data",
        account_id=uuid.uuid4(),
        hours_to_complete=4.0,
        created_at=datetime(2026, 11, 10),
        field_prompt="prompt",
        reward_functions=[RewardFunction(reward_func="def f(completions, **kwargs):\n    return [1.0]", reward_weight=1.0)],
        **columns,
    )


ABSOLUTE = _grpo_task(field_rollouts="rollouts", field_sft="sft")
WITHIN_BATCH = _grpo_task()


def _scores(mean: float, seed: int, spread: float = 0.05) -> np.ndarray:
    """Per-prompt mean scores around ``mean`` with exactly that mean."""
    noise = np.random.default_rng(seed).normal(0.0, 1.0, PROMPTS)
    return mean + spread * (noise - noise.mean()) / noise.std()


def _reads(
    boss: np.ndarray | None,
    challenger: np.ndarray | None,
    boss_fingerprint: str | None = "fp",
    challenger_fingerprint: str | None = "fp",
    task_type: TaskType = TaskType.GRPOTASK,
) -> TaskReads:
    """Stored rows of the two sides; a None side has a scalar but no vector (the scalar is the vector's mean score)."""
    results, losses = [], {}
    for hotkey, scores, fingerprint in ((BOSS, boss, boss_fingerprint), (CHALLENGER, challenger, challenger_fingerprint)):
        results.append(
            MinerResultsText(
                hotkey=hotkey, test_loss=float(scores.mean()), synth_loss=float(scores.mean()), is_finetune=True,
                task_type=task_type,
            )
        )  # fmt: skip
        losses[hotkey] = StoredLosses(losses=list(1.0 - scores), fingerprint=fingerprint)
    return TaskReads(results=results, statuses={}, losses=losses, eval_gpus={}, references={})


async def _head_to_head(task, reads: TaskReads):
    return await round_results.text_task_head_to_head("t", "round 3", task, CHALLENGER, None, reads)


def test_the_task_predicate_is_the_absolute_scoring_one():
    assert is_absolutely_scored_grpo(ABSOLUTE) and is_absolutely_scored_grpo(_grpo_task(field_sft="sft"))
    assert not is_absolutely_scored_grpo(WITHIN_BATCH)
    assert evaluation_errors_are_never_the_miners(ABSOLUTE) and not evaluation_errors_are_never_the_miners(WITHIN_BATCH)


@pytest.mark.asyncio
async def test_an_absolutely_scored_task_takes_the_paired_pass_rate_rule():
    result = await _head_to_head(ABSOLUTE, _reads(_scores(0.50, 1), _scores(0.53, 2)))

    assert result.outcome == HeadToHeadOutcome.WIN
    assert result.paired.unit == "pass_rate" and result.paired.mean_gap_nats == pytest.approx(0.03)
    assert result.boss_score == pytest.approx(0.50) and result.challenger_score == pytest.approx(0.53)
    assert result.deficit_unit == "points" and result.improvement == pytest.approx(0.03)


@pytest.mark.asyncio
async def test_the_boss_passing_the_swapped_test_is_beyond():
    result = await _head_to_head(ABSOLUTE, _reads(_scores(0.53, 1), _scores(0.50, 2)))

    assert result.outcome == HeadToHeadOutcome.BEYOND and "the boss takes it" in result.reason


@pytest.mark.asyncio
async def test_a_gap_neither_side_clears_is_within():
    # Half a point apart: below the one-point floor both ways.
    behind = await _head_to_head(ABSOLUTE, _reads(_scores(0.505, 1), _scores(0.50, 2)))
    ahead = await _head_to_head(ABSOLUTE, _reads(_scores(0.50, 1), _scores(0.505, 2)))

    assert behind.outcome == HeadToHeadOutcome.WITHIN_LARGER and ahead.outcome == HeadToHeadOutcome.WITHIN_SMALLER


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fingerprints",
    [(None, "fp"), ("fp", None), (None, None), ("fp-a", "fp-b")],
    ids=["no boss fingerprint", "no challenger fingerprint", "neither", "mismatch"],
)
@pytest.mark.parametrize(
    "challenger, outcome",
    [
        (0.60, HeadToHeadOutcome.WITHIN_SMALLER),  # far ahead, never a win unpaired
        (0.48, HeadToHeadOutcome.WITHIN_LARGER),  # two points behind, the allowance
        (0.47, HeadToHeadOutcome.BEYOND),
    ],
)
async def test_without_a_strict_pair_it_is_unpairable_with_the_two_point_allowance(fingerprints, challenger, outcome):
    result = await _head_to_head(ABSOLUTE, _reads(_scores(0.50, 1), _scores(challenger, 2), *fingerprints))

    assert result.outcome == outcome and result.paired is None and "no pairable" in result.reason


@pytest.mark.asyncio
async def test_vectors_of_different_lengths_are_unpairable():
    reads = _reads(_scores(0.50, 1), _scores(0.60, 2))
    reads.losses[CHALLENGER] = StoredLosses(losses=reads.losses[CHALLENGER].losses[:-1], fingerprint="fp")

    result = await _head_to_head(ABSOLUTE, reads)

    assert result.outcome == HeadToHeadOutcome.WITHIN_SMALLER and result.paired is None


@pytest.mark.asyncio
async def test_a_task_scored_within_its_batch_keeps_the_scalar_rule():
    # No per-prompt rule: 1% better on the scalar alone is a win, with or without vectors, and the deficit is relative.
    win = await _head_to_head(WITHIN_BATCH, _reads(_scores(0.50, 1), _scores(0.505, 2)))
    behind = await _head_to_head(WITHIN_BATCH, _reads(_scores(0.50, 1), _scores(0.497, 2)))

    assert win.outcome == HeadToHeadOutcome.WIN and win.paired is None and win.deficit_unit == "relative"
    assert behind.outcome == HeadToHeadOutcome.WITHIN_LARGER and behind.deficit == pytest.approx(0.006)


@pytest.mark.asyncio
async def test_the_round_dispatch_hands_the_task_to_the_rule():
    reads = _reads(_scores(0.50, 1), _scores(0.53, 2))

    result = await round_results._task_head_to_head(TournamentType.TEXT, "t", "round 3", ABSOLUTE, CHALLENGER, None, reads)

    assert result.is_win and result.paired.unit == "pass_rate"


@pytest.mark.asyncio
async def test_the_boss_comparisons_of_a_round_report_the_pass_rate_comparison(monkeypatch):
    reads = _reads(_scores(0.50, 1), _scores(0.53, 2))

    async def load(task_id, task_type, db):
        return reads

    monkeypatch.setattr(round_results, "load_task_reads", load)
    tournament = round_results.TournamentData(tournament_id="tourn", tournament_type=TournamentType.TEXT)

    (compared,) = await round_results.round_task_boss_comparisons(tournament, "t", ABSOLUTE, [BOSS, CHALLENGER], None)

    assert compared.hotkey == CHALLENGER and compared.outcome == "win" and compared.paired.unit == "pass_rate"
