import asyncio
import math
from collections import Counter
from collections.abc import Callable
from itertools import permutations
from typing import Any

import numpy as np
from pydantic import BaseModel

from core.logging import get_logger
from core.models.task_models import QUANT_TASK_TYPES
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from core.models.task_models import higher_is_better
from validator.app.config import Config
from validator.db.database import PSQLDB
from validator.db.sql.submissions_and_scoring import get_eligible_hotkeys_for_task
from validator.db.sql.submissions_and_scoring import get_per_example_losses
from validator.db.sql.submissions_and_scoring import get_task_winner
from validator.db.sql.task_failure_reviews import get_task_failure_review
from validator.db.sql.tasks import count_hotkeys_assigned_to_task
from validator.db.sql.tasks import get_nodes_assigned_to_task
from validator.db.sql.tasks import get_task
from validator.db.sql.tournament_seeds import boss_compression_entry_failed
from validator.db.sql.tournament_seeds import boss_side_seed_failure
from validator.db.sql.tournament_seeds import get_seed_task_by_task_id
from validator.db.sql.tournament_seeds import is_seeded_text_tournament
from validator.db.sql.tournaments import get_tournament
from validator.db.sql.tournaments import get_tournament_group_members
from validator.db.sql.tournaments import get_tournament_pairs
from validator.db.sql.tournaments import get_tournament_rounds
from validator.db.sql.tournaments import get_tournament_tasks
from validator.db.sql.tournaments import get_training_row_ages_for_task
from validator.db.sql.tournaments import get_training_status_for_task
from validator.db.sql.tournaments import get_training_status_for_task_and_hotkeys
from validator.db.sql.tournaments import is_planned_image_tournament
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.models import MinerResults
from validator.scoring.models import MinerResultsText
from validator.scoring.quant_ranking import QuantReferenceUnavailable
from validator.scoring.tasks import calculate_miner_ranking_and_scores
from validator.tasks.models import AnyTypeTask
from validator.tasks.models import is_absolutely_scored_grpo
from validator.tournament import constants as t_cst
from validator.tournament.boss_round_order import BossRoundTask
from validator.tournament.boss_round_order import BossRoundTurn
from validator.tournament.crown import CrownVerdict
from validator.tournament.crown import HeadToHead
from validator.tournament.crown import HeadToHeadOutcome
from validator.tournament.crown import crown_verdict
from validator.tournament.crown import fixed_head_to_head
from validator.tournament.crown import freeform_head_to_head
from validator.tournament.crown import grpo_head_to_head
from validator.tournament.crown import image_head_to_head
from validator.tournament.crown import is_unpairable
from validator.tournament.crown import is_valid_score
from validator.tournament.crown import text_head_to_head
from validator.tournament.crown import text_needs_paired_test
from validator.tournament.gpu_requirements import get_task_gpu_requirement
from validator.tournament.models import ANY_BOSS_ROUND_SEED_ROLES
from validator.tournament.models import TEXT_SEED_ROLES
from validator.tournament.models import BossComparison
from validator.tournament.models import BossRoundDrawResolution
from validator.tournament.models import BossRoundTaskVerdict
from validator.tournament.models import ContinuousSftLineageOutcome
from validator.tournament.models import EmptyScoreGroup
from validator.tournament.models import FirstTwoRoundRanks
from validator.tournament.models import GpuRequirement
from validator.tournament.models import GroupMatchStanding
from validator.tournament.models import ImageRoundSpec
from validator.tournament.models import MatchRanking
from validator.tournament.models import PairedLossComparison
from validator.tournament.models import Round3ViabilityVerdict
from validator.tournament.models import RoundOutcome
from validator.tournament.models import RoundRanks
from validator.tournament.models import RoundType
from validator.tournament.models import TaskFailureReviewStatus
from validator.tournament.models import TextRoundSpec
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentResultsWithWinners
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentRoundRanks
from validator.tournament.models import TournamentTask
from validator.tournament.models import TournamentType
from validator.tournament.models import TrainingStatus
from validator.tournament.task_creator import is_text_big_task
from validator.tournament.task_reads import TaskReads
from validator.tournament.task_reads import load_task_reads
from validator.tournament.task_results import get_hotkeys_with_stored_verdict
from validator.tournament.task_results import get_task_results_for_ranking
from validator.tournament.thresholds import PASS_RATE_RULE
from validator.tournament.thresholds import challenger_beats_boss
from validator.tournament.thresholds import challenger_takes_paired_task
from validator.tournament.thresholds import challenger_within_paired_allowed_loss
from validator.tournament.thresholds import compare_paired_losses
from validator.tournament.thresholds import compare_paired_losses_swapped
from validator.tournament.thresholds import paired_head_to_head_winner
from validator.tournament.thresholds import quant_challenger_beats_boss
from validator.tournament.thresholds import quant_challenger_takes_fixed_boss_task
from validator.tournament.thresholds import sku_aligned_losses
from validator.tournament.thresholds import update_threshold_adjusted_quality_scores_for_task


logger = get_logger(__name__)


def get_real_winner_hotkey(winner_hotkey: str | None, base_winner_hotkey: str | None) -> str | None:
    """
    Get the real hotkey of the tournament winner.

    If winner_hotkey is EMISSION_BURN_HOTKEY (defending champion defended),
    returns base_winner_hotkey (the real defending champion's hotkey).
    Otherwise returns winner_hotkey.

    This is needed because when a defending champion successfully defends,
    winner_hotkey is set to EMISSION_BURN_HOTKEY as a placeholder, and
    base_winner_hotkey contains their actual hotkey.

    Args:
        winner_hotkey: The tournament's winner_hotkey field
        base_winner_hotkey: The tournament's base_winner_hotkey field (defending champion snapshot)

    Returns:
        Real winner's hotkey, or None if no winner
    """
    if not winner_hotkey:
        return None

    if winner_hotkey == EMISSION_BURN_HOTKEY and base_winner_hotkey:
        return base_winner_hotkey

    return winner_hotkey

def get_real_tournament_winner(tournament: TournamentData | TournamentResultsWithWinners | None) -> str | None:
    """
    Get the real tournament winner hotkey, accounting for EMISSION_BURN_HOTKEY.

    When a defending champion wins, winner_hotkey is set to EMISSION_BURN_HOTKEY,
    and the actual winner hotkey is stored in base_winner_hotkey.
    """
    if not tournament:
        return None
    return get_real_winner_hotkey(tournament.winner_hotkey, tournament.base_winner_hotkey)

def did_winner_change(previous_tournament: TournamentData | None, latest_tournament: TournamentData) -> bool:
    """
    Determine if the tournament winner changed between two tournaments.

    Returns True if:
    - No previous tournament exists (first tournament)
    - Latest winner is a real hotkey (not EMISSION_BURN_HOTKEY)

    Returns:
        True if winner should be treated as a new winner, False if defending champion won via placeholder
    """
    if not previous_tournament:
        return True

    # EMISSION_BURN_HOTKEY explicitly marks a defending champion win.
    # Any real hotkey winner should be treated as "new winner" for fresh perf diff calc,
    # even if it's the same hotkey as a previous tournament.
    if latest_tournament.winner_hotkey != EMISSION_BURN_HOTKEY:
        return True

    return False

async def _resolve_boss_round_task_winner(
    task_id,
    task_object,
    boss_hotkey: str,
    opponent_hotkey: str,
    boss_loss: float,
    opponent_loss: float,
    threshold_percentage: float,
    psql_db: PSQLDB,
) -> BossRoundTaskVerdict:
    """Decide one boss-round task, preferring the paired per-example comparison.

    ``decided_by`` describes what decided it, for the persisted score_reason, and is None when the
    relative margin decided it (the caller's default wording already says that). ``is_draw`` marks
    the task as carrying no result at all, which excludes it from the dethrone tally.

    Instruct and DPO losses are log-likelihoods, where a relative margin is the wrong scale and a
    scalar mean cannot separate a real win from held-out sampling noise. Where both sides have
    per-example vectors those are compared example by example; everything else (GRPO, env, and any
    task evaluated before the evaluators emitted vectors) keeps the relative margin.
    """
    if task_object.task_type in QUANT_TASK_TYPES:
        return await _resolve_quant_boss_round_task_winner(
            task_id, task_object, boss_hotkey, opponent_hotkey, boss_loss, opponent_loss, threshold_percentage, psql_db
        )

    higher_is_better = task_object.task_type in (TaskType.GRPOTASK, TaskType.ENVIRONMENTTASK)

    if task_object.task_type in t_cst.PAIRED_BOSS_ROUND_TASK_TYPES:
        boss_losses, boss_fingerprint = await get_per_example_losses(task_id, boss_hotkey, psql_db)
        opponent_losses, opponent_fingerprint = await get_per_example_losses(task_id, opponent_hotkey, psql_db)

        fingerprints_disagree = (
            boss_fingerprint is not None and opponent_fingerprint is not None and boss_fingerprint != opponent_fingerprint
        )
        if boss_losses is None or opponent_losses is None:
            # Nothing was emitted: pre-existing tasks, the rollout window, or an eval-time vector
            # failure (see EvaluationResultText.per_example_losses_failed). Falling back keeps
            # the round resolvable, but paired significance is unavailable.
            missing = "boss" if boss_losses is None else "challenger"
            logger.warning(
                f"Boss round task {task_id}: no per-example losses for {missing} "
                f"(absent or extraction failed at eval) - falling back to the "
                f"{threshold_percentage * 100:.1f}% margin"
            )
        elif fingerprints_disagree or len(boss_losses) != len(opponent_losses):
            # Vectors exist but cannot be paired. The eval row set is a function of the candidate
            # model's max_position_embeddings, so the two models were scored on different data and
            # no comparison between them is valid. Resolved as not a win rather than falling back
            # to a comparison of two means taken over different example sets.
            logger.error(
                f"Boss round task {task_id}: per-example vectors present but not pairable "
                f"(boss_fingerprint={boss_fingerprint} challenger_fingerprint={opponent_fingerprint} "
                f"boss_n={len(boss_losses)} challenger_n={len(opponent_losses)}) - not counted as a win"
            )
            return BossRoundTaskVerdict(winner_hotkey=boss_hotkey, decided_by="unpairable per-example vectors")
        else:
            comparison = compare_paired_losses(boss_losses, opponent_losses)
            # Logged whether the challenger won or lost: the observed win rate across real boss
            # rounds is the only data that can calibrate BOSS_ROUND_MIN_WIN_RATE.
            logger.info(
                f"BOSS_ROUND_PAIRED task={task_id} type={task_object.task_type} "
                f"challenger_won={comparison.challenger_won} draw={comparison.is_draw} "
                f"win_rate={comparison.win_rate:.4f} win_rate_lb={comparison.win_rate_lower_bound:.4f} "
                f"mean_gap_nats={comparison.mean_gap_nats:.6f} mean_gap_lb={comparison.mean_gap_lower_bound:.6f} "
                f"decided={comparison.n_decided}/{comparison.n_examples} "
                f"required_win_rate={t_cst.BOSS_ROUND_MIN_WIN_RATE} "
                f"required_mean_gap={t_cst.BOSS_ROUND_MIN_MEAN_GAP_NATS} :: {comparison.reason}"
            )
            challenger_won, verdict_reason = challenger_takes_paired_task(comparison, boss_loss, opponent_loss)
            if not challenger_won:
                logger.info(f"Boss round task {task_id}: {verdict_reason}")
            # A draw carries no result. The defender is named so the persisted score row has a
            # holder, but is_draw takes the task out of the dethrone tally entirely and earns the
            # round an extra task in its place - nothing here separated the two models, and that is
            # a fact about the dataset rather than about the challenger.
            if comparison.is_draw:
                return BossRoundTaskVerdict(
                    winner_hotkey=boss_hotkey, decided_by=f"a draw ({verdict_reason})", is_draw=True
                )
            return BossRoundTaskVerdict(
                winner_hotkey=(opponent_hotkey if challenger_won else boss_hotkey),
                decided_by=f"per-example win rate ({verdict_reason})",
            )

    task_winner = (
        opponent_hotkey
        if challenger_beats_boss(boss_loss, opponent_loss, higher_is_better, threshold_percentage)
        else boss_hotkey
    )
    direction = "higher is better" if higher_is_better else "lower is better"
    winner_label = "opponent" if task_winner == opponent_hotkey else "boss"
    logger.info(
        f"{task_object.task_type} task ({direction}): {winner_label} wins at {threshold_percentage * 100:.1f}% "
        f"margin (boss={boss_loss:.6f}, opponent={opponent_loss:.6f})"
    )
    return BossRoundTaskVerdict(winner_hotkey=task_winner)


def _log_paired_comparison(task_id, task_type: TaskType, comparison: PairedLossComparison) -> None:
    logger.info(
        f"BOSS_ROUND_PAIRED task={task_id} type={task_type} unit={comparison.unit} "
        f"challenger_won={comparison.challenger_won} draw={comparison.is_draw} "
        f"win_rate={comparison.win_rate:.4f} win_rate_lb={comparison.win_rate_lower_bound:.4f} "
        f"mean_gap_nats={comparison.mean_gap_nats:.6f} mean_gap_lb={comparison.mean_gap_lower_bound:.6f} "
        f"decided={comparison.n_decided}/{comparison.n_examples} "
        f"required_win_rate={comparison.required_win_rate} "
        f"required_mean_gap={comparison.required_mean_gap_nats} :: {comparison.reason}"
    )


def _paired_verdict(
    task_id,
    comparison: PairedLossComparison,
    challenger_won: bool,
    verdict_reason: str,
    boss_hotkey: str,
    opponent_hotkey: str,
    within_allowed_loss: bool = False,
) -> BossRoundTaskVerdict:
    if not challenger_won:
        logger.info(f"Boss round task {task_id}: {verdict_reason}")
    # A draw goes to the defender, who holds the persisted score row; for quant it is simply not a win.
    if comparison.is_draw:
        return BossRoundTaskVerdict(
            winner_hotkey=boss_hotkey,
            decided_by=f"a draw ({verdict_reason})",
            is_draw=True,
            challenger_within_allowed_loss=True,
        )
    return BossRoundTaskVerdict(
        winner_hotkey=(opponent_hotkey if challenger_won else boss_hotkey),
        decided_by=f"per-example win rate ({verdict_reason})",
        challenger_within_allowed_loss=within_allowed_loss and not challenger_won,
    )


async def _resolve_quant_boss_round_task_winner(
    task_id,
    task_object,
    boss_hotkey: str,
    opponent_hotkey: str,
    boss_loss: float,
    opponent_loss: float,
    threshold_percentage: float,
    psql_db: PSQLDB,
) -> BossRoundTaskVerdict:
    """Decide one quant boss-round task on the scalar and per-example losses (the freeform slot is decided separately).

    ``decided_by`` describes what decided it, for the persisted score_reason, and is None when the relative margin
    decided it. ``is_draw`` marks a task nothing separated; it goes to the boss and is not a win for the challenger.

    Fixed quant losses are log-likelihoods, where a relative margin is the wrong scale and a scalar mean cannot
    separate a real win from held-out sampling noise: where both sides have per-example vectors those are compared
    example by example, the challenger's aligned onto the boss's SKU, and the challenger must also be
    QUANT_FIXED_BOSS_MIN_IMPROVEMENT better on the scalar. A fixed task where either side has no vector, or the vectors
    cannot be paired, stays with the boss. Only a task that is not a fixed one is decided on the relative margin.
    """
    if task_object.task_type == TaskType.QUANTFIXEDTASK:
        boss_losses, boss_fingerprint = await get_per_example_losses(task_id, boss_hotkey, psql_db)
        opponent_losses, opponent_fingerprint = await get_per_example_losses(task_id, opponent_hotkey, psql_db)

        fingerprints_disagree = (
            boss_fingerprint is not None and opponent_fingerprint is not None and boss_fingerprint != opponent_fingerprint
        )
        if boss_losses is None or opponent_losses is None:
            # A boss entry that is a scored fail (a non-finite loss) has no vector by nature: a challenger with a valid
            # loss takes the task, as it takes any task the boss failed.
            if not math.isfinite(boss_loss) and math.isfinite(opponent_loss):
                logger.info(f"Boss round task {task_id}: the boss's entry is a scored fail, the challenger takes the task")
                return BossRoundTaskVerdict(winner_hotkey=opponent_hotkey, decided_by="the boss's entry is a scored fail")
            # The paired test is part of the rule: without both vectors it cannot be run, so the boss keeps the task.
            missing = "boss" if boss_losses is None else "challenger"
            logger.error(
                f"Boss round task {task_id}: no per-example losses for {missing} "
                f"(absent or extraction failed at eval) - not counted as a win"
            )
            return BossRoundTaskVerdict(winner_hotkey=boss_hotkey, decided_by="no per-example losses to pair")
        elif fingerprints_disagree or len(boss_losses) != len(opponent_losses):
            logger.error(
                f"Boss round task {task_id}: per-example vectors present but not pairable "
                f"(boss_fingerprint={boss_fingerprint} challenger_fingerprint={opponent_fingerprint} "
                f"boss_n={len(boss_losses)} challenger_n={len(opponent_losses)}) - not counted as a win"
            )
            return BossRoundTaskVerdict(winner_hotkey=boss_hotkey, decided_by="unpairable per-example vectors")
        else:
            # A quant challenger scored on another SKU is compared on the boss's SKU scale; the scalars
            # (adjusted_loss) are already normalised by each side's own SKU reference.
            try:
                opponent_losses = await sku_aligned_losses(
                    task_object.task_type,
                    task_id,
                    boss_hotkey,
                    opponent_hotkey,
                    opponent_losses,
                    psql_db,
                    task_object.training_start_point,
                )
            except QuantReferenceUnavailable as e:
                logger.error(f"Boss round task {task_id}: {e} - not counted as a win")
                return BossRoundTaskVerdict(winner_hotkey=boss_hotkey, decided_by="no same-SKU reference to pair on")
            comparison = compare_paired_losses(boss_losses, opponent_losses)
            _log_paired_comparison(task_id, task_object.task_type, comparison)
            challenger_won, verdict_reason = quant_challenger_takes_fixed_boss_task(comparison, boss_loss, opponent_loss)
            within = False
            if not challenger_won and not comparison.is_draw:
                within, swapped = await asyncio.to_thread(
                    challenger_within_paired_allowed_loss, boss_losses, opponent_losses, boss_loss, opponent_loss
                )
                logger.info(
                    f"BOSS_ROUND_ALLOWED_LOSS task={task_id} within={within} boss_example_wins_swapped="
                    f"{swapped.challenger_example_wins} win_rate_lb={swapped.win_rate_lower_bound:.4f} "
                    f"mean_gap_lb={swapped.mean_gap_lower_bound:.6f} :: {swapped.reason}"
                )
            return _paired_verdict(
                task_id, comparison, challenger_won, verdict_reason, boss_hotkey, opponent_hotkey, within
            )

    task_winner = (
        opponent_hotkey
        if quant_challenger_beats_boss(boss_loss, opponent_loss, threshold_percentage)
        else boss_hotkey
    )
    winner_label = "opponent" if task_winner == opponent_hotkey else "boss"
    logger.info(
        f"{task_object.task_type} task (lower is better): {winner_label} wins at {threshold_percentage * 100:.1f}% "
        f"margin (boss={boss_loss:.6f}, opponent={opponent_loss:.6f})"
    )
    return BossRoundTaskVerdict(winner_hotkey=task_winner)


def determine_boss_round_winner(
    task_winners: list[str],
    boss_hotkey: str,
    tournament_type: TournamentType,
    continuous_sft_outcomes: list[ContinuousSftLineageOutcome] | None = None,
    expected_task_count: int | None = None,
) -> str:
    """
    Determine the winner of a boss round based on task results and tournament type.

    Args:
        task_winners: List of hotkeys that won each task in the boss round. Drawn tasks are not in
            here - nothing separated the two models on them, so they carry no result.
        boss_hotkey: The defending champion's hotkey
        tournament_type: Type of tournament (TEXT or IMAGE; a quant boss round is decided by the crown rule)
        continuous_sft_outcomes: How each continuous-SFT lineage in the round went. When non-empty
            (text boss round) the challenger must satisfy EVERY one to dethrone, on top of the
            overall threshold. Satisfied means won it *or* drew it — a draw is the task failing to
            separate the two models rather than the challenger failing to beat the boss, and should
            not cost the crown. A loss, or no result at all, blocks. Empty (image) leaves it off.
        expected_task_count: The size the boss round was built to. Sets the bar when draws left
            fewer decided tasks than that, so an undecidable task never *lowers* what it takes to
            dethrone — a challenger with two dead tasks must sweep the four that worked rather than
            getting in on three. Defaults to however many tasks actually decided.

    Returns:
        Hotkey of the boss round winner
    """
    if not task_winners:
        logger.error("No valid task winners found in boss round - all tasks failed to determine winners")
        logger.info(f"Defaulting to boss as winner due to evaluation failures: {boss_hotkey}")
        return boss_hotkey

    # Count wins for each contestant
    win_counts = Counter(task_winners)
    total_tasks = len(task_winners)

    # Find the opponent (non-boss hotkey)
    opponent_hotkey = None
    for hotkey in win_counts.keys():
        if hotkey != boss_hotkey:
            opponent_hotkey = hotkey
            break

    opponent_wins = win_counts.get(opponent_hotkey, 0) if opponent_hotkey else 0

    # Both IMAGE and TEXT tournaments: challenger may lose at most one boss-round task. Each task
    # requires beating the boss by BOSS_ROUND_WIN_MARGIN. Measured against the round's built size
    # rather than the decided count so draws cannot slide the bar downward - they take a task out of
    # the numerator, and the challenger has to make it up on the ones that did decide.
    #
    # Clamped to the decided count, because the built size can exceed it once draws outlive their
    # single decider batch: 3 decided against a built size of 5 asked for 4 wins out of 3, which no
    # challenger could ever satisfy - a bar meant to stop draws helping the challenger had turned
    # into draws guaranteeing the boss. Sweeping every task that measured anything is always enough.
    unclamped_required = max(1, max(total_tasks, expected_task_count or 0) - 1)
    required_wins = min(unclamped_required, total_tasks)
    if unclamped_required > total_tasks:
        logger.warning(
            f"Boss round has only {total_tasks} decided task(s) against a built size of "
            f"{expected_task_count}; requiring a sweep of all {total_tasks} rather than an "
            f"unreachable {unclamped_required}. This round measured very little - worth a look at "
            f"whether the tie dead zone is too wide for the datasets being drawn."
        )

    # Continuous-SFT gate: challenger must satisfy EVERY lineage; only enforced when there are any.
    # Held per lineage rather than counted per task so that dropping a drawn lineage can never take
    # the total to zero and switch the strictest rule in the tournament off - a lineage stays in its
    # own gate whatever happened to it, and what varies is only whether it is satisfied.
    outcomes = continuous_sft_outcomes or []
    num_continuous_sft_tasks = len(outcomes)
    challenger_continuous_wins = sum(1 for outcome in outcomes if outcome.satisfied_by(opponent_hotkey))
    continuous_sft_ok = challenger_continuous_wins == num_continuous_sft_tasks
    for outcome in outcomes:
        if not outcome.satisfied_by(opponent_hotkey):
            logger.info(
                f"Continuous-SFT lineage {outcome.lineage} not satisfied: "
                f"winner={outcome.winner_hotkey} is_draw={outcome.is_draw}"
            )

    if opponent_hotkey and opponent_wins >= required_wins and continuous_sft_ok:
        logger.info(
            f"{tournament_type.value} tournament: Challenger wins boss round comprehensively: "
            f"{opponent_wins}/{total_tasks} tasks won (required {required_wins})"
            + (
                f", won all {num_continuous_sft_tasks} continuous-SFT tasks"
                if num_continuous_sft_tasks > 0
                else ""
            )
        )
        return opponent_hotkey
    else:
        boss_wins = win_counts.get(boss_hotkey, 0)
        if opponent_hotkey and opponent_wins >= required_wins and not continuous_sft_ok:
            logger.info(
                f"{tournament_type.value} tournament: Boss retains title - challenger won "
                f"{opponent_wins}/{total_tasks} tasks but only {challenger_continuous_wins}/"
                f"{num_continuous_sft_tasks} continuous-SFT tasks (must win ALL to dethrone)"
            )
        elif opponent_hotkey:
            logger.info(
                f"{tournament_type.value} tournament: Boss retains title - challenger won "
                f"{opponent_wins}/{total_tasks} tasks (requires {required_wins}/{total_tasks} to dethrone), "
                f"boss won {boss_wins}/{total_tasks}"
            )
        else:
            logger.info(f"{tournament_type.value} tournament: Boss retains title by default")
        return boss_hotkey

async def _resolve_knockout_task_winner(task: TournamentTask, psql_db: PSQLDB) -> str | None:
    """Decide one knockout task, preferring per-example win rate over the mean loss.

    A knockout is a straight head to head between two competitors, so the winner is whichever won
    more of the examples both were scored on. Falls back to the mean-loss ranking when the task is
    not a paired type, when either side has no vector, or when the two vectors cannot be lined up.
    """
    task_object = await get_task(task.task_id, psql_db)
    if task_object is not None and task_object.task_type == TaskType.QUANTFIXEDTASK:
        return await _resolve_quant_knockout_task_winner(task, task_object, psql_db)
    if task_object is None or task_object.task_type not in t_cst.PAIRED_BOSS_ROUND_TASK_TYPES:
        return await get_task_winner(task.task_id, psql_db)

    # Eligibility comes from the PERSISTED quality score, which is what get_task_winner used and
    # what carries SCORE_PENALTY for a submission rejected as a non-finetune. It cannot come from
    # the results themselves: get_task_results_for_ranking hardcodes is_finetune=True, and the
    # scores calculate_miner_ranking_and_scores recomputes award only the rank-1 miner - a score>0
    # filter on those would drop the runner-up of every two-way contest and kill this path.
    eligible = await get_eligible_hotkeys_for_task(task.task_id, psql_db)
    ranked = [
        result
        for result in calculate_miner_ranking_and_scores(await get_task_results_for_ranking(task.task_id, psql_db))
        if result.hotkey in eligible and not np.isnan(result.test_loss)
    ]
    if len(ranked) != 2:
        # Byes, failed evaluations and anything that is not a clean two-way contest.
        return await get_task_winner(task.task_id, psql_db)

    # Sorted, not left in DB row order: paired_head_to_head_winner breaks an exact tie on mean loss
    # in favour of its first argument, so row order would otherwise decide the task.
    ranked.sort(key=lambda result: (result.test_loss, result.hotkey))
    first, second = ranked[0], ranked[1]
    first_losses, first_fingerprint = await get_per_example_losses(task.task_id, first.hotkey, psql_db)
    second_losses, second_fingerprint = await get_per_example_losses(task.task_id, second.hotkey, psql_db)

    pairable = (
        first_losses is not None
        and second_losses is not None
        and len(first_losses) == len(second_losses)
        and not (
            first_fingerprint is not None and second_fingerprint is not None and first_fingerprint != second_fingerprint
        )
    )
    if not pairable:
        logger.info(f"Knockout task {task.task_id}: no usable per-example vectors, ranking on mean loss")
        return await get_task_winner(task.task_id, psql_db)

    winner, description = paired_head_to_head_winner(
        hotkey_a=first.hotkey,
        a_losses=first_losses,
        a_mean_loss=first.test_loss,
        hotkey_b=second.hotkey,
        b_losses=second_losses,
        b_mean_loss=second.test_loss,
    )

    # The vectors are raw cross-entropy, but from round 2 knockout instruct tasks are KL-weighted
    # (task_creator: enable_kl=round_number != 1) and test_loss then carries a per-model penalty
    # the vectors deliberately exclude. Advancing on raw-CE win rate alone would promote a model
    # that is clearly worse on the metric the task actually ranks on, so the sample winner must
    # also not be worse on the ranking scalar. The boss round guards this the same way.
    winner_scalar, loser_scalar = (
        (first.test_loss, second.test_loss) if winner == first.hotkey else (second.test_loss, first.test_loss)
    )
    if winner_scalar > loser_scalar:
        fallback = first.hotkey if first.test_loss <= second.test_loss else second.hotkey
        logger.info(
            f"KNOCKOUT_PAIRED task={task.task_id} sample winner {winner} is worse on the ranking loss "
            f"({winner_scalar:.6f} vs {loser_scalar:.6f}) - advancing {fallback} on mean loss instead"
        )
        # Operands ordered winner-first: this string is persisted as the winner's score_reason.
        winner, description = fallback, f"mean loss ({loser_scalar:.6f} vs {winner_scalar:.6f})"

    logger.info(
        f"KNOCKOUT_PAIRED task={task.task_id} type={task_object.task_type} winner={winner} :: {description} "
        f"(mean losses {first.hotkey}={first.test_loss:.6f} {second.hotkey}={second.test_loss:.6f})"
    )

    # Persist the verdict. Everything that reconstructs a bracket after the fact - audit data,
    # get_task_winners - reads task_nodes.quality_score, which still holds the mean-loss ranking.
    # Without this an auditor recomputing the round disagrees with the validator on exactly the
    # tasks where win rate and mean loss diverge.
    await update_threshold_adjusted_quality_scores_for_task(
        task_id=task.task_id,
        winner_hotkey=winner,
        threshold_percentage=0.0,
        compared_hotkeys=[first.hotkey, second.hotkey],
        psql_db=psql_db,
        basis=f"per-example win rate ({description})",
    )
    return winner


async def _resolve_quant_knockout_task_winner(task: TournamentTask, task_object, psql_db: PSQLDB) -> str | None:
    """Decide one quant knockout task: per-example win rate on the first row's SKU scale, else the mean-loss ranking."""
    # Eligibility comes from the PERSISTED quality score, which is what get_task_winner used and
    # what carries SCORE_PENALTY for a submission rejected as a non-finetune. It cannot come from
    # the results themselves: get_task_results_for_ranking hardcodes is_finetune=True, and the
    # scores calculate_miner_ranking_and_scores recomputes award only the rank-1 miner - a score>0
    # filter on those would drop the runner-up of every two-way contest and kill this path.
    eligible = await get_eligible_hotkeys_for_task(task.task_id, psql_db)
    ranked = [
        result
        for result in calculate_miner_ranking_and_scores(await get_task_results_for_ranking(task.task_id, psql_db))
        if result.hotkey in eligible and not np.isnan(result.test_loss)
    ]
    if len(ranked) != 2:
        # Byes, failed evaluations and anything that is not a clean two-way contest.
        return await get_task_winner(task.task_id, psql_db)

    # Sorted, not left in DB row order: paired_head_to_head_winner breaks an exact tie on mean loss
    # in favour of its first argument, so row order would otherwise decide the task. On adjusted_loss,
    # which is test_loss except on quant tasks, where it is normalised by the row's own SKU reference.
    ranked.sort(key=lambda result: (result.adjusted_loss, result.hotkey))
    first, second = ranked[0], ranked[1]
    first_losses, first_fingerprint = await get_per_example_losses(task.task_id, first.hotkey, psql_db)
    second_losses, second_fingerprint = await get_per_example_losses(task.task_id, second.hotkey, psql_db)

    pairable = (
        first_losses is not None
        and second_losses is not None
        and len(first_losses) == len(second_losses)
        and not (
            first_fingerprint is not None and second_fingerprint is not None and first_fingerprint != second_fingerprint
        )
    )
    if pairable:
        try:
            second_losses = await sku_aligned_losses(
                task_object.task_type,
                task.task_id,
                first.hotkey,
                second.hotkey,
                second_losses,
                psql_db,
                task_object.training_start_point,
            )
        except QuantReferenceUnavailable as e:
            logger.error(f"Knockout task {task.task_id}: {e}")
            pairable = False
    if not pairable:
        logger.info(f"Knockout task {task.task_id}: no usable per-example vectors, ranking on mean loss")
        return await get_task_winner(task.task_id, psql_db)

    winner, description = paired_head_to_head_winner(
        hotkey_a=first.hotkey,
        a_losses=first_losses,
        a_mean_loss=first.adjusted_loss,
        hotkey_b=second.hotkey,
        b_losses=second_losses,
        b_mean_loss=second.adjusted_loss,
    )

    # The vectors are raw cross-entropy, but knockout instruct tasks may be KL-weighted
    # (task_creator: enable_kl=round_number != 1) and test_loss then carries a per-model penalty
    # the vectors deliberately exclude. Advancing on raw-CE win rate alone would promote a model
    # that is clearly worse on the metric the task actually ranks on, so the sample winner must
    # also not be worse on the ranking scalar. The boss round guards this the same way.
    winner_scalar, loser_scalar = (
        (first.adjusted_loss, second.adjusted_loss)
        if winner == first.hotkey
        else (second.adjusted_loss, first.adjusted_loss)
    )
    if winner_scalar > loser_scalar:
        fallback = first.hotkey if first.adjusted_loss <= second.adjusted_loss else second.hotkey
        logger.info(
            f"KNOCKOUT_PAIRED task={task.task_id} sample winner {winner} is worse on the ranking loss "
            f"({winner_scalar:.6f} vs {loser_scalar:.6f}) - advancing {fallback} on mean loss instead"
        )
        # Operands ordered winner-first: this string is persisted as the winner's score_reason.
        winner, description = fallback, f"mean loss ({loser_scalar:.6f} vs {winner_scalar:.6f})"

    logger.info(
        f"KNOCKOUT_PAIRED task={task.task_id} type={task_object.task_type} winner={winner} :: {description} "
        f"(mean losses {first.hotkey}={first.adjusted_loss:.6f} {second.hotkey}={second.adjusted_loss:.6f})"
    )

    # Persist the verdict. Everything that reconstructs a bracket after the fact - audit data,
    # get_task_winners - reads task_nodes.quality_score, which still holds the mean-loss ranking.
    # Without this an auditor recomputing the round disagrees with the validator on exactly the
    # tasks where win rate and mean loss diverge.
    await update_threshold_adjusted_quality_scores_for_task(
        task_id=task.task_id,
        winner_hotkey=winner,
        threshold_percentage=0.0,
        compared_hotkeys=[first.hotkey, second.hotkey],
        psql_db=psql_db,
        basis=f"per-example win rate ({description})",
    )
    return winner


def _resolve_boss_round_draws(
    drawn_task_ids: list[str],
    decider_task_types: list[TaskType],
    round_tasks: list[TournamentTask],
    tournament_type: TournamentType,
) -> BossRoundDrawResolution:
    """Decide whether a boss round's draws earn it replacement tasks.

    One replacement per drawn task, added in a single batch, and only once. The cap needs no state
    of its own: the boss round is built to a fixed size and prep-failure replacement swaps tasks
    without changing the count, so a round holding more tasks than its type calls for is a round
    that has already had its deciders added. A decider that itself draws is therefore just excluded
    and the round resolves on whatever was decided.
    """
    if not drawn_task_ids:
        return BossRoundDrawResolution(reason="No drawn tasks")

    expected = t_cst.expected_boss_round_task_count(tournament_type)
    already_added = len(round_tasks) > expected if expected else False

    if already_added:
        return BossRoundDrawResolution(
            drawn_task_ids=drawn_task_ids,
            decider_task_types=decider_task_types,
            can_add_deciders=False,
            reason=(
                f"{len(drawn_task_ids)} drawn task(s) excluded from the tally; the round already holds "
                f"{len(round_tasks)} tasks against an expected {expected}, so its deciders were already "
                f"added and it resolves on what was decided"
            ),
        )

    return BossRoundDrawResolution(
        drawn_task_ids=drawn_task_ids,
        decider_task_types=decider_task_types,
        can_add_deciders=True,
        reason=(
            f"{len(drawn_task_ids)} boss-round task(s) drew - nothing separated the two models on "
            f"them - so each is excluded from the tally and gets one replacement task: "
            f"{[t.value for t in decider_task_types]}"
        ),
    )


async def _get_quant_boss_round_outcome(
    completed_round: TournamentRoundData,
    round_tasks: list[TournamentTask],
    tournament: TournamentData,
    psql_db: PSQLDB,
) -> RoundOutcome:
    """Resolve a completed quant boss round on the crown rule (crown.py) over rounds 1-3 and the boss-round tasks.

    Each boss-round task is decided by quant_task_head_to_head; a task whose boss-side seed entry never ran
    (boss_side_seed_failure) is the challenger's. A task that was never attached is not decided, and the verdict needs all
    CROWN_TASKS decided to crown. A task the round closed unplayed when it stopped early is left out, so the boss retains.
    The persisted per-task winners cover the boss-round tasks only: rounds 1-3 keep the scores their own rankings stored.
    """
    boss_hotkey = EMISSION_BURN_HOTKEY
    challenger = await _boss_round_challenger(completed_round, round_tasks, psql_db)
    if challenger is None:
        logger.error(f"Boss round {completed_round.round_id}: no challenger found; the boss retains")
        return RoundOutcome(winners=[boss_hotkey])

    head_to_heads = await challenger_head_to_heads(tournament, challenger, round_tasks, psql_db)
    earlier_rounds, boss_round = head_to_heads.rounds, head_to_heads.boss_round

    decided = earlier_rounds + boss_round
    verdict = crown_verdict(decided)
    _log_head_to_heads("Quant crown", decided)
    crowned = verdict.crowned
    expected_rounds, expected_boss_round = len(t_cst.QUANT_ROUND_PLAN), t_cst.FINAL_ROUND_QUANT_TASKS
    if verdict.crowned_if_complete and (len(earlier_rounds) != expected_rounds or len(boss_round) != expected_boss_round):
        # A boss round of another layout (more or fewer tasks, or a boss round in place of round 3) is not the task set the
        # crown rule is defined on: the boss retains rather than a verdict over the wrong tasks. A round that stopped early,
        # its unplayed tasks left out, is not one: the crown was already out of reach.
        logger.error(
            f"Quant crown, boss round {completed_round.round_id}: {len(earlier_rounds)} round task(s) of rounds 1-3 and "
            f"{len(boss_round)} boss-round task(s) decided, the crown rule needs exactly {expected_rounds} and "
            f"{expected_boss_round}; the boss retains"
        )
        crowned = False
    incomplete = "" if verdict.complete else f" ({verdict.decided} of the {t_cst.CROWN_TASKS} tasks decided)"
    logger.info(
        f"Quant crown, boss round {completed_round.round_id}: "
        f"{'challenger crowned' if crowned else 'boss retains'}{incomplete} - {verdict.reason}"
    )
    for head_to_head in boss_round:
        await update_threshold_adjusted_quality_scores_for_task(
            task_id=head_to_head.task_id,
            winner_hotkey=challenger if head_to_head.is_win else boss_hotkey,
            threshold_percentage=t_cst.QUANT_FIXED_BOSS_MIN_IMPROVEMENT,
            compared_hotkeys=[boss_hotkey, challenger],
            psql_db=psql_db,
            basis=f"the quant crown rule ({head_to_head.describe()})",
        )
    return RoundOutcome(winners=[challenger] if crowned else [boss_hotkey])


async def _quant_boss_round_label(task_id: str, task_object, psql_db: PSQLDB) -> str:
    seed = await get_seed_task_by_task_id(task_id, psql_db)
    return f"boss round {seed.role.label}" if seed is not None else f"boss round {task_object.task_type.value}"


async def _quant_boss_round_head_to_heads(
    round_tasks: list[TournamentTask], challenger: str, psql_db: PSQLDB
) -> list[HeadToHead]:
    """The challenger's head-to-heads on the tasks of a quant boss round: quant_task_head_to_head on each, and a win on a
    task whose boss-side seed entry never ran (boss_side_seed_failure). A task that is gone is left out (logged)."""
    boss_round: list[HeadToHead] = []
    for task in round_tasks:
        task_object = await get_task(task.task_id, psql_db)
        if task_object is None:
            logger.error(f"Boss round task {task.task_id} is gone; it cannot be decided")
            continue
        label = await _quant_boss_round_label(task.task_id, task_object, psql_db)
        seed_role = await boss_side_seed_failure(task.task_id, task_object.status, psql_db)
        if seed_role is not None:
            logger.error(
                f"Boss round task {task.task_id}: boss-side seed {seed_role.value} failed (status {task_object.status}); "
                f"the challenger takes the task"
            )
            boss_round.append(
                HeadToHead(
                    task_id=str(task.task_id),
                    label=label,
                    task_type=task_object.task_type,
                    outcome=HeadToHeadOutcome.WIN,
                    reason="boss-side seed failure (the boss's entry never ran)",
                )
            )
            continue
        boss_round.append(await quant_task_head_to_head(task.task_id, label, task_object, challenger, psql_db))
    return boss_round


def _log_head_to_heads(prefix: str, head_to_heads: list[HeadToHead]) -> None:
    for head_to_head in head_to_heads:
        logger.info(
            f"{prefix} {head_to_head.label} task {head_to_head.task_id} ({head_to_head.task_type.value}): "
            f"boss={head_to_head.boss_score} challenger={head_to_head.challenger_score} -> {head_to_head.describe()}"
        )


async def _stored_losses(
    task_id: str, hotkey: str, psql_db: PSQLDB, reads: TaskReads | None
) -> tuple[list[float] | None, str | None]:
    """A node's stored per-example vector and its eval-set fingerprint, from the preloaded task rows when given."""
    if reads is None:
        return await get_per_example_losses(task_id, hotkey, psql_db)
    stored = reads.losses.get(hotkey)
    return (stored.losses, stored.fingerprint) if stored is not None else (None, None)


async def _pairable_losses(
    task_id: str,
    boss_hotkey: str,
    challenger_hotkey: str,
    psql_db: PSQLDB,
    reads: TaskReads | None = None,
    strict_fingerprint: bool = False,
) -> tuple[list[float], list[float]] | None:
    """The two stored per-example vectors of a task when they pair (both present, same length, same eval-set fingerprint
    when both carry one), else None with the reason logged. ``strict_fingerprint`` (a GRPO task) also needs both
    fingerprints present."""
    boss_losses, boss_fingerprint = await _stored_losses(task_id, boss_hotkey, psql_db, reads)
    challenger_losses, challenger_fingerprint = await _stored_losses(task_id, challenger_hotkey, psql_db, reads)
    if boss_losses is None or challenger_losses is None:
        missing = "boss" if boss_losses is None else "challenger"
        logger.warning(f"Task {task_id}: no per-example losses for the {missing}; the boss keeps the task")
        return None
    fingerprints_disagree = (
        boss_fingerprint is not None and challenger_fingerprint is not None and boss_fingerprint != challenger_fingerprint
    )
    fingerprint_missing = strict_fingerprint and (boss_fingerprint is None or challenger_fingerprint is None)
    if fingerprints_disagree or fingerprint_missing or len(boss_losses) != len(challenger_losses):
        logger.error(
            f"Task {task_id}: per-example vectors present but not pairable (boss_fingerprint={boss_fingerprint} "
            f"challenger_fingerprint={challenger_fingerprint} boss_n={len(boss_losses)} "
            f"challenger_n={len(challenger_losses)}); the boss keeps the task"
        )
        return None
    return boss_losses, challenger_losses


async def _pair_results(
    task_id: str, boss_hotkey: str, challenger_hotkey: str, psql_db: PSQLDB, reads: TaskReads | None = None
) -> tuple[MinerResultsText | None, MinerResultsText | None]:
    """The boss's and the challenger's ranked results on a task, ranked between the two of them only; None for a side with
    no result or whose training failed."""
    results = reads.fresh_results() if reads is not None else await get_task_results_for_ranking(task_id, psql_db)
    miner_results = [result for result in results if result.hotkey in (boss_hotkey, challenger_hotkey)]
    ranked = calculate_miner_ranking_and_scores(miner_results) if miner_results else []
    by_hotkey = {result.hotkey: result for result in ranked}
    statuses = (
        reads.statuses
        if reads is not None
        else await get_training_status_for_task_and_hotkeys(task_id, [boss_hotkey, challenger_hotkey], psql_db)
    )

    def side(hotkey: str) -> MinerResultsText | None:
        return None if statuses.get(hotkey) == TrainingStatus.FAILURE else by_hotkey.get(hotkey)

    return side(boss_hotkey), side(challenger_hotkey)


def _fixed_loss(result: MinerResultsText | None) -> float | None:
    if result is None or result.quant_failure is not None or not is_valid_score(result.adjusted_loss):
        return None
    return result.adjusted_loss


async def quant_task_head_to_head(
    task_id: str, label: str, task_object, challenger_hotkey: str, psql_db: PSQLDB, reads: TaskReads | None = None
) -> HeadToHead:
    """The challenger against the boss on one quant task (freeform_head_to_head or fixed_head_to_head), from stored results.

    Fixed: the challenger's vector is aligned onto the boss's SKU before the paired test. Vectors that are missing, cannot
    be paired or cannot be aligned leave ``paired`` None; a boss that would win the paired test with the sides swapped, scalar
    gate included (challenger_within_paired_allowed_loss), sets ``boss_takes``. Neither is a win for the challenger: under
    fixed_head_to_head they change only the reason of the non-win, which is banded on the scalar loss. A boss entry that is
    a scored fail or absent is the exception: the challenger wins it with or without vectors.
    """
    boss_hotkey = EMISSION_BURN_HOTKEY
    boss_result, challenger_result = await _pair_results(task_id, boss_hotkey, challenger_hotkey, psql_db, reads)
    if task_object.task_type == TaskType.QUANTFREEFORMTASK:
        return freeform_head_to_head(task_id, label, boss_result, challenger_result)

    boss_loss, challenger_loss = _fixed_loss(boss_result), _fixed_loss(challenger_result)
    paired = None
    boss_takes = False
    if boss_loss is not None and challenger_loss is not None:
        pair = await _pairable_losses(task_id, boss_hotkey, challenger_hotkey, psql_db, reads)
        if pair is not None:
            boss_losses, challenger_losses = pair
            try:
                challenger_losses = await sku_aligned_losses(
                    task_object.task_type,
                    task_id,
                    boss_hotkey,
                    challenger_hotkey,
                    challenger_losses,
                    psql_db,
                    task_object.training_start_point,
                    **({} if reads is None else {"eval_gpus": reads.eval_gpus, "references": reads.references}),
                )
            except QuantReferenceUnavailable as e:
                logger.error(f"Task {task_id}: {e}; the boss keeps the task")
            else:
                paired = await asyncio.to_thread(compare_paired_losses, boss_losses, challenger_losses)
                _log_paired_comparison(task_id, task_object.task_type, paired)
                if not paired.challenger_won and not paired.is_draw:
                    within, _ = await asyncio.to_thread(
                        challenger_within_paired_allowed_loss, boss_losses, challenger_losses, boss_loss, challenger_loss
                    )
                    boss_takes = not within
    return fixed_head_to_head(task_id, label, boss_loss, challenger_loss, paired, boss_takes)


async def quant_round_head_to_heads(tournament_id: str, challenger_hotkey: str, psql_db: PSQLDB) -> list[HeadToHead]:
    """The challenger's head-to-heads against the boss on the tasks of quant rounds 1-3 (the round seed each round attached,
    which the boss trained too). A round that was not played, or holds no task, is left out (logged): it is not decided."""
    rounds = await get_tournament_rounds(tournament_id, psql_db)
    results: list[HeadToHead] = []
    for spec in t_cst.QUANT_ROUND_PLAN:
        played = next((round_data for round_data in rounds if round_data.round_number == spec.round_number), None)
        tasks = await get_tournament_tasks(played.round_id, psql_db) if played and not played.is_final_round else []
        if len(tasks) != 1:
            logger.error(
                f"Quant tournament {tournament_id} round {spec.round_number} holds {len(tasks)} task(s), expected its one "
                f"seed task; the round is not decided"
            )
            continue
        task_object = await get_task(tasks[0].task_id, psql_db)
        if task_object is None:
            logger.error(f"Quant tournament {tournament_id} round {spec.round_number} task {tasks[0].task_id} is gone")
            continue
        results.append(
            await quant_task_head_to_head(
                tasks[0].task_id, f"round {spec.round_number}", task_object, challenger_hotkey, psql_db
            )
        )
    return results


class TaskScores(BaseModel):
    """The two sides of a head-to-head against the boss on one task: each side's adjusted loss (None for no valid result or a
    failed training), whether its training failed, and whether its evaluation stored a verdict (a valid result or a scored
    failed evaluation)."""

    boss: float | None
    challenger: float | None
    boss_failed: bool
    challenger_failed: bool
    boss_has_verdict: bool = False
    challenger_has_verdict: bool = False


class CrownEvaluationFault(Exception):
    """Crown tasks on which both sides trained and neither has a valid result: the evaluation data is missing or unusable,
    so the tasks cannot be decided. ``task_ids`` names every such task."""

    def __init__(self, task_ids: list[str]):
        super().__init__(f"both sides trained and neither has a valid result on task(s) {', '.join(task_ids)}")
        self.task_ids = task_ids


def _is_evaluation_fault(scores: TaskScores) -> bool:
    """Both sides trained and neither has a valid result: the evaluation data is missing or unusable, so the task cannot be
    decided. This holds even when both evaluations finished (for example both scored as failed): the round is held for a
    human rather than decided on two invalid results (validator/tournament/README.md, "Missing scores")."""
    return not (
        scores.boss_failed or scores.challenger_failed or is_valid_score(scores.boss) or is_valid_score(scores.challenger)
    )


async def _task_scores(
    task_id: str, boss_hotkey: str, challenger_hotkey: str, psql_db: PSQLDB, reads: TaskReads | None = None
) -> TaskScores:
    """The boss's and the challenger's adjusted loss on one task, as the unseeded boss round reads them; None for a side with
    no valid result or whose training failed."""
    miner_results = reads.fresh_results() if reads is not None else await get_task_results_for_ranking(task_id, psql_db)
    ranked = calculate_miner_ranking_and_scores(miner_results) if miner_results else []
    scores = {result.hotkey: result.adjusted_loss for result in ranked}
    statuses = (
        reads.statuses
        if reads is not None
        else await get_training_status_for_task_and_hotkeys(task_id, [boss_hotkey, challenger_hotkey], psql_db)
    )
    boss_failed = statuses.get(boss_hotkey) == TrainingStatus.FAILURE
    challenger_failed = statuses.get(challenger_hotkey) == TrainingStatus.FAILURE
    boss = None if boss_failed else scores.get(boss_hotkey)
    challenger = None if challenger_failed else scores.get(challenger_hotkey)
    # The stored verdicts are informational: the fault rule (_is_evaluation_fault) does not use them.
    undecided = not (boss_failed or challenger_failed or is_valid_score(boss) or is_valid_score(challenger))
    verdicts = set(scores)
    if undecided:
        verdicts |= reads.verdicts if reads is not None else await get_hotkeys_with_stored_verdict(task_id, psql_db)
    return TaskScores(
        boss=boss,
        challenger=challenger,
        boss_failed=boss_failed,
        challenger_failed=challenger_failed,
        boss_has_verdict=boss_hotkey in verdicts,
        challenger_has_verdict=challenger_hotkey in verdicts,
    )


async def _grpo_task_head_to_head(
    task_id: str, label: str, scores: TaskScores, challenger_hotkey: str, psql_db: PSQLDB, reads: TaskReads | None
) -> HeadToHead:
    """An absolutely scored GRPO task (grpo_head_to_head): the per-prompt vectors, paired strictly (both present, same
    length, both fingerprints present and equal), under PASS_RATE_RULE, and with the sides swapped when the challenger did
    not win."""
    paired = None
    boss_takes = False
    if is_valid_score(scores.boss) and is_valid_score(scores.challenger):
        pair = await _pairable_losses(task_id, EMISSION_BURN_HOTKEY, challenger_hotkey, psql_db, reads, strict_fingerprint=True)
        if pair is not None:
            paired = await asyncio.to_thread(compare_paired_losses, *pair, rule=PASS_RATE_RULE)
            _log_paired_comparison(task_id, TaskType.GRPOTASK, paired)
            if not paired.challenger_won and not paired.is_draw:
                swapped = await asyncio.to_thread(compare_paired_losses_swapped, *pair, rule=PASS_RATE_RULE)
                boss_takes = swapped.challenger_won
    return grpo_head_to_head(task_id, label, scores.boss, scores.challenger, paired, boss_takes)


async def text_task_head_to_head(
    task_id: str, label: str, task_object, challenger_hotkey: str, psql_db: PSQLDB, reads: TaskReads | None = None
) -> HeadToHead:
    """The challenger against the boss on one text task, from stored results. An absolutely scored GRPO task is decided by
    grpo_head_to_head; every other one by text_head_to_head, where for a type with per-example losses the two stored vectors
    are compared with the paired test when both sides have a valid score and they pair.

    For an absolutely scored GRPO task, raises CrownEvaluationFault when neither training failed and neither side has a
    valid result, even if both evaluations finished: the round is held for a human, not decided (as image_task_head_to_head).
    """
    task_type = task_object.task_type
    scores = await _task_scores(task_id, EMISSION_BURN_HOTKEY, challenger_hotkey, psql_db, reads)
    if is_absolutely_scored_grpo(task_object):
        if _is_evaluation_fault(scores):
            raise CrownEvaluationFault([str(task_id)])
        return await _grpo_task_head_to_head(task_id, label, scores, challenger_hotkey, psql_db, reads)
    paired = None
    if text_needs_paired_test(task_type) and is_valid_score(scores.boss) and is_valid_score(scores.challenger):
        pair = await _pairable_losses(task_id, EMISSION_BURN_HOTKEY, challenger_hotkey, psql_db, reads)
        if pair is not None:
            paired = await asyncio.to_thread(compare_paired_losses, *pair)
            _log_paired_comparison(task_id, task_type, paired)
    return text_head_to_head(task_id, label, task_type, scores.boss, scores.challenger, paired)


async def image_task_head_to_head(
    task_id: str, label: str, challenger_hotkey: str, psql_db: PSQLDB, reads: TaskReads | None = None
) -> HeadToHead:
    """The challenger against the boss on one image task (image_head_to_head), from stored results.

    Raises CrownEvaluationFault when both sides trained and neither has a valid result (even if both evaluations finished):
    that is missing or unusable evaluation data, not a loss. When either training failed
    the head-to-head is decided as usual (no challenger result is beyond; a failed boss
    entry against a valid challenger is a win).
    """
    scores = await _task_scores(task_id, EMISSION_BURN_HOTKEY, challenger_hotkey, psql_db, reads)
    if _is_evaluation_fault(scores):
        raise CrownEvaluationFault([str(task_id)])
    return image_head_to_head(task_id, label, scores.boss, scores.challenger)


async def _task_head_to_head(
    tournament_type: TournamentType,
    task_id: str,
    label: str,
    task_object,
    challenger_hotkey: str,
    psql_db: PSQLDB,
    reads: TaskReads | None = None,
) -> HeadToHead:
    """The challenger against the boss on one task of a text or an image tournament."""
    if tournament_type == TournamentType.IMAGE:
        return await image_task_head_to_head(task_id, label, challenger_hotkey, psql_db, reads)
    return await text_task_head_to_head(task_id, label, task_object, challenger_hotkey, psql_db, reads)


async def round_task_boss_comparisons(
    tournament: TournamentData, task_id: str, task_object, hotkeys: list[str], psql_db: PSQLDB
) -> list[BossComparison]:
    """Each miner's head-to-head against the boss on the one task of a round 1-3, read from stored results.

    The task's rows are read once (``load_task_reads``) and every head-to-head runs in memory, one miner after the other,
    so the database cost is a fixed handful of queries however many miners there are.

    The same functions the crown reads for the last contender (quant_task_head_to_head, text_task_head_to_head,
    image_task_head_to_head), run for every given miner. A miner whose task cannot be decided (an image or an absolutely
    scored GRPO task with missing evaluation data) is left out.
    """

    reads = await load_task_reads(task_id, task_object.task_type, psql_db)
    comparisons: list[BossComparison] = []
    for hotkey in hotkeys:
        if hotkey == EMISSION_BURN_HOTKEY:
            continue
        label = f"round task of {hotkey}"
        try:
            if tournament.tournament_type == TournamentType.QUANT:
                head_to_head = await quant_task_head_to_head(task_id, label, task_object, hotkey, psql_db, reads)
            else:
                head_to_head = await _task_head_to_head(
                    tournament.tournament_type, task_id, label, task_object, hotkey, psql_db, reads
                )
        except CrownEvaluationFault:
            continue
        except Exception:
            logger.warning(f"Task {task_id}: no boss comparison for {hotkey}", exc_info=True)
            continue
        # A comparison with no example scored by both sides says nothing about the pair: report it as absent.
        paired = None if is_unpairable(head_to_head.paired) else head_to_head.paired
        comparisons.append(BossComparison(hotkey=hotkey, outcome=head_to_head.outcome.value, paired=paired))
    return comparisons


async def _round_head_to_heads(
    tournament: TournamentData, challenger_hotkey: str, psql_db: PSQLDB
) -> tuple[list[HeadToHead], list[str]]:
    """The head-to-heads of round_head_to_heads and the ids of the tasks with an evaluation fault (an image or an absolutely
    scored GRPO task), which are left out of them. Raises ValueError when a round or its task is missing."""
    rounds = await get_tournament_rounds(tournament.tournament_id, psql_db)
    results: list[HeadToHead] = []
    faulted: list[str] = []
    for spec in t_cst.round_plan(tournament.tournament_type):
        played = next((round_data for round_data in rounds if round_data.round_number == spec.round_number), None)
        tasks = await get_tournament_tasks(played.round_id, psql_db) if played else []
        if len(tasks) != 1:
            raise ValueError(
                f"Tournament {tournament.tournament_id} round {spec.round_number} holds {len(tasks)} task(s), expected its one "
                f"task"
            )
        task_object = await get_task(tasks[0].task_id, psql_db)
        if task_object is None:
            raise ValueError(f"Tournament {tournament.tournament_id} round {spec.round_number} task {tasks[0].task_id} is gone")
        try:
            results.append(
                await _task_head_to_head(
                    tournament.tournament_type,
                    tasks[0].task_id,
                    f"round {spec.round_number}",
                    task_object,
                    challenger_hotkey,
                    psql_db,
                )
            )
        except CrownEvaluationFault as fault:
            faulted.extend(fault.task_ids)
    return results, faulted


async def round_head_to_heads(tournament: TournamentData, challenger_hotkey: str, psql_db: PSQLDB) -> list[HeadToHead]:
    """The challenger's head-to-heads against the boss on the tasks of rounds 1-3 of a seeded text or a planned image
    tournament (the one task each round played, on which both players have an entry). Raises ValueError when a round or its
    task is missing: that is a data fault, never a loss. A round with an evaluation fault (an image or an absolutely scored
    GRPO task) raises CrownEvaluationFault after every round has been read, naming all faulted tasks."""
    results, faulted = await _round_head_to_heads(tournament, challenger_hotkey, psql_db)
    if faulted:
        raise CrownEvaluationFault(faulted)
    return results


async def get_planned_runner_up(tournament: TournamentData, challenger_hotkey: str, psql_db: PSQLDB) -> str | None:
    """Third place of a seeded text or planned image tournament: the next miner after the challenger in the order that picked
    round 3's winner (planned_round_ordered_hotkeys: the cumulative standings after round 3, with a text round 3's top
    TEXT_ROUND_THREE_TASK_TOP on the GRPO task first). None when round 3 or another ranked miner is missing."""
    final_miner_round = t_cst.round_plan(tournament.tournament_type)[-1].round_number
    rounds = await get_tournament_rounds(tournament.tournament_id, psql_db)
    played = next((round_data for round_data in rounds if round_data.round_number == final_miner_round), None)
    if played is None:
        return None
    ordered = await planned_round_ordered_hotkeys(
        played, await get_tournament_tasks(played.round_id, psql_db), tournament.tournament_type, psql_db
    )
    return next((hotkey for hotkey in ordered if hotkey not in (challenger_hotkey, EMISSION_BURN_HOTKEY)), None)


async def _boss_round_challenger(
    completed_round: TournamentRoundData, round_tasks: list[TournamentTask], psql_db: PSQLDB
) -> str | None:
    """The boss round's challenger: the non-boss member of its pair, else the non-boss node assigned to its tasks."""
    for pair in await get_tournament_pairs(completed_round.round_id, psql_db):
        challenger = next((hotkey for hotkey in (pair.hotkey1, pair.hotkey2) if hotkey != EMISSION_BURN_HOTKEY), None)
        if challenger:
            return challenger
    for task in round_tasks:
        assigned = {node.hotkey for node in await get_nodes_assigned_to_task(task.task_id, psql_db)}
        challenger = next(iter(sorted(assigned - {EMISSION_BURN_HOTKEY})), None)
        if challenger:
            return challenger
    return None


async def _boss_round_head_to_heads(
    tournament: TournamentData,
    challenger: str,
    round_tasks: list[TournamentTask],
    boss_round_label: Callable[[Any], str],
    psql_db: PSQLDB,
) -> tuple[list[HeadToHead], list[HeadToHead], list[str]]:
    """The challenger's head-to-heads on rounds 1-3 and on every boss-round task present of a text or an image tournament,
    and the ids of the tasks of both with an evaluation fault, which are left out."""
    earlier_rounds, faulted = await _round_head_to_heads(tournament, challenger, psql_db)
    boss_round: list[HeadToHead] = []
    for task in round_tasks:
        task_object = await get_task(task.task_id, psql_db)
        if task_object is None:
            logger.error(f"Boss round task {task.task_id} is gone; it cannot be decided")
            continue
        try:
            head_to_head = await _task_head_to_head(
                tournament.tournament_type,
                task.task_id,
                boss_round_label(task_object),
                task_object,
                challenger,
                psql_db,
            )
        except CrownEvaluationFault as fault:
            faulted.extend(fault.task_ids)
            continue
        boss_round.append(head_to_head)
    return earlier_rounds, boss_round, faulted


class ChallengerHeadToHeads(BaseModel):
    """A miner's head-to-heads against the boss on the crown tasks of a tournament that plays the round plan.

    ``rounds`` are the tasks of rounds 1-3 and ``boss_round`` the boss-round tasks asked for. ``faulted_task_ids`` names
    the tasks left out of both because their evaluation data is missing (both sides trained, neither has a valid result);
    only an image task can be.
    """

    rounds: list[HeadToHead]
    boss_round: list[HeadToHead]
    faulted_task_ids: list[str] = []

    @property
    def decided(self) -> list[HeadToHead]:
        return self.rounds + self.boss_round

    def raise_on_fault(self) -> None:
        if self.faulted_task_ids:
            raise CrownEvaluationFault(self.faulted_task_ids)


async def challenger_head_to_heads(
    tournament: TournamentData, challenger_hotkey: str, boss_round_tasks: list[TournamentTask], psql_db: PSQLDB
) -> ChallengerHeadToHeads:
    """``challenger_hotkey`` against the boss on the task of each of rounds 1-3 and on the given boss-round tasks.

    The one reading of the head-to-heads: the crown is decided on it (the boss round's outcome functions) and the place
    bonuses are stored from it (boss_head_to_heads.py), so both see the same outcomes. Pass no boss-round tasks for a miner
    that played none. Compression leaves out a round that holds no single task. Text and image raise ValueError when a
    round or its task is missing; a task with an evaluation fault is named in ``faulted_task_ids`` instead of decided.
    A boss-round task nobody played (boss_round_task_played) is left out: a round that stopped early closed it as SUCCESS
    unplayed, and it is neither a win nor a loss.
    """
    boss_round_tasks = [task for task in boss_round_tasks if await boss_round_task_played(str(task.task_id), psql_db)]
    if tournament.tournament_type == TournamentType.QUANT:
        return ChallengerHeadToHeads(
            rounds=await quant_round_head_to_heads(tournament.tournament_id, challenger_hotkey, psql_db),
            boss_round=await _quant_boss_round_head_to_heads(boss_round_tasks, challenger_hotkey, psql_db),
        )
    label = _image_boss_round_label if tournament.tournament_type == TournamentType.IMAGE else _text_boss_round_label
    rounds, boss_round, faulted = await _boss_round_head_to_heads(
        tournament, challenger_hotkey, boss_round_tasks, label, psql_db
    )
    return ChallengerHeadToHeads(rounds=rounds, boss_round=boss_round, faulted_task_ids=faulted)


async def boss_round_tasks_played_by(tournament_id: str, hotkey: str, psql_db: PSQLDB) -> list[TournamentTask]:
    """The tasks of the tournament's boss round when ``hotkey`` is its challenger; none when the tournament has no boss round
    (it ended after round 3) or another miner played it."""
    rounds = await get_tournament_rounds(tournament_id, psql_db)
    boss_round = next((round_data for round_data in rounds if round_data.is_final_round), None)
    if boss_round is None:
        return []
    round_tasks = await get_tournament_tasks(boss_round.round_id, psql_db)
    challenger = await _boss_round_challenger(boss_round, round_tasks, psql_db)
    return round_tasks if challenger == hotkey else []


# Task statuses at which a task's prep is done and its training hours are measured.
_HOURS_KNOWN_STATUSES = frozenset(
    {
        TaskStatus.LOOKING_FOR_NODES,
        TaskStatus.DELAYED,
        TaskStatus.READY,
        TaskStatus.TRAINING,
        TaskStatus.PREEVALUATION,
        TaskStatus.EVALUATING,
        TaskStatus.SUCCESS,
        TaskStatus.FAILURE,
    }
)
# A prepped task's GPU requirement, by task id and model: it can need a hub lookup of the model's size, and it does not change
# once the task is prepped.
_GPU_REQUIREMENTS: dict[tuple[str, str | None], GpuRequirement] = {}
# The crown verdict on a boss round's scored tasks, by round, challenger and the set of scored tasks: a scored task's result
# is final, so the verdict on the same set never changes.
_CROWN_VERDICTS: dict[tuple[str, str, frozenset[str]], CrownVerdict] = {}


def exceeds_failure_threshold(trainings: dict[str, str]) -> bool:
    """Return True if the fraction of failed trainings exceeds the allowed threshold."""
    total = len(trainings)
    if total == 0:
        return False

    failures = sum(1 for status in trainings.values() if status in {TaskStatus.FAILURE.value, TaskStatus.PREP_TASK_FAILURE.value})
    return (failures / total) > t_cst.PERCENTAGE_OF_TASKS_SHOULD_BE_SUCCESS


async def boss_round_task_scored(task_object: AnyTypeTask, psql_db: PSQLDB) -> bool:
    """Whether a boss-round task is fully scored: every player's training is over and every evaluation is finalised.

    The reads that make the round's completion check (tournament_manager.is_tourn_task_completed) count a task as complete,
    without its side effects. Any task: SUCCESS, set once every entry whose training succeeded has a finalised evaluation
    (compression: its quality scores written against the bf16 references), and not held for review of a majority of failed
    trainings, or that review approved. A compression boss-round seed also when the boss's side alone died
    (boss_side_seed_failure), it failed prep after attach, or it ended with the boss's compression entry failed.
    """
    task_id = str(task_object.task_id)
    status = TaskStatus(task_object.status)
    if task_object.task_type in QUANT_TASK_TYPES:
        if await boss_side_seed_failure(task_id, status, psql_db) is not None:
            return True
        if status == TaskStatus.PREP_TASK_FAILURE:
            seed = await get_seed_task_by_task_id(task_id, psql_db)
            return seed is not None and seed.role in ANY_BOSS_ROUND_SEED_ROLES
        if status in (TaskStatus.SUCCESS, TaskStatus.FAILURE) and await boss_compression_entry_failed(task_id, psql_db):
            return True
    if status != TaskStatus.SUCCESS:
        return False
    if not exceeds_failure_threshold(await get_training_status_for_task(task_id, psql_db)):
        return True
    review = await get_task_failure_review(task_id, psql_db)
    return review is not None and review.status == TaskFailureReviewStatus.APPROVED


async def boss_run_made_upfront(task_id: str, psql_db: PSQLDB) -> bool:
    """Whether the boss trained this task at tournament start: a text seed."""
    seed = await get_seed_task_by_task_id(task_id, psql_db)
    return seed is not None and seed.role in TEXT_SEED_ROLES


async def _boss_round_runs(task_id: str, psql_db: PSQLDB) -> dict[str, str]:
    """A boss-round task's training rows by hotkey, the boss's run on a text seed (made at tournament start) left out."""
    statuses = await get_training_status_for_task(task_id, psql_db)
    if await boss_run_made_upfront(task_id, psql_db):
        statuses.pop(EMISSION_BURN_HOTKEY, None)
    return statuses


async def boss_round_task_played(task_id: str, psql_db: PSQLDB) -> bool:
    """Whether a player's run on a boss-round task has begun: a training row past pending. The boss's run on a text seed,
    made at tournament start, does not count. A task a boss round closed before anyone started it is never played."""
    return _played(await _boss_round_runs(task_id, psql_db))


def _played(runs: dict[str, str]) -> bool:
    return any(status != TrainingStatus.PENDING.value for status in runs.values())


_TRAINING_OVER_STATUSES = (TrainingStatus.SUCCESS, TrainingStatus.FAILURE)


async def _training_progress(task_id: str, psql_db: PSQLDB) -> tuple[bool, bool]:
    """(training_over, eval_released) of a boss-round task: every player's run has ended, and
    BOSS_ROUND_EVAL_RELEASE_SECONDS have passed since the last one did, unless so many failed that the task waits for a
    review of its failed trainings (exceeds_failure_threshold): that one is not being evaluated and keeps blocking. The
    boss's run on a text seed, made at tournament start, is left out."""
    all_rows = await get_training_row_ages_for_task(task_id, psql_db)
    rows = all_rows
    if await boss_run_made_upfront(task_id, psql_db):
        rows = [row for row in rows if row.hotkey != EMISSION_BURN_HOTKEY]
    if not rows or any(row.status not in _TRAINING_OVER_STATUSES for row in rows):
        return False, False
    if exceeds_failure_threshold({row.hotkey: row.status.value for row in all_rows}):
        return True, False
    since_last_ended = min(row.seconds_since_update for row in rows)
    return True, since_last_ended >= t_cst.BOSS_ROUND_EVAL_RELEASE_SECONDS


def _known_gpu_cost(task_object: AnyTypeTask) -> tuple[GpuRequirement | None, float | None]:
    """A task's GPU requirement and training hours once its prep is done (get_task_gpu_requirement, as the scheduler
    dispatches it); None for both before."""
    if TaskStatus(task_object.status) not in _HOURS_KNOWN_STATUSES or not task_object.hours_to_complete:
        return None, None
    key = (str(task_object.task_id), task_object.model_id)
    if key not in _GPU_REQUIREMENTS:
        _GPU_REQUIREMENTS[key] = get_task_gpu_requirement(task_object)
    return _GPU_REQUIREMENTS[key], float(task_object.hours_to_complete)


async def _boss_round_crown_verdict(
    tournament: TournamentData, challenger: str, round_id: str, scored: list[TournamentTask], psql_db: PSQLDB
) -> CrownVerdict:
    """The crown rule on rounds 1-3 and the scored boss-round tasks (challenger_head_to_heads), every undecided task counted
    as a win. Raises CrownEvaluationFault on an image task whose evaluation data is missing."""
    key = (round_id, challenger, frozenset(str(task.task_id) for task in scored))
    if key not in _CROWN_VERDICTS:
        head_to_heads = await challenger_head_to_heads(tournament, challenger, scored, psql_db)
        head_to_heads.raise_on_fault()
        _CROWN_VERDICTS[key] = crown_verdict(head_to_heads.decided)
    return _CROWN_VERDICTS[key]


async def boss_round_turn(
    tournament: TournamentData, boss_round: TournamentRoundData, psql_db: PSQLDB
) -> BossRoundTurn | None:
    """Where a boss round stands (boss_round_order.BossRoundTurn); None when it has no challenger.

    A task is scored as boss_round_task_scored reads it and started as boss_round_task_played does; training_over and
    eval_released as _training_progress reads them. Its GPU cost is known once its prep is done. The crown verdict is read
    only while a task is unstarted or still training: that is when the round decides whether to play on.
    """
    round_tasks = await get_tournament_tasks(boss_round.round_id, psql_db)
    challenger = await _boss_round_challenger(boss_round, round_tasks, psql_db)
    if challenger is None:
        logger.error(f"Boss round {boss_round.round_id}: no challenger found; its task order is not applied")
        return None

    tasks: list[BossRoundTask] = []
    scored: list[TournamentTask] = []
    for round_task in round_tasks:
        task_object = await get_task(round_task.task_id, psql_db)
        if task_object is None:
            continue
        task_id = str(round_task.task_id)
        is_scored = await boss_round_task_scored(task_object, psql_db)
        if is_scored:
            scored.append(round_task)
        gpu_requirement, hours = _known_gpu_cost(task_object)
        runs = await _boss_round_runs(task_id, psql_db)
        started = not is_scored and _played(runs)
        training_over, eval_released = await _training_progress(task_id, psql_db) if started else (False, False)
        tasks.append(
            BossRoundTask(
                task_id=task_id,
                task_type=task_object.task_type,
                status=TaskStatus(task_object.status),
                scored=is_scored,
                started=started,
                training_over=training_over,
                eval_released=eval_released,
                runs=max(len(runs), 1),
                gpu_requirement=gpu_requirement,
                hours_to_complete=hours,
            )
        )
    turn = BossRoundTurn(round_id=boss_round.round_id, tasks=tasks)
    if not turn.unstarted and not turn.still_training:
        return turn
    verdict = await _boss_round_crown_verdict(tournament, challenger, boss_round.round_id, scored, psql_db)
    return turn.model_copy(update={"can_still_be_crowned": verdict.can_still_be_crowned, "crown_reason": verdict.reason})


async def boss_round_turn_of(tournament_id: str, round_id: str, psql_db: PSQLDB) -> BossRoundTurn | None:
    """boss_round_turn for a round known by its id; None unless it is the boss round of a tournament that plays the round
    plan (compression, seeded text, planned image), the boss rounds decided on the crown rule."""
    tournament = await get_tournament(tournament_id, psql_db)
    if tournament is None or not await plays_round_plan(tournament, psql_db):
        return None
    rounds = await get_tournament_rounds(tournament_id, psql_db)
    boss_round = next((round_data for round_data in rounds if round_data.round_id == round_id), None)
    if boss_round is None or not boss_round.is_final_round:
        return None
    return await boss_round_turn(tournament, boss_round, psql_db)


async def _persist_boss_round_winners(
    boss_round: list[HeadToHead], challenger: str, win_margin: float, rule: str, psql_db: PSQLDB
) -> None:
    """Store each boss-round task's winner and threshold-adjusted quality scores (``rule`` names the crown rule in the
    stored basis). Rounds 1-3 keep the scores their own rankings stored."""
    for head_to_head in boss_round:
        await update_threshold_adjusted_quality_scores_for_task(
            task_id=head_to_head.task_id,
            winner_hotkey=challenger if head_to_head.is_win else EMISSION_BURN_HOTKEY,
            threshold_percentage=win_margin,
            compared_hotkeys=[EMISSION_BURN_HOTKEY, challenger],
            psql_db=psql_db,
            basis=f"the {rule} crown rule ({head_to_head.describe()})",
        )


def _text_boss_round_label(task_object) -> str:
    """continuous, big task, instruct (text_r3 or the task drawn in its place), else the task type (DPO; GRPO when the boss
    round plays it)."""
    if t_cst.is_continuous_sft_task(task_object):
        return "boss round continuous"
    if is_text_big_task(task_object):
        return "boss round big task"
    if task_object.task_type == TaskType.INSTRUCTTEXTTASK:
        return "boss round instruct"
    return f"boss round {task_object.task_type.value}"


async def _get_seeded_text_boss_round_outcome(
    completed_round: TournamentRoundData,
    round_tasks: list[TournamentTask],
    tournament: TournamentData,
    psql_db: PSQLDB,
) -> RoundOutcome:
    """Resolve the boss round of a seeded text tournament on the crown rule (see crown.py).

    The head-to-heads are rounds 1-3 plus every boss-round task present. While the big task is not in the round the
    verdict is "can the challenger still be crowned": if so the outcome is deferred with needs_text_big_task so the caller
    adds the big task, otherwise the boss is retained and the big task is never created. A task the round closed unplayed
    when it stopped early is left out of the head-to-heads, so the boss is retained the same way. Once the big task is in,
    all seven are decided and the verdict is final. An evaluation fault (an absolutely scored GRPO task where both sides
    trained and neither has a valid result) defers the round with the faulted task ids and persists nothing. The persisted
    per-task winners cover the boss-round tasks only: rounds 1-3 keep the scores their own rankings stored.
    """
    boss_hotkey = EMISSION_BURN_HOTKEY
    challenger = await _boss_round_challenger(completed_round, round_tasks, psql_db)
    if challenger is None:
        logger.error(f"Boss round {completed_round.round_id}: no challenger found; the boss retains")
        return RoundOutcome(winners=[boss_hotkey])

    head_to_heads = await challenger_head_to_heads(tournament, challenger, round_tasks, psql_db)
    if head_to_heads.faulted_task_ids:
        faulted = head_to_heads.faulted_task_ids
        reason = f"evaluation fault: both sides trained and neither has a valid result on task(s) {', '.join(faulted)}"
        logger.error(f"Text crown, boss round {completed_round.round_id}: {reason}; the round is held")
        return RoundOutcome(deferred_reason=reason, evaluation_fault_task_ids=faulted)
    boss_round = head_to_heads.boss_round

    decided = head_to_heads.decided
    verdict = crown_verdict(decided)
    _log_head_to_heads("Text crown", decided)

    big_task_ids = set()
    for task in round_tasks:
        task_object = await get_task(task.task_id, psql_db)
        if task_object is not None and is_text_big_task(task_object):
            big_task_ids.add(str(task.task_id))
    big_task_present = any(head_to_head.task_id in big_task_ids for head_to_head in boss_round)
    stage_one_tasks = sum(1 for head_to_head in boss_round if head_to_head.task_id not in big_task_ids)
    stage_one_expected = t_cst.TEXT_BOSS_ROUND_STAGE_ONE_TASKS

    if not big_task_present:
        if not verdict.crowned_if_complete:
            logger.info(
                f"Text crown, boss round {completed_round.round_id}: the challenger cannot be crowned ({verdict.reason}) on "
                f"the {len(boss_round)} boss-round task(s) played; the boss retains and the big task is never created"
            )
        elif stage_one_tasks == stage_one_expected:
            reason = f"stage 1 scored, the challenger can still be crowned ({verdict.reason}); the big task is needed"
            logger.info(f"Text crown, boss round {completed_round.round_id}: {reason}")
            return RoundOutcome(deferred_reason=reason, needs_text_big_task=True)
        else:
            logger.error(
                f"Text crown, boss round {completed_round.round_id}: holds {stage_one_tasks} stage-1 task(s), expected "
                f"{stage_one_expected}; the boss retains"
            )
        winners = [boss_hotkey]
    else:
        winners = [challenger] if verdict.crowned else [boss_hotkey]
        outcome = "challenger crowned" if verdict.crowned else "boss retains"
        incomplete = "" if verdict.complete else f" ({verdict.decided} of the {t_cst.CROWN_TASKS} tasks decided)"
        logger.info(f"Text crown, boss round {completed_round.round_id}: {outcome}{incomplete} - {verdict.reason}")

    await _persist_boss_round_winners(boss_round, challenger, t_cst.TEXT_CROWN_WIN_MARGIN, "text", psql_db)
    return RoundOutcome(winners=winners)


def _image_boss_round_label(task_object) -> str:
    return f"boss round {task_object.model_type.value} {task_object.training_mode.value}"


async def _get_image_boss_round_outcome(
    completed_round: TournamentRoundData,
    round_tasks: list[TournamentTask],
    tournament: TournamentData,
    psql_db: PSQLDB,
) -> RoundOutcome:
    """Resolve the boss round of a planned image tournament on the crown rule (see crown.py).

    The head-to-heads are rounds 1-3 plus the boss-round tasks, all created together. A round that does not hold exactly the
    IMAGE_BOSS_ROUND_TASKS tasks leaves the verdict incomplete, so the boss retains; so does one that stopped early (its
    unplayed tasks are left out). An evaluation fault (a task
    where both sides trained and neither has a result) defers the round with the faulted task ids and persists nothing. The
    persisted per-task winners cover the boss-round tasks only.
    """
    boss_hotkey = EMISSION_BURN_HOTKEY
    challenger = await _boss_round_challenger(completed_round, round_tasks, psql_db)
    if challenger is None:
        logger.error(f"Boss round {completed_round.round_id}: no challenger found; the boss retains")
        return RoundOutcome(winners=[boss_hotkey])

    head_to_heads = await challenger_head_to_heads(tournament, challenger, round_tasks, psql_db)
    if head_to_heads.faulted_task_ids:
        faulted = head_to_heads.faulted_task_ids
        reason = f"evaluation fault: both sides trained and neither has a result on task(s) {', '.join(faulted)}"
        logger.error(f"Image crown, boss round {completed_round.round_id}: {reason}; the round is held")
        return RoundOutcome(deferred_reason=reason, evaluation_fault_task_ids=faulted)
    boss_round = head_to_heads.boss_round

    decided = head_to_heads.decided
    verdict = crown_verdict(decided)
    expected = t_cst.IMAGE_BOSS_ROUND_TASKS
    if len(boss_round) != expected and verdict.crowned_if_complete:
        # A round that stopped early, its unplayed tasks left out, had the crown out of reach already.
        logger.error(
            f"Image crown, boss round {completed_round.round_id}: holds {len(boss_round)} decided task(s), expected "
            f"{expected}; the boss retains"
        )
    _log_head_to_heads("Image crown", decided)
    outcome = "challenger crowned" if verdict.crowned else "boss retains"
    incomplete = "" if verdict.complete else f" ({verdict.decided} of the {t_cst.CROWN_TASKS} tasks decided)"
    logger.info(f"Image crown, boss round {completed_round.round_id}: {outcome}{incomplete} - {verdict.reason}")

    await _persist_boss_round_winners(boss_round, challenger, t_cst.IMAGE_CROWN_WIN_MARGIN, "image", psql_db)
    return RoundOutcome(winners=[challenger] if verdict.crowned else [boss_hotkey])


async def get_knockout_winners(
    completed_round: TournamentRoundData, round_tasks: list[TournamentTask], psql_db: PSQLDB, config: Config
) -> RoundOutcome:
    """Get winners from knockout round.

    Returns a deferred outcome when a boss round drew tasks and needs replacements added before it
    can be resolved; the caller must add those tasks rather than advance.
    """
    winners = []
    draw_resolution: BossRoundDrawResolution | None = None

    if not completed_round.is_final_round:
        for task in round_tasks:
            winner = await _resolve_knockout_task_winner(task, psql_db)
            if winner:
                winners.append(winner)
    else:
        # Boss round. Challenger must beat the boss by BOSS_ROUND_WIN_MARGIN per task.
        boss_hotkey = EMISSION_BURN_HOTKEY
        opponent_hotkey = None
        task_winners = []
        # How each continuous-SFT lineage went, feeding determine_boss_round_winner's dethrone gate.
        # Keyed by lineage so a lineage can never drop out of its own gate: what varies is whether
        # it ends up satisfied, not whether it is counted.
        continuous_sft_outcomes: dict[str, ContinuousSftLineageOutcome] = {}
        # Tasks that separated nothing. Excluded from every tally below and handed to the caller,
        # which adds one replacement task per draw so the round still resolves on a full set of
        # decided results. See BossRoundDrawResolution.
        drawn_task_ids: list[str] = []
        decider_task_types: list[TaskType] = []

        def _is_continuous_sft(task_obj) -> bool:
            return task_obj is not None and t_cst.is_continuous_sft_task(task_obj)

        def _lineage_outcome(task_obj) -> ContinuousSftLineageOutcome | None:
            """Register this lineage as present in the round, defaulting it to no result.

            Idempotent, so it is safe to call unconditionally per task and again when the task is
            awarded or recorded as a draw.
            """
            if not _is_continuous_sft(task_obj):
                return None
            lineage = t_cst.continuous_sft_lineage_from_ds(task_obj.ds)
            if lineage is None:
                return None
            return continuous_sft_outcomes.setdefault(lineage, ContinuousSftLineageOutcome(lineage=lineage))

        def _award(winner: str | None, task_obj) -> None:
            task_winners.append(winner)
            outcome = _lineage_outcome(task_obj)
            if outcome is not None and winner is not None:
                outcome.winner_hotkey = winner

        def _record_draw(task_id: str, task_obj) -> None:
            """Take a drawn task out of the tally and queue a stand-in for it.

            The stand-in mirrors the drawn task's type so the boss round keeps the mix it was built
            with, with one exception: a drawn continuous-SFT task is stood in for by a plain instruct
            task on a fresh dataset pull, not by another chunk of the same lineage. Two tasks on one
            lineage would share a single sequential train_index and leave the chain's carry-forward
            picking between them, and the lineage does not need a second attempt anyway - a draw
            already satisfies its dethrone gate. The stand-in is only there to top the tally back up.
            """
            drawn_task_ids.append(task_id)
            outcome = _lineage_outcome(task_obj)
            if outcome is not None:
                outcome.is_draw = True
            # Branch on what the task IS, not on whether its lineage parsed. _lineage_outcome
            # returns None for both "not continuous-SFT" and "continuous-SFT whose lineage is no
            # longer recognised" - a state warn_orphaned_continuous_sft_state exists to flag, and
            # one an edit to CONTINUOUS_SFT_LINEAGES between rounds produces. Treating the second as
            # the first queues a CHATTASK decider, which has no creation route, so the round retries
            # a task it can never build every 60 seconds forever.
            if _is_continuous_sft(task_obj):
                decider_task_types.append(TaskType.INSTRUCTTEXTTASK)
            else:
                decider_task_types.append(task_obj.task_type)

        # Get tournament info to determine the current champion and their consecutive wins
        tournament = await get_tournament(completed_round.tournament_id, psql_db)
        if not tournament:
            logger.error(f"Could not find tournament {completed_round.tournament_id}")
            return RoundOutcome()

        # Challenger must beat the boss by BOSS_ROUND_WIN_MARGIN on each task to win it.
        threshold_percentage = t_cst.BOSS_ROUND_WIN_MARGIN
        logger.info(f"Boss round using {threshold_percentage * 100:.1f}% win margin per task")

        # A task with nobody assigned to it never ran, so it holds no evidence about either side.
        # Scoring around it would charge somebody a loss on a task that never happened - and the
        # only way one gets here is a decider that was created but never made it back to PENDING for
        # node assignment (a crash, or a failure partway through creating a batch). Defer instead and
        # let the caller return the round to PENDING, which is what assigns them.
        #
        # Counted from task_nodes rather than get_nodes_assigned_to_task, which joins nodes: that
        # table is emptied and rebuilt for the netuid on every metagraph refresh, so a competitor
        # deregistering mid-tournament would make its tasks read as never assigned. This check would
        # then send the round back to PENDING, where assignment cannot find the missing node either,
        # and the round would stall for good - turning a guard against mis-scoring one task into a
        # wedge on the whole tournament.
        unassigned_task_ids = [
            task.task_id for task in round_tasks if not await count_hotkeys_assigned_to_task(task.task_id, psql_db)
        ]
        if unassigned_task_ids:
            reason = (
                f"{len(unassigned_task_ids)} boss-round task(s) have no assigned nodes and cannot have "
                f"run ({unassigned_task_ids}); returning the round to node assignment rather than "
                f"resolving around them"
            )
            logger.error(f"Boss round {completed_round.round_id}: {reason}")
            return RoundOutcome(deferred_reason=reason, unassigned_task_ids=unassigned_task_ids)

        if tournament.tournament_type == TournamentType.QUANT:
            return await _get_quant_boss_round_outcome(completed_round, round_tasks, tournament, psql_db)

        # A seeded text boss round is decided on its own crown rule and never draws, so it never reaches the draw tally below.
        if tournament.tournament_type == TournamentType.TEXT and await is_seeded_text_tournament(
            tournament.tournament_id, psql_db
        ):
            return await _get_seeded_text_boss_round_outcome(completed_round, round_tasks, tournament, psql_db)

        # A planned image boss round is decided on the image crown rule and never draws either.
        if tournament.tournament_type == TournamentType.IMAGE and await is_planned_image_tournament(
            tournament.tournament_id, psql_db
        ):
            return await _get_image_boss_round_outcome(completed_round, round_tasks, tournament, psql_db)

        for task in round_tasks:
            logger.info(f"Processing boss round task {task.task_id}")

            task_object = await get_task(task.task_id, psql_db)

            # Register the lineage before anything can skip the task. Several branches below bail
            # out with a bare `continue` - notably "both evaluation failed" - and if registration
            # rode on the award path those would leave the lineage out of continuous_sft_outcomes
            # entirely, taking the gate's count to zero and switching the strictest rule in the
            # tournament off. A lineage is in its own gate the moment its task exists; all that
            # varies afterwards is whether it ends up satisfied.
            _lineage_outcome(task_object)

            miner_results = await get_task_results_for_ranking(task.task_id, psql_db)
            if not miner_results:
                logger.warning(f"No valid results for boss round task {task.task_id}. Winner is base contestant.")
                _award(boss_hotkey, task_object)
                continue

            ranked_results = calculate_miner_ranking_and_scores(miner_results)

            boss_loss = None
            opponent_loss = None
            opponent_hotkey = None

            for result in ranked_results:
                if result.hotkey == boss_hotkey:
                    boss_loss = result.adjusted_loss
                else:
                    if opponent_hotkey is None:
                        opponent_hotkey = result.hotkey
                        opponent_loss = result.adjusted_loss

            if boss_loss is None or opponent_loss is None:
                logger.warning(f"Boss round task {task.task_id} missing boss or opponent loss")
                # Check training status to determine winner when evaluation results are missing
                training_statuses = await get_training_status_for_task_and_hotkeys(
                    task.task_id, [boss_hotkey, opponent_hotkey], psql_db
                )

                boss_training_success = training_statuses.get(boss_hotkey) == TrainingStatus.SUCCESS
                opponent_training_success = training_statuses.get(opponent_hotkey) == TrainingStatus.SUCCESS

                if opponent_training_success and not boss_training_success:
                    logger.info(f"Boss training failed, opponent succeeded - opponent wins task {task.task_id}")
                    _award(opponent_hotkey, task_object)
                elif boss_training_success and not opponent_training_success:
                    logger.info(f"Opponent training failed, boss succeeded - boss wins task {task.task_id}")
                    _award(boss_hotkey, task_object)
                elif not boss_training_success and not opponent_training_success:
                    logger.info(f"Both training failed - boss wins by default for task {task.task_id}")
                    _award(boss_hotkey, task_object)
                else:
                    # Both training succeeded but at least one has missing/invalid evaluation results
                    # Check who has valid evaluation results and award to them
                    boss_has_valid_eval = boss_loss is not None
                    opponent_has_valid_eval = opponent_loss is not None

                    if opponent_has_valid_eval and not boss_has_valid_eval:
                        logger.info(f"Boss evaluation failed, opponent succeeded - opponent wins task {task.task_id}")
                        _award(opponent_hotkey, task_object)
                    elif boss_has_valid_eval and not opponent_has_valid_eval:
                        logger.info(f"Opponent evaluation failed, boss succeeded - boss wins task {task.task_id}")
                        _award(boss_hotkey, task_object)
                    else:
                        logger.warning(
                            f"Both evaluation failed or both succeeded but missing results - skipping task {task.task_id}"
                        )
                continue

            logger.info(f"Boss round task {task.task_id}: Boss loss: {boss_loss:.6f}, Opponent loss: {opponent_loss:.6f}")

            verdict = await _resolve_boss_round_task_winner(
                task_id=task.task_id,
                task_object=task_object,
                boss_hotkey=boss_hotkey,
                opponent_hotkey=opponent_hotkey,
                boss_loss=boss_loss,
                opponent_loss=opponent_loss,
                threshold_percentage=threshold_percentage,
                psql_db=psql_db,
            )
            if verdict.is_draw:
                _record_draw(task.task_id, task_object)
            else:
                _award(verdict.winner_hotkey, task_object)

            # Persisted even for a draw: the score row still needs a holder, and the reason says it
            # was a draw. Only the dethrone tally ignores it.
            await update_threshold_adjusted_quality_scores_for_task(
                task_id=task.task_id,
                winner_hotkey=verdict.winner_hotkey,
                threshold_percentage=threshold_percentage,
                compared_hotkeys=[boss_hotkey, opponent_hotkey],
                psql_db=psql_db,
                basis=verdict.decided_by,
            )

        draw_resolution = _resolve_boss_round_draws(
            drawn_task_ids=drawn_task_ids,
            decider_task_types=decider_task_types,
            round_tasks=round_tasks,
            tournament_type=tournament.tournament_type,
        )
        if draw_resolution.needs_deciders:
            logger.info(
                f"Boss round {completed_round.round_id} deferred: {draw_resolution.reason}"
            )
            return RoundOutcome(deferred_reason=draw_resolution.reason, draw_resolution=draw_resolution)

        if draw_resolution.drawn_task_ids:
            logger.info(f"Boss round {completed_round.round_id}: {draw_resolution.reason}")

        # Pinned only when tasks were actually dropped for drawing, which by construction is text
        # only. Everything else keeps deriving the bar from its own resolved task count.
        expected_task_count = (
            t_cst.expected_boss_round_task_count(tournament.tournament_type) if draw_resolution.drawn_task_ids else None
        )
        boss_round_winner = determine_boss_round_winner(
            task_winners,
            boss_hotkey,
            tournament.tournament_type,
            list(continuous_sft_outcomes.values()),
            expected_task_count=expected_task_count,
        )

        winners = [boss_round_winner]

    return RoundOutcome(winners=winners, draw_resolution=draw_resolution)


async def find_groups_with_no_valid_scores(
    completed_round: TournamentRoundData, psql_db: PSQLDB
) -> list[EmptyScoreGroup]:
    """Group tasks that finished with participants but not a single usable score from a challenger of the group.

    A group can legitimately advance nobody — the boss retains, everyone is eliminated on a
    tie — but it can never legitimately produce *no scores at all*. That means the evaluation
    data was lost or never written, so any winner set derived from this round is wrong: the
    silent `continue` in the winner functions below would just drop the group and advance a
    smaller field. Callers use this to refuse advancement instead.

    Knockout rounds are decided per-pair rather than per-group, so they are not covered here.
    """
    if completed_round.round_type != RoundType.GROUP:
        return []

    round_tasks = await get_tournament_tasks(completed_round.round_id, psql_db)
    empty_groups: list[EmptyScoreGroup] = []

    for task in round_tasks:
        if not task.group_id:
            continue

        participants = await get_tournament_group_members(task.group_id, psql_db)
        if not participants:
            continue

        # Only the group's challengers count: the boss's entry on a round seed is scored with the round's task, so a round
        # whose challengers' results are all missing would otherwise pass on the boss's score alone.
        challengers = {participant.hotkey for participant in participants} - {EMISSION_BURN_HOTKEY}
        miner_results = await get_task_results_for_ranking(task.task_id, psql_db)
        ranked_results = calculate_miner_ranking_and_scores(miner_results) if miner_results else []
        has_valid_score = any(
            result.hotkey in challengers and result.adjusted_loss is not None and not np.isnan(result.adjusted_loss)
            for result in ranked_results
        )

        if not has_valid_score:
            empty_groups.append(
                EmptyScoreGroup(
                    group_id=task.group_id,
                    task_id=task.task_id,
                    participants=len(participants),
                )
            )

    return empty_groups


async def _small_tournament_ordered_hotkeys(round_tasks: list[TournamentTask], psql_db: PSQLDB) -> list[str]:
    """Full cumulative ranking for a multi-match single-group round (text R1; image R1)."""
    match_rankings: list[MatchRanking] = []
    match_losses: list[dict[str, float]] = []
    competitors: set[str] = set()
    for task in round_tasks:
        miner_results = await get_task_results_for_ranking(task.task_id, psql_db)
        if not miner_results:
            logger.warning(f"No valid results for multi-match group task {task.task_id}")
            continue

        ranked_results = calculate_miner_ranking_and_scores(miner_results)
        scored = [
            (result.hotkey, result.adjusted_loss)
            for result in ranked_results
            if result.adjusted_loss is not None and not np.isnan(result.adjusted_loss)
        ]
        if not scored:
            logger.warning(f"Multi-match group task {task.task_id} has no valid scores")
            continue

        scored.sort(key=lambda item: item[1])
        competitors.update(hotkey for hotkey, _loss in scored)
        match_rankings.append(MatchRanking(task_id=task.task_id, ranked_hotkeys=[hotkey for hotkey, _loss in scored]))
        match_losses.append({hotkey: loss for hotkey, loss in scored})

    total_matches = len(match_rankings)
    if total_matches == 0 or not competitors:
        return []

    standings: dict[str, GroupMatchStanding] = {}
    for hotkey in competitors:
        if hotkey == EMISSION_BURN_HOTKEY:
            continue
        total_rank = 0.0
        matches_attended = 0
        summed_loss = 0.0
        for ranking, losses in zip(match_rankings, match_losses, strict=True):
            if hotkey in ranking.ranked_hotkeys:
                total_rank += ranking.ranked_hotkeys.index(hotkey) + 1
                matches_attended += 1
                summed_loss += losses[hotkey]
            else:
                total_rank += len(ranking.ranked_hotkeys) + 1
                summed_loss += float("inf")
        standings[hotkey] = GroupMatchStanding(
            hotkey=hotkey,
            total_rank=total_rank,
            matches_attended=matches_attended,
            total_matches=total_matches,
            summed_loss=summed_loss,
        )

    ordered = sorted(
        standings.values(),
        key=lambda standing: (standing.has_error, standing.average_rank, standing.summed_loss, standing.hotkey),
    )
    logger.info(
        f"Multi-match group standings "
        f"{[(s.hotkey, round(s.average_rank, 3), round(s.summed_loss, 4), s.has_error) for s in ordered]}"
    )
    return [standing.hotkey for standing in ordered]


async def _get_small_tournament_group_winners(round_tasks: list[TournamentTask], psql_db: PSQLDB) -> list[str]:
    """Rank competitors across a multi-match single-group round (text R1; image R1)."""
    ordered = await _small_tournament_ordered_hotkeys(round_tasks, psql_db)
    winners = ordered[: t_cst.SMALL_TOURNAMENT_ADVANCE]
    logger.info(f"advancing top {len(winners)}: {winners}")
    return winners


async def plays_round_plan(tournament: TournamentData, psql_db: PSQLDB) -> bool:
    """Whether a tournament plays the round plan of rounds 1-3: compression, a seeded text tournament or a planned image
    tournament."""
    if tournament.tournament_type == TournamentType.QUANT:
        return True
    if tournament.tournament_type == TournamentType.TEXT:
        return await is_seeded_text_tournament(tournament.tournament_id, psql_db)
    return await is_planned_image_tournament(tournament.tournament_id, psql_db)


def take_standings_slots(ordered: list[str], exclude: set[str], slots: int) -> list[str]:
    """Walk a cumulative ranking, skipping excluded hotkeys, until ``slots`` are filled."""
    return [hotkey for hotkey in ordered if hotkey not in exclude][:slots]


async def select_round2_entrants(
    tournament: TournamentData,
    completed_round: TournamentRoundData,
    exclude_hotkeys: set[str],
    psql_db: PSQLDB,
) -> list[str]:
    """R2 challenger field after removing gate-eliminated miners and backfilling.

    Walk the R1 cumulative ranking until SMALL_TOURNAMENT_ADVANCE remain.
    """
    exclude = set(exclude_hotkeys) | {EMISSION_BURN_HOTKEY}
    round_tasks = await get_tournament_tasks(completed_round.round_id, psql_db)
    if tournament.tournament_type == TournamentType.QUANT:
        ordered = await _quant_ordered_hotkeys(
            round_tasks, psql_db, cohort=await _group_members_of_round(round_tasks, psql_db), slots_only=True
        )
        selected = take_standings_slots(ordered, exclude, t_cst.QUANT_ROUND_ONE_ADVANCE)
        logger.info(
            f"R2 backfill for {tournament.tournament_id}: excluded={sorted(exclude_hotkeys)}, selected={selected}"
        )
        return selected
    if tournament.tournament_type != TournamentType.QUANT and await plays_round_plan(tournament, psql_db):
        ordered = await planned_round_ordered_hotkeys(
            completed_round, round_tasks, tournament.tournament_type, psql_db, slots_only=True
        )
        selected = take_standings_slots(ordered, exclude, t_cst.round_plan(tournament.tournament_type)[0].advance)
        logger.info(
            f"R2 backfill for {tournament.tournament_id}: excluded={sorted(exclude_hotkeys)}, selected={selected}"
        )
        return selected
    ordered = await _small_tournament_ordered_hotkeys(round_tasks, psql_db)
    selected = take_standings_slots(ordered, exclude, t_cst.SMALL_TOURNAMENT_ADVANCE)
    logger.info(
        f"R2 backfill for {tournament.tournament_id}: excluded={sorted(exclude_hotkeys)}, selected={selected}"
    )
    return selected


def _match_order(scored: list[MinerResults], is_higher_better: bool) -> list[MinerResults]:
    """The ranking function's order when it ranked every result, else adjusted_loss in the task's direction.

    Every type reaching this path without a rank (instruct, image) ranks ascending.
    """
    if all(result.rank is not None for result in scored):
        return sorted(scored, key=lambda result: result.rank)
    return sorted(scored, key=lambda result: result.adjusted_loss, reverse=is_higher_better)


def _normalised_gap(metric: float, best: float, is_higher_better: bool) -> float:
    """Non-negative distance from the match's best metric, relative to it when it is positive."""
    if not math.isfinite(metric):
        return float("inf")
    gap = best - metric if is_higher_better else metric - best
    return gap / best if best > 0 else gap


def _match_gaps(metrics: dict[str, float], is_higher_better: bool) -> dict[str, float]:
    finite = [metric for metric in metrics.values() if math.isfinite(metric)]
    if not finite:
        return {hotkey: float("inf") for hotkey in metrics}
    best = max(finite) if is_higher_better else min(finite)
    return {hotkey: _normalised_gap(metric, best, is_higher_better) for hotkey, metric in metrics.items()}


def _is_over_cap(result: MinerResults) -> bool:
    return result.task_type == TaskType.QUANTFREEFORMTASK and result.passed_bar is False


def _match_gaps_for(ordered_results: list[MinerResults], metrics: dict[str, float], is_higher_better: bool) -> dict[str, float]:
    """Gaps on one match. A freeform task ranks under-cap entries on effective bytes and over-cap entries on their loss
    level, so the two are not compared: under-cap entries are measured against the best under-cap bytes, over-cap
    entries against the best loss level of every entry (an under-cap entry when there is one)."""
    over_cap = {result.hotkey for result in ordered_results if _is_over_cap(result)}
    if not over_cap:
        return _match_gaps(metrics, is_higher_better)
    gaps = _match_gaps({hotkey: metric for hotkey, metric in metrics.items() if hotkey not in over_cap}, is_higher_better)
    level_gaps = _match_gaps({result.hotkey: result.adjusted_loss for result in ordered_results}, is_higher_better)
    gaps.update({hotkey: level_gaps[hotkey] for hotkey in over_cap})
    return gaps


def _shared_positions(ordered_hotkeys: list[str], metrics: dict[str, float]) -> dict[str, int]:
    """1-based positions in a match's ranking order, an entry with exactly the previous entry's metric taking that entry's
    position (equal metrics are adjacent in the ranking order)."""
    positions: dict[str, int] = {}
    for index, hotkey in enumerate(ordered_hotkeys):
        tied = index > 0 and metrics[hotkey] == metrics[ordered_hotkeys[index - 1]]
        positions[hotkey] = positions[ordered_hotkeys[index - 1]] if tied else index + 1
    return positions


def _standing_log_row(standing: GroupMatchStanding) -> tuple[str, float, float, float, bool]:
    return (
        standing.hotkey,
        round(standing.average_rank, 3),
        round(standing.summed_loss, 4),
        round(standing.summed_gap, 4),
        standing.has_error,
    )


async def _small_tournament_standings(
    round_tasks: list[TournamentTask],
    psql_db: PSQLDB,
    cohort: set[str] | None = None,
    recent_round_id: str | None = None,
    include_boss: bool = False,
    share_tied_ranks: bool = False,
) -> list[GroupMatchStanding]:
    """Cumulative standings for a single-group round, over one or more matches, best first.

    The boss (EMISSION_BURN_HOTKEY) takes no standing unless ``include_boss`` (and, with a ``cohort``, it is in the cohort).

    With a ``cohort``, results of hotkeys outside it are dropped before ranking, so ranks are taken within the
    surviving cohort and a cohort member absent from a match ranks last on it. ``recent_round_id`` marks the
    matches of the most recent round played, whose average rank is reported as recent_round_rank (default: the round of
    the last task). Ordered by average rank, then (quant only) the most first places, then summed normalised gap, then
    the better average rank in the most recent round, then hotkey (only entries level on all of these, such as two
    entries with no valid result on any task, reach it).

    ``share_tied_ranks`` gives entries with exactly the same metric on a match the same rank on it (the best of their
    positions) instead of their positions in the ranking order; advancement never sets it.
    """
    match_rankings: list[MatchRanking] = []
    match_losses: list[dict[str, float]] = []
    match_gaps: list[dict[str, float]] = []
    match_is_recent_round: list[bool] = []
    match_positions: list[dict[str, int]] = []
    is_quant = False
    if recent_round_id is None and round_tasks:
        recent_round_id = round_tasks[-1].round_id
    competitors: set[str] = set(cohort or ())
    recent_round_scored = False
    for task in round_tasks:
        miner_results = await get_task_results_for_ranking(task.task_id, psql_db)
        # Any result on the round, the boss's and those outside the cohort included, means the round was scored.
        recent_round_scored = recent_round_scored or (bool(miner_results) and task.round_id == recent_round_id)
        if cohort is not None:
            miner_results = [result for result in miner_results if result.hotkey in cohort]
        if not miner_results:
            logger.warning(f"No valid results for multi-match group task {task.task_id}")
            continue

        ranked_results = calculate_miner_ranking_and_scores(miner_results)
        scored = [
            result
            for result in ranked_results
            if result.adjusted_loss is not None and not np.isnan(result.adjusted_loss)
        ]
        if not scored:
            logger.warning(f"Multi-match group task {task.task_id} has no valid scores")
            continue

        is_higher_better = higher_is_better(scored[0].task_type)
        ordered_results = _match_order(scored, is_higher_better)
        competitors.update(result.hotkey for result in ordered_results)
        match_rankings.append(
            MatchRanking(task_id=task.task_id, ranked_hotkeys=[result.hotkey for result in ordered_results])
        )
        match_losses.append({result.hotkey: result.adjusted_loss for result in ordered_results})
        metrics = {
            result.hotkey: result.adjusted_loss if result.rank_metric is None else result.rank_metric
            for result in ordered_results
        }
        match_positions.append(
            _shared_positions([result.hotkey for result in ordered_results], metrics)
            if share_tied_ranks
            else {result.hotkey: position for position, result in enumerate(ordered_results, start=1)}
        )
        match_gaps.append(_match_gaps_for(ordered_results, metrics, is_higher_better))
        is_quant = is_quant or scored[0].task_type in QUANT_TASK_TYPES
        match_is_recent_round.append(task.round_id == recent_round_id)

    total_matches = len(match_rankings)
    if total_matches == 0 or not competitors:
        return []

    standings: dict[str, GroupMatchStanding] = {}
    for hotkey in competitors:
        if hotkey == EMISSION_BURN_HOTKEY and not include_boss:
            continue
        total_rank = 0.0
        recent_round_rank = 0.0
        recent_round_matches = 0
        recent_round_attended = 0
        matches_attended = 0
        summed_loss = 0.0
        summed_gap = 0.0
        first_places = 0
        for ranking, positions, losses, gaps, is_recent_round in zip(
            match_rankings, match_positions, match_losses, match_gaps, match_is_recent_round, strict=True
        ):
            if hotkey in positions:
                rank = positions[hotkey]
                first_places += rank == 1
                matches_attended += 1
                summed_loss += losses[hotkey]
                summed_gap += gaps[hotkey]
            else:
                rank = len(ranking.ranked_hotkeys) + 1
                summed_loss += float("inf")
                summed_gap += float("inf")
            total_rank += rank
            if is_recent_round:
                recent_round_rank += rank
                recent_round_matches += 1
                # A compression scored fail (loss inf) ranks but is no result: it takes no advancement slot.
                recent_round_attended += hotkey in positions and math.isfinite(losses[hotkey])
        standings[hotkey] = GroupMatchStanding(
            hotkey=hotkey,
            total_rank=total_rank,
            matches_attended=matches_attended,
            total_matches=total_matches,
            summed_loss=summed_loss,
            summed_gap=summed_gap,
            first_places=first_places,
            recent_round_rank=recent_round_rank / recent_round_matches if recent_round_matches else 0.0,
            recent_round_matches=recent_round_matches,
            recent_round_attended=recent_round_attended,
            recent_round_scored=recent_round_scored,
        )

    ordered = sorted(
        standings.values(),
        key=lambda standing: (
            standing.has_error,
            standing.average_rank,
            -standing.first_places if is_quant else 0,
            standing.summed_gap,
            standing.recent_round_rank,
            standing.hotkey,
        ),
    )
    logger.info(
        f"Multi-match group standings (hotkey, average_rank, summed_loss, summed_gap, has_error, "
        f"recent_round_rank, first_places) "
        f"{[(*_standing_log_row(s), round(s.recent_round_rank, 3), s.first_places) for s in ordered]}"
    )
    return ordered


def _standing_hotkeys(standings: list[GroupMatchStanding], slots_only: bool) -> list[str]:
    """Hotkeys in standings order; with ``slots_only``, only the entries that may take an advancement slot: a miner with no
    valid result in the most recent round never takes one (WanderingWeights, 2026-12-28)."""
    return [standing.hotkey for standing in standings if not slots_only or standing.has_recent_result]


async def _quant_ordered_hotkeys(
    round_tasks: list[TournamentTask], psql_db: PSQLDB, cohort: set[str] | None = None, slots_only: bool = False
) -> list[str]:
    """Full cumulative ranking for a quant single-group round, over one or more matches."""
    standings = await _small_tournament_standings(round_tasks, psql_db, cohort)
    return _standing_hotkeys(standings, slots_only)


async def _cumulative_standings(
    tournament_id: str,
    completed_round: TournamentRoundData,
    psql_db: PSQLDB,
    cohort: set[str] | None = None,
) -> list[GroupMatchStanding]:
    """Standings over every task of rounds 1..completed_round, ranked within ``cohort``.

    The cohort defaults to the completed round's group. Ranks are taken within it, so passing a smaller
    cohort re-ranks the survivors exactly as the final standings will.
    """
    rounds = await get_tournament_rounds(tournament_id, psql_db)
    played = sorted((r for r in rounds if r.round_number <= completed_round.round_number), key=lambda r: r.round_number)
    tasks_by_round = [await get_tournament_tasks(r.round_id, psql_db) for r in played]
    current_tasks = tasks_by_round[-1] if tasks_by_round else []
    group_ids = {task.group_id for task in current_tasks if task.group_id}
    if len(group_ids) != 1:
        return []
    if cohort is None:
        cohort = {member.hotkey for member in await get_tournament_group_members(group_ids.pop(), psql_db)}
    all_tasks = [task for round_tasks in tasks_by_round for task in round_tasks]
    return await _small_tournament_standings(
        all_tasks,
        psql_db,
        cohort,
        recent_round_id=played[-1].round_id,
    )


async def _quant_cumulative_ordered_hotkeys(
    tournament_id: str, completed_round: TournamentRoundData, psql_db: PSQLDB, slots_only: bool = False
) -> list[str]:
    """Cohort ranking over every task of rounds 1..completed_round, ranks taken within the completed round's group."""
    standings = await _cumulative_standings(tournament_id, completed_round, psql_db)
    return _standing_hotkeys(standings, slots_only)


def _best_margin(sums: dict[str, int], hotkey: str) -> int:
    """Smallest achievable (own total - best rival total) after a R3 that ranks the cohort 1..n.

    Zero or below means the member can finish top or joint top. R1+R2 rank sums are ``sums``; every
    permutation of R3 ranks is tried, so the best case is exact whatever the tie-break.
    """
    others = [other for other in sums if other != hotkey]
    members = [hotkey, *others]
    margins = []
    for round3_ranks in permutations(range(1, len(members) + 1)):
        totals = {member: sums[member] + rank for member, rank in zip(members, round3_ranks, strict=True)}
        margins.append(totals[hotkey] - min(totals[other] for other in others))
    return min(margins)


def round3_viability_verdicts(ranks: dict[str, FirstTwoRoundRanks]) -> list[Round3ViabilityVerdict]:
    """Per member: can they still finish top or joint top over R1+R2+R3, given their cohort R1/R2 ranks."""
    sums = {hotkey: pair.round1 + pair.round2 for hotkey, pair in ranks.items()}
    verdicts = []
    for hotkey, pair in ranks.items():
        margin = 0 if len(ranks) == 1 else _best_margin(sums, hotkey)
        verdicts.append(
            Round3ViabilityVerdict(
                hotkey=hotkey,
                round1_rank=pair.round1,
                round2_rank=pair.round2,
                viable=margin <= 0,
                best_case_margin=margin,
            )
        )
    return verdicts


def _first_two_round_ranks(standing: GroupMatchStanding) -> FirstTwoRoundRanks:
    """R1 and R2 cohort ranks of a two-round standing (one task per round): R2 is the most recent round's rank."""
    round2 = int(round(standing.recent_round_rank))
    return FirstTwoRoundRanks(round1=int(round(standing.total_rank)) - round2, round2=round2)


def _log_round3_viability(cohort_size: int, verdicts: list[Round3ViabilityVerdict]) -> None:
    for verdict in verdicts:
        outcome = (
            "viable (can still finish top or joint top)"
            if verdict.viable
            else f"DROPPED (best case still {verdict.best_case_margin} behind the best rival)"
        )
        logger.info(
            f"R3 viability, cohort of {cohort_size}: {verdict.hotkey} R1 rank {verdict.round1_rank}, "
            f"R2 rank {verdict.round2_rank}, sum {verdict.round1_rank + verdict.round2_rank}: {outcome}"
        )


async def round3_viable_winners(
    tournament_id: str, completed_round: TournamentRoundData, advancing: list[str], psql_db: PSQLDB
) -> list[str]:
    """Drop advancing miners that can no longer finish top or joint top after R3, to a fixed point.

    Ranks are recomputed within the reduced cohort on every pass, exactly as the final standings will.
    A lone survivor still plays R3: its R3 result against the boss's is one of the crown's head-to-heads.
    """
    cohort = set(advancing)
    while len(cohort) > 1:
        standings = await _cumulative_standings(tournament_id, completed_round, psql_db, cohort)
        ranks = {standing.hotkey: _first_two_round_ranks(standing) for standing in standings}
        if set(ranks) != cohort:
            logger.warning(f"R3 viability skipped: standings {sorted(ranks)} do not cover cohort {sorted(cohort)}")
            return list(advancing)
        verdicts = round3_viability_verdicts(ranks)
        _log_round3_viability(len(cohort), verdicts)
        viable = {verdict.hotkey for verdict in verdicts if verdict.viable}
        if not viable:
            logger.error("R3 viability left nobody viable, which cannot happen; keeping the cohort")
            break
        if viable == cohort:
            break
        cohort = viable
    kept = [hotkey for hotkey in advancing if hotkey in cohort]
    logger.info(f"R3 viability: {len(kept)} of {len(advancing)} advance to R3: {kept}")
    return kept


async def quant_cumulative_winners(
    tournament_id: str, completed_round: TournamentRoundData, advance: int, psql_db: PSQLDB
) -> list[str]:
    """Top ``advance`` of a quant single-group round by mean rank over rounds 1..N within the surviving cohort."""
    ordered = await _quant_cumulative_ordered_hotkeys(tournament_id, completed_round, psql_db, slots_only=True)
    winners = ordered[:advance]
    logger.info(f"advancing top {len(winners)} after round {completed_round.round_number}: {winners}")
    return winners


async def _round_two_advance_set_ordered_hotkeys(
    tournament_id: str, round_two: TournamentRoundData, psql_db: PSQLDB
) -> list[str]:
    """R1+R2 standings among the miners that advanced from round 2 (its top QUANT_ROUND_TWO_ADVANCE, including any the round-3
    viability cut then dropped), re-ranked within that cohort."""
    ordered = await _quant_cumulative_ordered_hotkeys(tournament_id, round_two, psql_db, slots_only=True)
    advanced = set(ordered[: t_cst.QUANT_ROUND_TWO_ADVANCE])
    standings = await _cumulative_standings(tournament_id, round_two, psql_db, advanced)
    return [standing.hotkey for standing in standings]


async def get_quant_pre_boss_runner_up(
    tournament_id: str,
    final_round: TournamentRoundData,
    challenger_hotkey: str,
    psql_db: PSQLDB,
) -> str | None:
    """Third place of a quant tournament whose boss round was played: get_quant_round_runner_up of the round before it.
    None when that round is missing."""
    rounds = await get_tournament_rounds(tournament_id, psql_db)
    pre_boss = next((r for r in rounds if r.round_number == final_round.round_number - 1), None)
    if not pre_boss:
        return None
    return await get_quant_round_runner_up(tournament_id, pre_boss, challenger_hotkey, psql_db)


async def get_quant_round_runner_up(
    tournament_id: str, pre_boss: TournamentRoundData, challenger_hotkey: str, psql_db: PSQLDB
) -> str | None:
    """Third place of a quant tournament, whether the boss round is then played or skipped: the best miner other than the
    challenger and the boss in the cumulative standings of the group round that sent ``challenger_hotkey`` to the boss.

    When that round's group names nobody else (the round-3 viability cut left the challenger alone), third place comes from
    the R1+R2 standings among the miners that advanced from round 2, re-ranked within them
    (_round_two_advance_set_ordered_hotkeys); the same applies when the round before the boss is round 2. None when the round
    is not a non-final GROUP round or no other miner is ranked.
    """
    if pre_boss.round_type != RoundType.GROUP or pre_boss.is_final_round:
        return None

    def runner_up(ordered: list[str]) -> str | None:
        return next((hotkey for hotkey in ordered if hotkey not in (challenger_hotkey, EMISSION_BURN_HOTKEY)), None)

    round_two = pre_boss
    if pre_boss.round_number != 2:
        third = runner_up(await _quant_cumulative_ordered_hotkeys(tournament_id, pre_boss, psql_db))
        if third is not None or pre_boss.round_number < 2:
            return third
        rounds = await get_tournament_rounds(tournament_id, psql_db)
        round_two = next((r for r in rounds if r.round_number == 2 and r.round_type == RoundType.GROUP), None)
        if round_two is None:
            return None
        logger.info(
            f"Tournament {tournament_id}: round {pre_boss.round_number} names no miner after {challenger_hotkey}; third place "
            f"comes from the R1+R2 standings of the miners that advanced from round 2"
        )
    return runner_up(await _round_two_advance_set_ordered_hotkeys(tournament_id, round_two, psql_db))


async def _get_quant_group_winners(
    completed_round: TournamentRoundData, round_tasks: list[TournamentTask], psql_db: PSQLDB
) -> list[str]:
    """Winners of a quant single-group round: round 1 by its own ranking, rounds 2 and 3 by the cumulative standings."""
    if completed_round.round_number == 1:
        # Ranked among the round's challengers only: the boss's entry on the round seed never takes a slot.
        ordered = await _quant_ordered_hotkeys(
            round_tasks, psql_db, cohort=await _group_members_of_round(round_tasks, psql_db), slots_only=True
        )
        winners = ordered[: t_cst.QUANT_ROUND_ONE_ADVANCE]
        logger.info(f"advancing top {len(winners)}: {winners}")
        return winners
    if completed_round.round_number == 2:
        advancing = await quant_cumulative_winners(
            completed_round.tournament_id, completed_round, t_cst.QUANT_ROUND_TWO_ADVANCE, psql_db
        )
        return await round3_viable_winners(completed_round.tournament_id, completed_round, advancing, psql_db)
    return await quant_cumulative_winners(
        completed_round.tournament_id, completed_round, t_cst.QUANT_ROUND_THREE_ADVANCE, psql_db
    )



async def _group_members_of_round(round_tasks: list[TournamentTask], psql_db: PSQLDB) -> set[str]:
    """The hotkeys of the group(s) the round's tasks belong to: the round's challengers (the boss is never a member of a
    round of the round plan; its entry is on the round's task)."""
    group_ids = {task.group_id for task in round_tasks if task.group_id}
    members: set[str] = set()
    for group_id in group_ids:
        members.update(member.hotkey for member in await get_tournament_group_members(group_id, psql_db))
    return members


def _planned_round_spec(tournament_type: TournamentType, round_number: int) -> TextRoundSpec | ImageRoundSpec:
    return next(spec for spec in t_cst.round_plan(tournament_type) if spec.round_number == round_number)


async def round_task_eligible(
    completed_round: TournamentRoundData, round_tasks: list[TournamentTask], tournament_type: TournamentType, psql_db: PSQLDB
) -> set[str] | None:
    """The miners a planned round may advance under its spec's round_task_top: the top round_task_top of the group's members
    on the round's own task, among those with a valid result on it. None when the round has no such limit."""
    spec = _planned_round_spec(tournament_type, completed_round.round_number)
    top = spec.round_task_top if isinstance(spec, TextRoundSpec) else None
    if top is None:
        return None
    cohort = await _group_members_of_round(round_tasks, psql_db)
    standings = await _small_tournament_standings(round_tasks, psql_db, cohort)
    eligible = [standing.hotkey for standing in standings if not standing.has_error][:top]
    logger.info(
        f"Round {completed_round.round_number} of {completed_round.tournament_id}: only the top {top} on the round's task "
        f"may advance: {eligible}"
    )
    return set(eligible)


async def task_top_scorers(task: TournamentTask, psql_db: PSQLDB, exclude: set[str] | None = None) -> list[str]:
    """The miners other than the boss with the best score on one task: first in the order the round ranking puts the
    task's entries (_small_tournament_standings on that task alone, as round_task_eligible ranks a round's own task), with
    exactly equal scores sharing a rank, so every miner tied on the best score is returned, best first in that order.
    Miners in ``exclude`` are passed over. None when no miner has a valid result on the task."""
    standings = [
        standing
        for standing in await _small_tournament_standings([task], psql_db, share_tied_ranks=True)
        if not standing.has_error and standing.hotkey not in (exclude or set())
    ]
    if not standings:
        return []
    best = min(standing.average_rank for standing in standings)
    return [standing.hotkey for standing in standings if standing.average_rank == best]


async def planned_round_ordered_hotkeys(
    completed_round: TournamentRoundData,
    round_tasks: list[TournamentTask],
    tournament_type: TournamentType,
    psql_db: PSQLDB,
    slots_only: bool = False,
) -> list[str]:
    """Advancement order of a seeded text or planned image round: round 1 by its own task, rounds 2 and 3 by average rank
    over every round played so far (_quant_cumulative_ordered_hotkeys, as in compression). Ranked among the group's members,
    so the boss's result on the round's task never takes a slot (its rank in the round is round_ranks_with_boss). With
    ``slots_only``, members with no valid result in the round are left out: they never take a slot.

    A round limited by round_task_top puts the miners it may advance first, each part in average-rank order."""
    if completed_round.round_number == 1:
        cohort = await _group_members_of_round(round_tasks, psql_db)
        return await _quant_ordered_hotkeys(round_tasks, psql_db, cohort=cohort, slots_only=slots_only)
    ordered = await _quant_cumulative_ordered_hotkeys(
        completed_round.tournament_id, completed_round, psql_db, slots_only=slots_only
    )
    eligible = await round_task_eligible(completed_round, round_tasks, tournament_type, psql_db)
    if eligible is None:
        return ordered
    return [hotkey for hotkey in ordered if hotkey in eligible] + [hotkey for hotkey in ordered if hotkey not in eligible]


async def get_planned_group_winners(
    completed_round: TournamentRoundData, round_tasks: list[TournamentTask], tournament_type: TournamentType, psql_db: PSQLDB
) -> list[str]:
    """Winners of a seeded text or planned image tournament's single-group round: the top advance of the tournament's round
    plan among its members by planned_round_ordered_hotkeys, taken only from the miners round_task_eligible allows."""
    advance = _planned_round_spec(tournament_type, completed_round.round_number).advance
    ordered = await planned_round_ordered_hotkeys(completed_round, round_tasks, tournament_type, psql_db, slots_only=True)
    eligible = await round_task_eligible(completed_round, round_tasks, tournament_type, psql_db)
    winners = [hotkey for hotkey in ordered if hotkey != EMISSION_BURN_HOTKEY and (eligible is None or hotkey in eligible)]
    winners = winners[:advance]
    logger.info(
        f"advancing top {len(winners)} of {tournament_type.value} round {completed_round.round_number}: {winners}"
    )
    return winners


async def get_group_winners(
    completed_round: TournamentRoundData, round_tasks: list[TournamentTask], psql_db: PSQLDB, config: Config = None
) -> list[str]:
    """Get winners from group round based on adjusted loss scores."""

    distinct_groups = {task.group_id for task in round_tasks}
    if len(distinct_groups) == 1 and not completed_round.is_final_round:
        tournament = await get_tournament(completed_round.tournament_id, psql_db)
        if tournament is not None and tournament.tournament_type == TournamentType.QUANT:
            return await _get_quant_group_winners(completed_round, round_tasks, psql_db)
        if (
            tournament is not None
            and await plays_round_plan(tournament, psql_db)
            and completed_round.round_number in {spec.round_number for spec in t_cst.round_plan(tournament.tournament_type)}
        ):
            return await get_planned_group_winners(completed_round, round_tasks, tournament.tournament_type, psql_db)
    if completed_round.round_number == 1 and len(round_tasks) > 1 and len(distinct_groups) == 1:
        return await _get_small_tournament_group_winners(round_tasks, psql_db)

    # Determine how many winners to advance
    if completed_round.is_final_round:
        TOP_WINNERS_TO_ADVANCE = 1
    else:
        TOP_WINNERS_TO_ADVANCE = 8

    all_winners = []

    for task in round_tasks:
        group_id = task.group_id
        task_id = task.task_id

        logger.info(f"Processing group {group_id} in round {completed_round.round_id}")

        participants = await get_tournament_group_members(group_id, psql_db)
        participant_hotkeys = [p.hotkey for p in participants]
        logger.info(f"Group {group_id} and task {task_id} have {len(participant_hotkeys)} participants")

        if not participant_hotkeys:
            logger.warning(f"Group {group_id} has no participants")
            continue

        miner_results = await get_task_results_for_ranking(task_id, psql_db)
        if not miner_results:
            logger.warning(f"No valid results for task {task_id}")
            continue

        ranked_results = calculate_miner_ranking_and_scores(miner_results)

        participant_scores = {}
        for result in ranked_results:
            hotkey = result.hotkey
            adjusted_loss = result.adjusted_loss

            if adjusted_loss is None or np.isnan(adjusted_loss):
                continue

            participant_scores[hotkey] = adjusted_loss

        if not participant_scores:
            logger.warning(f"Group {group_id} has no valid scores - proceeding with no winners")
            continue

        task_object = await get_task(task_id, psql_db)
        higher_is_better = task_object and task_object.task_type in (TaskType.ENVIRONMENTTASK, TaskType.GRPOTASK)

        sorted_participants = sorted(participant_scores.items(), key=lambda x: x[1], reverse=higher_is_better)
        ranking_direction = "descending (higher is better)" if higher_is_better else "ascending (lower is better)"

        logger.info(
            f"Group {group_id} participants sorted by adjusted loss ({ranking_direction}): "
            f"{[(hotkey, f'{loss:.6f}') for hotkey, loss in sorted_participants]}"
        )

        num_to_advance = min(TOP_WINNERS_TO_ADVANCE, len(sorted_participants))
        group_winners = [hotkey for hotkey, _ in sorted_participants[:num_to_advance]]

        logger.info(f"Group {group_id}: Advancing top {num_to_advance} by adjusted loss: {group_winners}")
        all_winners.extend(group_winners)

    return all_winners

async def get_round_winners(completed_round: TournamentRoundData, psql_db: PSQLDB, config: Config) -> RoundOutcome:
    """Get winners from the completed round.

    A deferred outcome means the round gained tasks and is not resolvable yet - the caller must add
    them and wait, not advance. Distinguishing that from an empty winner list matters: an empty list
    means the boss retained by default and ends the tournament.
    """
    round_tasks = await get_tournament_tasks(completed_round.round_id, psql_db)

    if completed_round.round_type == RoundType.KNOCKOUT:
        outcome = await get_knockout_winners(completed_round, round_tasks, psql_db, config)
    else:
        outcome = RoundOutcome(winners=await get_group_winners(completed_round, round_tasks, psql_db, config))

    if outcome.is_deferred:
        return outcome

    unique_winners = list(dict.fromkeys(outcome.winners))
    if len(outcome.winners) != len(unique_winners):
        logger.info(
            f"Removed {len(outcome.winners) - len(unique_winners)} duplicate winners from round {completed_round.round_id}"
        )
        logger.info(f"Original winners: {outcome.winners}")
        logger.info(f"Unique winners: {unique_winners}")

    return outcome.model_copy(update={"winners": unique_winners})


def _standing_tie_key(standing: GroupMatchStanding) -> tuple[bool, float, float, float]:
    """Everything the standings order on before the hotkey."""
    return standing.has_error, standing.average_rank, standing.summed_gap, standing.recent_round_rank


def _shared_standing_ranks(standings: list[GroupMatchStanding]) -> dict[str, int]:
    """1-based ranks of ordered standings, where entries level on everything before the hotkey share the best of
    their positions: the hotkey orders them but never ranks one ahead of another."""
    ranks: dict[str, int] = {}
    for index, standing in enumerate(standings):
        level = index > 0 and _standing_tie_key(standing) == _standing_tie_key(standings[index - 1])
        ranks[standing.hotkey] = ranks[standings[index - 1].hotkey] if level else index + 1
    return ranks


async def _round_ranks_with_boss(round_data: TournamentRoundData, psql_db: PSQLDB) -> RoundRanks:
    """Ranks of the round's challengers and the boss on the round's task, ranked together in the standings order the
    challengers are advanced on. An entry with no valid result ranks behind every valid entry. Ties share a rank: entries
    with exactly the same metric on the task, and so every entry with no valid result, take the same rank
    (_shared_standing_ranks), so neither the ranking order nor the hotkey puts the boss ahead of a contender it tied."""
    tasks = await get_tournament_tasks(round_data.round_id, psql_db)
    field = await _group_members_of_round(tasks, psql_db) | {EMISSION_BURN_HOTKEY}
    standings = await _small_tournament_standings(tasks, psql_db, cohort=field, include_boss=True, share_tied_ranks=True)
    return RoundRanks(
        round_number=round_data.round_number,
        round_id=round_data.round_id,
        task_ids=[str(task.task_id) for task in tasks],
        ranks=_shared_standing_ranks(standings),
    )


async def round_ranks_with_boss(tournament_id: str, psql_db: PSQLDB) -> TournamentRoundRanks:
    """Per-round ranks of the boss and every challenger in rounds 1-3 of a seeded text, planned image or quant tournament,
    recomputed from the stored results (so also after the tournament completed).

    Each round's field is its group's challengers plus the boss, ranked on that round's task by the order advancement uses
    (rank on the task, then the normalised gap), entries tied on the task sharing a rank (_round_ranks_with_boss); the boss
    never takes an advancement slot, this only places it. A round that was not played is absent.
    """
    tournament = await get_tournament(tournament_id, psql_db)
    if tournament is None:
        raise ValueError(f"Tournament {tournament_id} not found")
    round_numbers = {spec.round_number for spec in t_cst.round_plan(tournament.tournament_type)}
    rounds = sorted(
        (
            round_data
            for round_data in await get_tournament_rounds(tournament_id, psql_db)
            if round_data.round_number in round_numbers and not round_data.is_final_round
        ),
        key=lambda round_data: round_data.round_number,
    )
    return TournamentRoundRanks(
        tournament_id=tournament_id, rounds=[await _round_ranks_with_boss(round_data, psql_db) for round_data in rounds]
    )


async def count_round_one_above_boss(tournament_id: str, psql_db: PSQLDB) -> int | None:
    """How many challengers ranked strictly above the boss in round 1, ranked together as in round_ranks_with_boss.

    The emission balancer counts these as a tournament's contenders. Where the boss has no round-1 result
    (tournaments from before the boss played round 1) it ranks behind every valid entry, so every challenger with a valid
    round-1 result counts. None when the tournament has no round 1.
    """
    round_one = next(
        (
            round_data
            for round_data in await get_tournament_rounds(tournament_id, psql_db)
            if round_data.round_number == 1 and not round_data.is_final_round
        ),
        None,
    )
    if round_one is None:
        return None
    ranks = (await _round_ranks_with_boss(round_one, psql_db)).ranks
    boss_rank = ranks.get(EMISSION_BURN_HOTKEY)
    if boss_rank is None:
        return None
    return sum(1 for hotkey, rank in ranks.items() if hotkey != EMISSION_BURN_HOTKEY and rank < boss_rank)
