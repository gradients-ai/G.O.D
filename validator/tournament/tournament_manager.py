import asyncio
import math
import random
import re
import time
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Collection
from uuid import UUID

from fiber.chain.models import Node
from pydantic import BaseModel

import validator.db.constants as db_cst
import validator.infrastructure.service_constants as service_cst
from core.constants.environments import TrainingStartPoint
from core.datasets.whitelist import validate_requested_datasets
from core.git import sanitize_git_text
from core.logging import LogContext
from core.logging import get_logger
from core.models.payload_models import TrainingRepoResponse
from core.models.task_models import QUANT_TASK_TYPES
from core.models.task_models import TEXT_TASK_TYPES
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.app.config import Config
from validator.db.database import PSQLDB
from validator.db.sql import submissions_and_scoring as submissions_and_scoring_sql
from validator.db.sql import task_failure_reviews as task_failure_reviews_sql
from validator.db.sql import tasks as task_sql
from validator.db.sql import tournament_seeds as seeds_sql
from validator.db.sql.continuous_sft import advance_continuous_sft_state
from validator.db.sql.nodes import get_all_nodes
from validator.db.sql.nodes import get_node_by_hotkey
from validator.db.sql.tournaments import activate_pending_tournament
from validator.db.sql.tournaments import add_tournament_participants
from validator.db.sql.tournaments import create_tournament
from validator.db.sql.tournaments import eliminate_tournament_participants
from validator.db.sql.tournaments import enroll_tournament_participant_with_fee
from validator.db.sql.tournaments import get_active_tournament
from validator.db.sql.tournaments import get_latest_completed_tournament
from validator.db.sql.tournaments import get_latest_tournament_with_created_at
from validator.db.sql.tournaments import get_tournament
from validator.db.sql.tournaments import get_tournament_group_members
from validator.db.sql.tournaments import get_tournament_groups
from validator.db.sql.tournaments import get_tournament_pairs
from validator.db.sql.tournaments import get_tournament_participant
from validator.db.sql.tournaments import get_tournament_participants
from validator.db.sql.tournaments import get_tournament_rounds
from validator.db.sql.tournaments import get_tournament_rounds_with_status
from validator.db.sql.tournaments import get_tournament_tasks
from validator.db.sql.tournaments import get_tournaments_with_status
from validator.db.sql.tournaments import get_training_status_for_task
from validator.db.sql.tournaments import insert_tournament_groups_with_members
from validator.db.sql.tournaments import insert_tournament_pairs
from validator.db.sql.tournaments import insert_tournament_round
from validator.db.sql.tournaments import is_planned_image_tournament
from validator.db.sql.tournaments import reactivate_tournament_participants
from validator.db.sql.tournaments import set_tournament_participant_decoder_snapshot
from validator.db.sql.tournaments import store_boss_rank_comparisons
from validator.db.sql.tournaments import update_round_status
from validator.db.sql.tournaments import update_tournament_participant_backup_repo
from validator.db.sql.tournaments import update_tournament_placements
from validator.db.sql.tournaments import update_tournament_winner_hotkey
from validator.infrastructure.content_service import process_non_stream_fiber_get
from validator.infrastructure.service_constants import TRAINING_REPO_ENDPOINT
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.tasks import RANKED_REASON_PREFIXES
from validator.tasks.models import AnyTypeTask
from validator.tournament import classification as cls_cst
from validator.tournament import constants as t_cst
from validator.tournament.benchmark_utils import create_benchmark_tasks_for_tournament_winner
from validator.tournament.boss_head_to_heads import record_boss_head_to_heads
from validator.tournament.boss_rank_shares import boss_rank_comparisons
from validator.tournament.boss_round_cancel import cancel_boss_round_tasks
from validator.tournament.boss_round_order import BossRoundTurn
from validator.tournament.challenger_code_review import evaluate_round2_code_reviews
from validator.tournament.challenger_code_review import resolve_stored_boss_code_review
from validator.tournament.crown import CrownVerdict
from validator.tournament.crown import crown_verdict
from validator.tournament.decoder_snapshot import DECODER_SNAPSHOT_CONCURRENCY
from validator.tournament.decoder_snapshot import DecoderMissing
from validator.tournament.decoder_snapshot import DecoderNotRunnable
from validator.tournament.decoder_snapshot import DecoderSnapshot
from validator.tournament.decoder_snapshot import DecoderTooLarge
from validator.tournament.decoder_snapshot import DecoderUnsafeMembers
from validator.tournament.decoder_snapshot import snapshot_decoder
from validator.tournament.dedup_gate import apply_r1_eliminations
from validator.tournament.dedup_gate import approved_r2_dedup_eliminations
from validator.tournament.dedup_gate import detect_r1_hash_duplicates
from validator.tournament.dedup_gate import evaluate_r2_dedup_gate
from validator.tournament.freeform_release import reconcile_freeform_publications
from validator.tournament.freeform_release import schedule_boss_round_publication
from validator.tournament.freeform_release import schedule_freeform_release
from validator.tournament.github_validation import deduplicate_by_coldkey
from validator.tournament.github_validation import deduplicate_by_github_account
from validator.tournament.github_validation import deduplicate_by_ip_address
from validator.tournament.github_validation import validate_github_tokens
from validator.tournament.github_validation import validate_repo_license
from validator.tournament.github_validation import validate_repo_obfuscation
from validator.tournament.models import ANY_BOSS_ROUND_SEED_ROLES
from validator.tournament.models import SWAPPED_SEED_ROLES
from validator.tournament.models import EmptyScoreGroup
from validator.tournament.models import Group
from validator.tournament.models import GroupRound
from validator.tournament.models import KnockoutRound
from validator.tournament.models import RespondingNode
from validator.tournament.models import Round
from validator.tournament.models import RoundOutcome
from validator.tournament.models import RoundStatus
from validator.tournament.models import RoundType
from validator.tournament.models import SeedRole
from validator.tournament.models import SeedStatus
from validator.tournament.models import TaskFailureReviewStatus
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentParticipant
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TournamentTask
from validator.tournament.models import TournamentTaskFailureReview
from validator.tournament.models import TournamentType
from validator.tournament.models import TrainingStatus
from validator.tournament.models import generate_round_id
from validator.tournament.models import generate_tournament_id
from validator.tournament.notifications import notify_tournament_completed
from validator.tournament.notifications import notify_tournament_started
from validator.tournament.notifications import send_to_discord
from validator.tournament.participants import get_base_contestant
from validator.tournament.participants import get_challenger_participant_for_retained_boss
from validator.tournament.participants import get_latest_tournament_winner_participant
from validator.tournament.participants import get_pre_boss_knockout_loser
from validator.tournament.quant_sources import bind_quant_source_tournament
from validator.tournament.registration_lint import RegistrationLintFailed
from validator.tournament.registration_lint import check_registration_lint
from validator.tournament.repo_uploader import upload_tournament_participant_repository
from validator.tournament.reports import generate_diff_report_and_notify_tournament_completed
from validator.tournament.round_results import CrownEvaluationFault
from validator.tournament.round_results import boss_round_task_played
from validator.tournament.round_results import boss_round_turn_of
from validator.tournament.round_results import boss_run_made_upfront
from validator.tournament.round_results import exceeds_failure_threshold
from validator.tournament.round_results import find_groups_with_no_valid_scores
from validator.tournament.round_results import get_planned_runner_up
from validator.tournament.round_results import get_quant_pre_boss_runner_up
from validator.tournament.round_results import get_quant_round_runner_up
from validator.tournament.round_results import get_round_winners
from validator.tournament.round_results import plays_round_plan
from validator.tournament.round_results import quant_round_head_to_heads
from validator.tournament.round_results import round_head_to_heads
from validator.tournament.round_results import select_round2_entrants
from validator.tournament.seed_tasks import alert_seed_issue
from validator.tournament.seed_tasks import boss_side_failure_key
from validator.tournament.seed_tasks import create_seed_tasks
from validator.tournament.seed_tasks import process_tournament_seed_tasks
from validator.tournament.seed_tasks import retire_unattached_quant_seeds
from validator.tournament.seed_tasks import seed_creation_order
from validator.tournament.seed_tasks import seed_halt_reason
from validator.tournament.task_creator import MissingBossRoundSeeds
from validator.tournament.task_creator import boss_trains_text_round_task
from validator.tournament.task_creator import create_boss_round_decider_tasks
from validator.tournament.task_creator import create_image_tournament_tasks
from validator.tournament.task_creator import create_quant_tournament_tasks
from validator.tournament.task_creator import create_seeded_text_big_task
from validator.tournament.task_creator import create_text_tournament_tasks
from validator.tournament.task_creator import own_r1_model_repo
from validator.tournament.task_creator import replace_tournament_task


logger = get_logger(__name__)

# Rounds we have already pinged Discord about for having zero-score groups. Process-local on
# purpose: a restart re-alerts, which is the right behaviour for a condition needing a human.
_EMPTY_SCORE_ROUNDS_ALERTED: set[str] = set()
# Rounds already pinged about crown tasks with an evaluation fault. Same reason as the set above.
_CROWN_EVALUATION_FAULT_ROUNDS_ALERTED: set[str] = set()
# Rounds already pinged about a failed draw-decider creation. Same reason as the set above: the
# retry runs on a 60s loop and would otherwise hammer the webhook until someone intervenes.
_DECIDER_CREATION_FAILED_ROUNDS: set[str] = set()
# Same, for a seeded text boss round whose big task could not be created.
_BIG_TASK_CREATION_FAILED_ROUNDS: set[str] = set()
# Boss rounds found stalled on a task's prep: when this process first saw each, and those already alerted. Process-local,
# like the sets above: a restart restarts the wait.
_BOSS_ROUND_STALLED_SINCE: dict[str, float] = {}
_BOSS_ROUND_STALL_ALERTED: set[str] = set()
# Evaluation statuses of an entry whose evaluation is over.
_FINISHED_EVALUATION_STATUSES = frozenset({"success", "failure"})
# Tournaments already pinged about being close to the Friday completion deadline. Process-local
# for the same reason as the sets above: a restart re-alerts, which is fine for a once-a-week ping.
_DEADLINE_ALERTED_TOURNAMENTS: set[str] = set()
# Tasks already pinged for a terminal `failure` status. The completion check re-runs every ~60s
# and would otherwise re-fire the same Discord warning until a human changes the task.
_FAILED_TASKS_ALERTED: set[str] = set()
# Tournaments already pinged about having too few miners, so the 60s pending loop does not repeat it.
_SHORT_TOURNAMENTS_ALERTED: set[str] = set()
# Per tournament: monotonic time before which the miner ping/validate/enrol pass is not repeated. Process-local;
# a restart pings again immediately, which is fine.
_PARTICIPANT_NEXT_PASS_AT: dict[str, float] = {}
# Quant boss decoder repair state, process-local: tournaments whose boss has no usable decoder for good (never
# retried), the monotonic time of each tournament's next repair attempt, and the Discord alerts already sent.
_BOSS_DECODER_DETERMINISTIC: set[str] = set()
_BOSS_DECODER_NEXT_REPAIR_AT: dict[str, float] = {}
_BOSS_DECODER_ALERTED: set[str] = set()


def organise_tournament_round(
    nodes: list[Node],
    config: Config,
    tournament_type: TournamentType | None = None,
    round_id: str = "",
    round_number: int = 1,
    is_final_round: bool = False,
    single_group_rounds: bool = False,
) -> Round:
    nodes_copy = nodes.copy()
    random.shuffle(nodes_copy)

    # Quant rounds 1-3 are one group each (QUANT_ROUND_PLAN: one chained quant task per round, the boss
    # excluded); only the boss round is a knockout. A seeded text tournament's and a planned image tournament's rounds 1-3
    # are the same (single_group_rounds: TEXT_ROUND_PLAN, IMAGE_ROUND_PLAN).
    is_single_group_tournament = tournament_type == TournamentType.QUANT or single_group_rounds
    if is_single_group_tournament and (round_number == 1 or (round_number in (2, 3) and not is_final_round)):
        single_group = Group(member_ids=[node.hotkey for node in nodes_copy], task_ids=[])
        return GroupRound(groups=[single_group], round_id=round_id, round_number=round_number)

    # Text and image round 1 always use one multi-match group. The top two
    # advance into one knockout task, whose winner becomes the boss challenger.
    is_single_group_round_one = round_number == 1 and tournament_type in {
        TournamentType.TEXT,
        TournamentType.IMAGE,
    }
    if is_single_group_round_one:
        single_group = Group(member_ids=[node.hotkey for node in nodes_copy], task_ids=[])
        return GroupRound(groups=[single_group], round_id=round_id, round_number=round_number)

    if len(nodes_copy) <= t_cst.MAX_NUMBER_OF_MINERS_FOR_KNOCKOUT_ROUND:
        hotkeys = [node.hotkey for node in nodes_copy]

        if len(hotkeys) % 2 == 1:
            if EMISSION_BURN_HOTKEY not in hotkeys:
                hotkeys.append(EMISSION_BURN_HOTKEY)
            else:
                hotkeys.remove(EMISSION_BURN_HOTKEY)

        random.shuffle(hotkeys)
        pairs = []
        for i in range(0, len(hotkeys), 2):
            pairs.append((hotkeys[i], hotkeys[i + 1]))
        random.shuffle(pairs)
        return KnockoutRound(pairs=pairs, round_id=round_id, round_number=round_number)
    else:
        num_groups = math.ceil(len(nodes_copy) / t_cst.EXPECTED_GROUP_SIZE)

        if len(nodes_copy) / num_groups < t_cst.MIN_GROUP_SIZE:
            num_groups = max(1, num_groups - 1)

        groups = [[] for _ in range(num_groups)]
        base_size = len(nodes_copy) // num_groups
        remainder = len(nodes_copy) % num_groups
        group_sizes = [base_size + (1 if i < remainder else 0) for i in range(num_groups)]

        random.shuffle(nodes_copy)
        idx = 0
        for g in range(num_groups):
            group_nodes = nodes_copy[idx : idx + group_sizes[g]]
            group_hotkeys = [node.hotkey for node in group_nodes]
            groups[g] = Group(member_ids=group_hotkeys, task_ids=[])
            idx += group_sizes[g]

        random.shuffle(groups)
        return GroupRound(groups=groups, round_id=round_id, round_number=round_number)


async def _create_first_round(
    tournament_id: str, tournament_type: TournamentType, nodes: list[Node], psql_db: PSQLDB, config: Config
):
    round_id = generate_round_id(tournament_id, 1)
    with LogContext(round_id=round_id):
        round_structure = organise_tournament_round(nodes, config, tournament_type, round_id=round_id, round_number=1)

        round_type = RoundType.KNOCKOUT if isinstance(round_structure, KnockoutRound) else RoundType.GROUP

        is_final_round = False

        round_data = TournamentRoundData(
            round_id=round_id,
            tournament_id=tournament_id,
            round_number=1,
            round_type=round_type,
            is_final_round=is_final_round,
            status=RoundStatus.PENDING,
        )

        await insert_tournament_round(round_data, psql_db)

        if isinstance(round_structure, GroupRound):
            await insert_tournament_groups_with_members(round_structure.round_id, round_structure, psql_db)
        else:
            await insert_tournament_pairs(round_structure.round_id, round_structure.pairs, psql_db)

        logger.info(f"Created first round {round_structure.round_id}")


async def _create_tournament_tasks(
    tournament_id: str, round_structure: Round, tournament_type: TournamentType, is_final: bool, config: Config,
) -> list[str]:
    if tournament_type == TournamentType.TEXT:
        tasks = await create_text_tournament_tasks(round_structure, tournament_id, config, is_final)
    elif tournament_type == TournamentType.QUANT:
        tasks = await create_quant_tournament_tasks(round_structure, tournament_id, config, is_final)
    elif tournament_type == TournamentType.IMAGE:
        tasks = await create_image_tournament_tasks(round_structure, tournament_id, config, is_final)
    else:
        raise ValueError(f"Unknown tournament type: {tournament_type}")

    return tasks


async def _carry_forward_continuous_sft(
    round_tasks: list[TournamentTask], source_round_id: str, psql_db: PSQLDB, *, only_hotkey: str | None = None
) -> bool:
    """After a TEXT boss round, carry each lineage's lowest-eval-loss winner forward as its next base
    and advance continuous_sft_state (idempotent on source_round_id, so reprocessing can't double-advance).
    Returns whether the round held a continuous-SFT task that was played (one closed unplayed is skipped).

    With only_hotkey the carried model is that hotkey's own evaluated repo instead of the lowest-loss one (None when it
    has none): used when the challenger is disqualified, so only the boss's model can be carried while the cursor still
    moves past the chunk both trained. A failed advance propagates to advance_tournament, which holds completion
    (the winner stays unset), so the next cycle reprocesses the round and retries.
    """
    # Exactly one task per lineage, which is why this can carry forward the first it finds. A drawn
    # continuous-SFT task is stood in for by a plain instruct task rather than a second chunk of the
    # same lineage, precisely so that stays true: two tasks sharing one sequential train_index would
    # leave this picking between them, with advance_continuous_sft_state idempotent on
    # source_round_id so whichever came first would silently win.
    found = False
    for round_task in round_tasks:
        task_obj = await task_sql.get_task(round_task.task_id, psql_db)
        if not task_obj:
            continue
        if not t_cst.is_continuous_sft_task(task_obj):
            continue
        if not await boss_round_task_played(str(round_task.task_id), psql_db):
            logger.info(f"Continuous-SFT task {round_task.task_id} was closed unplayed; it carries nothing from the round")
            continue
        lineage = t_cst.continuous_sft_lineage_from_ds(task_obj.ds)
        if not lineage:
            logger.warning(
                f"Continuous-SFT task {round_task.task_id} has no lineage in ds={task_obj.ds}; skipping carry-forward"
            )
            continue
        found = True

        # Carried as-is (a LoRA winner is flattened by next round's model-prep); None when the week
        # had no scored winner, in which case advance preserves the prior repo.
        if only_hotkey is None:
            winner_repo = await task_sql.get_lowest_loss_repo_for_task(round_task.task_id, psql_db)
        else:
            winner_repo = await task_sql.get_evaluated_repo_for_hotkey(
                round_task.task_id, only_hotkey, psql_db, ranked=True
            )
        logger.info(
            f"Continuous-SFT carry-forward: lineage={lineage} task={round_task.task_id} "
            f"carried_winner={winner_repo}"
        )
        await advance_continuous_sft_state(lineage, winner_repo, source_round_id, psql_db, task_id=round_task.task_id)

    if not found:
        logger.info("No continuous-SFT task in completed text boss round; nothing to carry forward")
    return found


async def _carry_forward_seeded_text_continuous(
    tournament: TournamentData, completed_round: TournamentRoundData, psql_db: PSQLDB
) -> None:
    """A seeded text tournament that ends without a boss round never attached its continuous seed: carry the lineage forward
    from the role's seed task anyway, so the chunk is not trained twice. A no-op for any other tournament.

    The seed is the live row, else the role's latest row whatever its status (a `failed` role does not halt the
    tournament, and the bound quant tournament's tasks were built on that chunk). The base for the next tournament is the
    boss's own output on the seed when its stored evaluation is valid (it was evaluated as soon as it trained), else None:
    the lineage keeps its previous model and the cursor still advances, as in a week without a scored winner. Idempotent on
    the completed round's id; a failed advance propagates so the caller does not persist the tournament's completion and
    the next cycle retries.
    """
    if tournament.tournament_type != TournamentType.TEXT or not await seeds_sql.is_seeded_text_tournament(
        tournament.tournament_id, psql_db
    ):
        return
    seed = next(
        (
            row
            for row in await seeds_sql.get_active_seed_tasks(tournament.tournament_id, psql_db)
            if row.role == SeedRole.TEXT_CONTINUOUS
        ),
        None,
    ) or next(
        (
            row
            for row in await seeds_sql.get_latest_seed_tasks(tournament.tournament_id, psql_db)
            if row.role == SeedRole.TEXT_CONTINUOUS
        ),
        None,
    )
    task_obj = await task_sql.get_task(seed.task_id, psql_db) if seed is not None else None
    lineage = t_cst.continuous_sft_lineage_from_ds(task_obj.ds) if task_obj is not None else None
    if not lineage:
        logger.warning(
            f"Tournament {tournament.tournament_id} has no continuous seed task with a lineage; nothing to carry forward"
        )
        return
    winner_repo = await task_sql.get_evaluated_repo_for_hotkey(seed.task_id, EMISSION_BURN_HOTKEY, psql_db)
    logger.info(
        f"Continuous-SFT carry-forward from the unattached seed: lineage={lineage} task={seed.task_id} "
        f"carried_winner={winner_repo}"
    )
    await advance_continuous_sft_state(lineage, winner_repo, completed_round.round_id, psql_db, task_id=seed.task_id)


async def _carry_forward_classification(
    tournament: TournamentData, psql_db: PSQLDB, *, exclude_hotkeys: Collection[str] = ()
) -> None:
    """Carry the classification lineage forward from round 3 of a seeded text tournament: its lowest-loss valid repo on
    the round's classification task (the boss included, exclude_hotkeys such as a disqualified challenger left out) becomes
    the lineage's next base, and the cursor moves past the chunk the task trained on. None when no valid result is left:
    the lineage keeps its previous model and the cursor still moves. A round 3 that played the fallback instruct task (or
    was never reached) carries nothing and moves nothing.

    Idempotent on round 3's id. A failed advance propagates, so the caller does not persist the tournament's completion and
    the next cycle retries. A no-op for any other tournament.
    """
    if tournament.tournament_type != TournamentType.TEXT or not await seeds_sql.is_seeded_text_tournament(
        tournament.tournament_id, psql_db
    ):
        return
    round_three_id = generate_round_id(tournament.tournament_id, t_cst.TEXT_ROUND_PLAN[-1].round_number)
    for round_task in await get_tournament_tasks(round_three_id, psql_db):
        task_obj = await task_sql.get_task(round_task.task_id, psql_db)
        if task_obj is None or not cls_cst.is_classification_task(task_obj):
            logger.info(f"Round {round_three_id} task {round_task.task_id} is not a classification task; nothing to carry")
            continue
        lineage = cls_cst.classification_lineage_from_ds(task_obj.ds)
        if lineage not in cls_cst.CLASSIFICATION_LINEAGES:
            logger.warning(f"Classification task {task_obj.task_id} has unknown lineage {lineage!r}; skipping carry-forward")
            continue
        winner_repo = await task_sql.get_lowest_loss_ranked_repo_for_task(
            task_obj.task_id, psql_db, ranked_reason_prefixes=RANKED_REASON_PREFIXES, exclude_hotkeys=exclude_hotkeys
        )
        logger.info(
            f"Classification carry-forward: lineage={lineage} task={task_obj.task_id} carried_winner={winner_repo} "
            f"excluded={sorted(exclude_hotkeys)}"
        )
        await advance_continuous_sft_state(lineage, winner_repo, round_three_id, psql_db, task_id=task_obj.task_id)


def select_boss_group_index(groups: list[Group]) -> int:
    """Return the index of the smallest group for boss injection."""
    return min(range(len(groups)), key=lambda index: len(groups[index].member_ids))


async def _ensure_own_r1_model(task_id: str, tournament_id: str, hotkey: str, psql_db: PSQLDB) -> None:
    """Give a player of an own-model quant task its starting model: its own full-model R1 repo, else a scored fail.

    Idempotent: a hotkey that already has a starting model or a quant_failure (written on an earlier pass) is
    left alone, so a crash between assignment and this step is repaired on the next pass.
    """
    if await task_sql.get_starting_model_repo(task_id, hotkey, psql_db):
        return
    decode_row = (await submissions_and_scoring_sql.get_quant_decode_rows(task_id, psql_db)).get(hotkey)
    if decode_row and decode_row.quant_failure:
        return
    repo = await own_r1_model_repo(tournament_id, hotkey, psql_db)
    if repo:
        await task_sql.set_starting_model_repo(task_id, hotkey, repo, psql_db)
        logger.info(f"Own-model quant task {task_id}: {hotkey[:8]} starts from its R1 model {repo}")
        return
    logger.warning(f"Own-model quant task {task_id}: {hotkey[:8]} has no usable R1 model; scored as a fail")
    await submissions_and_scoring_sql.set_task_node_quant_failure(task_id, hotkey, t_cst.NO_USABLE_R1_MODEL_REASON, psql_db)

async def _boss_plays_boss_round_task(tournament_id: str, task_id: str, psql_db: PSQLDB) -> bool:
    """Whether the boss is assigned to a boss-round task: always, except a quant boss-round task with no seed row (the task the
    round plays for a boss-round seed role out of replacements), on which the boss has no entry."""
    tournament = await get_tournament(tournament_id, psql_db)
    if tournament is None or tournament.tournament_type != TournamentType.QUANT:
        return True
    return await seeds_sql.get_seed_task_by_task_id(task_id, psql_db) is not None


async def assign_nodes_to_tournament_tasks(
    tournament_id: str, round_structure: Round, psql_db: PSQLDB, is_final_round: bool = False
) -> None:
    """Assign nodes to tournament tasks for the given round."""

    if isinstance(round_structure, GroupRound):
        all_round_tasks = await get_tournament_tasks(round_structure.round_id, psql_db)

        for i, group in enumerate(round_structure.groups):
            current_group_id = f"{round_structure.round_id}_group_{i + 1:03d}"
            participants_to_assign = group.member_ids
            group_tasks = [t for t in all_round_tasks if t.group_id == current_group_id]

            for tournament_task in group_tasks:
                already_assigned_nodes = await task_sql.get_nodes_assigned_to_task(tournament_task.task_id, psql_db)
                already_assigned_hotkeys = {node.hotkey for node in already_assigned_nodes}

                task_obj = await task_sql.get_task(tournament_task.task_id, psql_db)
                is_own_model_task = (
                    bool(task_obj)
                    and task_obj.task_type in QUANT_TASK_TYPES
                    and task_obj.training_start_point == TrainingStartPoint.OWN_R1_MODEL
                )
                # The boss trains each round's task of a planned image tournament, and round 3's own task of a seeded text
                # tournament (the classification task, its fallback, or a GRPO task), alongside the group, without being a
                # member.
                boss_enters = bool(task_obj) and (
                    (task_obj.task_type == TaskType.IMAGETASK and await is_planned_image_tournament(tournament_id, psql_db))
                    or (
                        task_obj.task_type in TEXT_TASK_TYPES
                        and task_obj.task_type not in QUANT_TASK_TYPES
                        and task_obj.task_type != TaskType.ENVIRONMENTTASK
                        and await boss_trains_text_round_task(task_obj, round_structure.round_number, psql_db)
                        and await seeds_sql.is_seeded_text_tournament(tournament_id, psql_db)
                    )
                )
                task_participants = [*participants_to_assign, EMISSION_BURN_HOTKEY] if boss_enters else participants_to_assign

                for hotkey in task_participants:
                    if hotkey in already_assigned_hotkeys:
                        logger.info(f"Node {hotkey} already assigned to task {tournament_task.task_id}")
                        if is_own_model_task:
                            await _ensure_own_r1_model(tournament_task.task_id, tournament_id, hotkey, psql_db)
                        continue

                    node = await get_node_by_hotkey(hotkey, psql_db)
                    if node:
                        await task_sql.assign_node_to_task(tournament_task.task_id, node, psql_db)

                        expected_repo_name = f"tournament-{tournament_id}-{tournament_task.task_id}-{hotkey[:8]}"
                        await task_sql.set_expected_repo_name(tournament_task.task_id, node, psql_db, expected_repo_name)

                        if is_own_model_task:
                            await _ensure_own_r1_model(tournament_task.task_id, tournament_id, hotkey, psql_db)

                        logger.info(
                            f"Assigned {hotkey} to group task {tournament_task.task_id} "
                            f"with expected_repo_name: {expected_repo_name}"
                        )
                    else:
                        logger.warning(f"Could not find node for hotkey {hotkey} during group task assignment")
    else:
        logger.info("Processing KNOCKOUT round assignment")
        round_tasks = await get_tournament_tasks(round_structure.round_id, psql_db)
        logger.info(f"Found {len(round_tasks)} tasks for round {round_structure.round_id}")

        for i, pair in enumerate(round_structure.pairs):
            pair_id = f"{round_structure.round_id}_pair_{i + 1:03d}"
            logger.info(f"Processing pair {i + 1}/{len(round_structure.pairs)}: {pair} -> {pair_id}")

            pair_tasks = [task for task in round_tasks if task.pair_id == pair_id]
            logger.info(f"Found {len(pair_tasks)} tasks for pair {pair_id}")

            for pair_task in pair_tasks:
                logger.info(f"Assigning nodes to task {pair_task.task_id}")

                already_assigned_nodes = await task_sql.get_nodes_assigned_to_task(pair_task.task_id, psql_db)
                already_assigned_hotkeys = {node.hotkey for node in already_assigned_nodes}

                boss_plays = not is_final_round or await _boss_plays_boss_round_task(tournament_id, pair_task.task_id, psql_db)
                participants_to_assign = [hotkey for hotkey in pair if boss_plays or hotkey != EMISSION_BURN_HOTKEY]

                # For final rounds, also assign the boss contestant
                if is_final_round and boss_plays and EMISSION_BURN_HOTKEY not in participants_to_assign:
                    participants_to_assign.append(EMISSION_BURN_HOTKEY)
                    logger.info(
                        f"Final round detected - adding boss contestant {EMISSION_BURN_HOTKEY} to task {pair_task.task_id}"
                    )

                for hotkey in participants_to_assign:
                    if hotkey in already_assigned_hotkeys:
                        logger.info(f"Node {hotkey} already assigned to task {pair_task.task_id}")
                        continue

                    node = await get_node_by_hotkey(hotkey, psql_db)
                    if node:
                        await task_sql.assign_node_to_task(pair_task.task_id, node, psql_db)

                        expected_repo_name = f"tournament-{tournament_id}-{pair_task.task_id}-{hotkey[:8]}"
                        await task_sql.set_expected_repo_name(pair_task.task_id, node, psql_db, expected_repo_name)

                        logger.info(
                            f"Assigned {hotkey} to pair task {pair_task.task_id} with expected_repo_name: {expected_repo_name}"
                        )
                    else:
                        logger.warning(f"Could not find node for hotkey {hotkey} during task assignment")


def _round_field_without_boss(winners: list[str]) -> list[str]:
    """R2/R3 entrants of a tournament that plays the round plan: the boss is not a member of the group, and a lone challenger
    still plays as a group of one."""
    return [hotkey for hotkey in winners if hotkey != EMISSION_BURN_HOTKEY]


async def create_next_round(
    tournament: TournamentData, completed_round: TournamentRoundData, winners: list[str], config, psql_db: PSQLDB
):
    """Create the next round of the tournament."""
    next_round_number = completed_round.round_number + 1
    next_round_id = generate_round_id(tournament.tournament_id, next_round_number)

    with LogContext(tournament_id=tournament.tournament_id, round_id=next_round_id):
        logger.info(f"Creating next round with {len(winners)} winners: {winners}")

        is_quant_tournament = tournament.tournament_type == TournamentType.QUANT
        single_group_rounds = await plays_round_plan(tournament, psql_db)
        next_round_is_final = len(winners) == 1
        # A tournament that plays the round plan always plays rounds 1-3, even with one miner left: each round's result
        # against the boss's entry is one of the crown's head-to-heads.
        is_single_group_round = single_group_rounds and next_round_number in (2, 3)

        # Text/image knockout tournaments need even pairs
        if is_single_group_round:
            winners = _round_field_without_boss(winners)
            next_round_is_final = False
        elif len(winners) == 2:
            if EMISSION_BURN_HOTKEY in winners:
                next_round_is_final = True
        elif len(winners) % 2 == 1:
            if EMISSION_BURN_HOTKEY not in winners:
                winners.append(EMISSION_BURN_HOTKEY)
                logger.info("Added burn hotkey to make even number of participants")
            else:
                if len(winners) == 1:
                    next_round_is_final = True
                else:
                    winners = [w for w in winners if w != EMISSION_BURN_HOTKEY]
                    logger.info("Removed burn hotkey to make even number of participants")

        winner_nodes = []
        for hotkey in winners:
            node = await get_node_by_hotkey(hotkey, psql_db)
            if node:
                winner_nodes.append(node)
                logger.info(f"Found node for winner {hotkey}")
            else:
                logger.warning(
                    f"CRITICAL: Could not find node for winner {hotkey} - this winner will be excluded from next round!"
                )

        if not winner_nodes:
            logger.error("No winner nodes found, cannot create next round")
            return

        logger.info(f"Successfully found {len(winner_nodes)} nodes out of {len(winners)} winners")

        organiser_type = TournamentType.QUANT if is_quant_tournament else None
        round_structure = organise_tournament_round(
            winner_nodes, config,
            organiser_type,
            round_id=next_round_id, round_number=next_round_number, is_final_round=next_round_is_final,
            single_group_rounds=single_group_rounds,
        )

        round_type = RoundType.KNOCKOUT if isinstance(round_structure, KnockoutRound) else RoundType.GROUP

        round_data = TournamentRoundData(
            round_id=next_round_id,
            tournament_id=tournament.tournament_id,
            round_number=next_round_number,
            round_type=round_type,
            is_final_round=next_round_is_final,
            status=RoundStatus.PENDING,
        )

        await insert_tournament_round(round_data, psql_db)

        if isinstance(round_structure, GroupRound):
            await insert_tournament_groups_with_members(round_structure.round_id, round_structure, psql_db)
        else:
            await insert_tournament_pairs(round_structure.round_id, round_structure.pairs, psql_db)

        logger.info(f"Created next round {next_round_id}")


async def _complete_with_defending_champion(
    tournament: TournamentData,
    completed_round: TournamentRoundData,
    config: Config,
    psql_db: PSQLDB,
    *,
    reason: str,
) -> None:
    """Crown the defending champion and finish the tournament."""
    winner = EMISSION_BURN_HOTKEY
    logger.warning(reason)
    await update_tournament_winner_hotkey(tournament.tournament_id, winner, psql_db)
    logger.info(
        f"Tournament {tournament.tournament_id} completed with winner: {winner}. Please update DB manually."
    )
    asyncio.create_task(
        notify_tournament_completed(
            tournament.tournament_id,
            tournament.tournament_type.value,
            winner,
            config.discord_url,
        )
    )
    await _publish_boss_round_decoded(tournament, config, psql_db)


def _last_miner_round_number(tournament: TournamentData, plays_plan: bool) -> int | None:
    """The round after whose cut the last contender meets the boss: the last round of the round plan of a tournament that
    plays one; None for any other tournament (it has no crown rule)."""
    return t_cst.round_plan(tournament.tournament_type)[-1].round_number if plays_plan else None


async def _round_crown_verdict(tournament: TournamentData, challenger_hotkey: str, psql_db: PSQLDB) -> CrownVerdict:
    """The crown rule on the last contender's head-to-heads against the boss in rounds 1-3, the four boss-round tasks still
    to come counting as wins (crown_verdict).

    Text and image raise ValueError on a missing round task (a data fault, never a loss), and CrownEvaluationFault when an
    image or an absolutely scored GRPO round task has both sides trained and no result on either. Quant leaves out a round that
    holds no single task; such a round can never be decided, and the boss round's verdict crowns only with all CROWN_TASKS
    decided, so the crown is out of reach: the verdict says so without playing the boss round.
    """
    if tournament.tournament_type == TournamentType.QUANT:
        head_to_heads = await quant_round_head_to_heads(tournament.tournament_id, challenger_hotkey, psql_db)
        track = "Quant"
    else:
        head_to_heads = await round_head_to_heads(tournament, challenger_hotkey, psql_db)
        track = "Image" if tournament.tournament_type == TournamentType.IMAGE else "Text"
    for head_to_head in head_to_heads:
        logger.info(
            f"{track} crown {head_to_head.label} task {head_to_head.task_id}: boss={head_to_head.boss_score} "
            f"challenger={head_to_head.challenger_score} -> {head_to_head.describe()}"
        )
    verdict = crown_verdict(head_to_heads)
    missing_rounds = len(t_cst.QUANT_ROUND_PLAN) - len(head_to_heads)
    if tournament.tournament_type == TournamentType.QUANT and missing_rounds > 0:
        return verdict.model_copy(
            update={
                "crowned_if_complete": False,
                "reason": f"{missing_rounds} of rounds 1-3 not decided, so the seven head-to-heads can never all be decided",
            }
        )
    return verdict


async def _complete_without_boss_round(
    tournament: TournamentData,
    completed_round: TournamentRoundData,
    challenger_hotkey: str,
    reason: str,
    config: Config,
    psql_db: PSQLDB,
) -> None:
    """End a quant, seeded text or planned image tournament after round 3 with the boss retained: the last contender can no
    longer be crowned, so no boss round is created and nothing is attached or dispatched for it.

    Text: the continuous lineage is carried forward first (its seed was never attached). Quant: the quant seeds no round
    attached are retired untrained (retire_unattached_quant_seeds). Image has no seeds and no lineage, so
    nothing is retired or carried. Then the placements are written: the
    boss first, the last contender second and third whoever a played and lost boss round would have placed third (the
    runner-up of round 3's standings); this also sets the winner, which is the re-entry guard. Before them, the boss rank
    comparisons and the head-to-heads against the boss of places 2 and 3 are stored. Then the same completion
    steps as a retained boss run. _complete_with_defending_champion only sets the winner and uploads the boss's
    repository, so it leaves the placements as they are.
    """
    logger.warning(f"Tournament {tournament.tournament_id} ends after round {completed_round.round_number}: {reason}")
    if tournament.tournament_type == TournamentType.QUANT:
        retired = await retire_unattached_quant_seeds(tournament.tournament_id, config)
        logger.info(f"Tournament {tournament.tournament_id}: quant seeds retired: {[role.value for role in retired]}")
        third_place = await get_quant_round_runner_up(tournament.tournament_id, completed_round, challenger_hotkey, psql_db)
    else:
        await _carry_forward_seeded_text_continuous(tournament, completed_round, psql_db)
        await _carry_forward_classification(tournament, psql_db)
        third_place = await get_planned_runner_up(tournament, challenger_hotkey, psql_db)
    # Like a challenger beaten in a boss round, it is out: it must not keep drawing participation weight.
    await eliminate_tournament_participants(tournament.tournament_id, completed_round.round_id, [challenger_hotkey], psql_db)
    await _record_boss_rank_comparisons(tournament.tournament_id, challenger_hotkey, third_place, psql_db)
    await record_boss_head_to_heads(
        tournament.tournament_id,
        challenger_hotkey,
        third_place,
        psql_db,
        winner=EMISSION_BURN_HOTKEY,
        discord_url=config.discord_url,
    )
    await update_tournament_placements(tournament.tournament_id, EMISSION_BURN_HOTKEY, challenger_hotkey, third_place, psql_db)
    await _complete_with_defending_champion(
        tournament,
        completed_round,
        config,
        psql_db,
        reason=(
            f"Boss retained for {tournament.tournament_id} without a boss round; "
            f"second place {challenger_hotkey}, third place {third_place}."
        ),
    )


async def _record_boss_rank_comparisons(
    tournament_id: str, second_place: str | None, third_place: str | None, psql_db: PSQLDB
) -> None:
    """Store, before the placements, how each contender in 2nd and 3rd place compares with the boss on average rank over
    rounds 1-3 (boss_rank_shares); the weight setter pays a contender the boss outranks like the boss. Called only when the
    boss kept the crown of a tournament that plays the round plan. Never raises: a failure is logged and nothing is stored, so
    both contenders are paid."""
    try:
        comparisons = await boss_rank_comparisons(tournament_id, second_place, third_place, psql_db)
        await store_boss_rank_comparisons(tournament_id, comparisons, psql_db)
    except Exception as e:
        logger.error(
            f"Tournament {tournament_id}: boss rank comparisons not stored ({type(e).__name__}: {e}); places 2 and 3 are paid"
        )


async def _publish_boss_round_decoded(tournament: TournamentData, config: Config, psql_db: PSQLDB) -> None:
    """Schedule the boss round's decoded freeform publication; a quant-tournament step that can never break completion.

    Runs in the background (it moves GBs); process_freeform_publications re-runs whatever it loses.
    """
    if tournament.tournament_type != TournamentType.QUANT:
        return
    try:
        schedule_boss_round_publication(tournament.tournament_id, config, psql_db)
    except Exception as e:
        logger.error(f"Boss-round decoded publication could not be scheduled for {tournament.tournament_id}: {type(e).__name__}")


async def _r2_gate_eliminations(
    tournament: TournamentData, completed_round: TournamentRoundData, psql_db: PSQLDB
) -> set[str]:
    """Miners already confirmed out by an approved dedup wave or an accepted cheat review."""
    eliminated = await approved_r2_dedup_eliminations(tournament, completed_round, psql_db)
    for participant in await get_tournament_participants(tournament.tournament_id, psql_db):
        if participant.code_review == "accepted":
            eliminated.add(participant.hotkey)
    return eliminated


async def _resolve_r2_entry_after_integrity_gates(
    tournament: TournamentData,
    completed_round: TournamentRoundData,
    config: Config,
    psql_db: PSQLDB,
) -> tuple[list[str], set[str], bool]:
    """Build the R2 challenger field, replacing gate-DQs from the R1 bench.

    Replacements are themselves cheat- and dedup-checked (a changed cohort starts a
    new dedup review wave). Returns ``(challengers, eliminated, halt)``.
    """
    eliminated: set[str] = set()
    field: list[str] = []

    while True:
        eliminated = await _r2_gate_eliminations(tournament, completed_round, psql_db)
        field = await select_round2_entrants(tournament, completed_round, eliminated, psql_db)
        await reactivate_tournament_participants(tournament.tournament_id, field, psql_db)

        if t_cst.TOURN_DEDUP_ENABLED:
            decision = await evaluate_r2_dedup_gate(tournament, completed_round, field, config, psql_db)
            if decision.halt:
                logger.info(f"Dedup gate holding tournament {tournament.tournament_id} at R2 pending manual review")
                return field, eliminated | decision.eliminate, True
            eliminated |= decision.eliminate

        review = await evaluate_round2_code_reviews(tournament, field, config, psql_db)
        if review.eliminate:
            await eliminate_tournament_participants(
                tournament.tournament_id,
                completed_round.round_id,
                sorted(review.eliminate),
                psql_db,
            )
            logger.info(
                f"Code review eliminated {len(review.eliminate)} challenger(s) before round 2"
            )
            eliminated |= review.eliminate
        if review.halt:
            logger.info(
                f"Code-review gate holding tournament {tournament.tournament_id} before round 2"
            )
            return field, eliminated, True

        next_field = await select_round2_entrants(tournament, completed_round, eliminated, psql_db)
        if set(next_field) == set(field):
            return field, eliminated, False
        logger.info(
            f"R2 field changed after integrity gates for {tournament.tournament_id}: "
            f"{field} -> {next_field}; re-checking replacements"
        )


async def advance_tournament(tournament: TournamentData, completed_round: TournamentRoundData, config: Config, psql_db: PSQLDB):
    with LogContext(tournament_id=tournament.tournament_id, round_id=completed_round.round_id):
        logger.info("=== ADVANCE TOURNAMENT CALLED ===")
        logger.info(f"Tournament: {tournament.tournament_id}, Status: {tournament.status}")
        logger.info(f"Completed Round: {completed_round.round_id}, Round #: {completed_round.round_number}")
        logger.info(f"Is Final Round: {completed_round.is_final_round}")

        if tournament.winner_hotkey:
            logger.info(
                f"Tournament {tournament.tournament_id} already has winner {tournament.winner_hotkey}. "
                f"Skipping advance (tournament completed, awaiting manual status update)."
            )
            return

        logger.info(f"Advancing tournament {tournament.tournament_id} from round {completed_round.round_id}")

        # A group with zero usable scores means its evaluation data is missing, not that its
        # miners lost. Advancing would silently drop that group and promote a smaller field, so
        # refuse to advance at all and let a human sort the data out first.
        empty_score_groups = await find_groups_with_no_valid_scores(completed_round, psql_db)
        if empty_score_groups:
            await _alert_empty_score_groups(tournament, completed_round, empty_score_groups, config)
            return

        plays_plan = await plays_round_plan(tournament, psql_db)
        is_seeded_text = plays_plan and tournament.tournament_type == TournamentType.TEXT
        is_planned_image = plays_plan and tournament.tournament_type == TournamentType.IMAGE
        outcome = await get_round_winners(completed_round, psql_db, config)

        # A boss-round task that separated nothing is excluded from the dethrone tally and earns the
        # round one extra task in its place, so the tally still runs over a full set of decided
        # results. Adding those tasks puts the round back to PENDING; it advances on a later pass.
        if outcome.is_deferred:
            if tournament.tournament_type == TournamentType.QUANT:
                # A quant boss round holding tasks nobody was assigned to cannot be resolved: it goes back to
                # PENDING so node assignment picks them up, and advances on a later pass.
                await _return_boss_round_for_node_assignment(tournament, completed_round, outcome, config, psql_db)
            elif is_seeded_text:
                # A seeded text boss round never draws: it is deferred for its big task, for tasks with no nodes, or held for
                # an evaluation fault.
                if outcome.needs_text_big_task:
                    await _add_seeded_text_big_task(tournament, completed_round, outcome, config, psql_db)
                elif outcome.evaluation_fault_task_ids:
                    await _alert_crown_evaluation_fault(tournament, completed_round, outcome.evaluation_fault_task_ids, config)
                else:
                    await _return_boss_round_for_node_assignment(tournament, completed_round, outcome, config, psql_db)
            elif is_planned_image:
                # A planned image boss round never draws: it is deferred for tasks with no nodes, or held for an evaluation
                # fault.
                if outcome.evaluation_fault_task_ids:
                    await _alert_crown_evaluation_fault(
                        tournament, completed_round, outcome.evaluation_fault_task_ids, config
                    )
                else:
                    await _return_boss_round_for_node_assignment(tournament, completed_round, outcome, config, psql_db)
            else:
                await _add_boss_round_deciders(tournament, completed_round, outcome, config, psql_db)
            return

        winners = outcome.winners
        logger.info(f"Round winners: {winners}")
        logger.info(f"Number of winners: {len(winners)}")

        # Get all active participants and handle eliminations
        all_participants = await get_tournament_participants(tournament.tournament_id, psql_db)
        active_participants = [p.hotkey for p in all_participants if p.eliminated_in_round_id is None]
        logger.info(f"Active participants before elimination: {len(active_participants)} - {active_participants}")

        # Eliminate losers (those who didn't win)
        losers = [
            p
            for p in active_participants
            if p not in winners and not (p == EMISSION_BURN_HOTKEY and not completed_round.is_final_round)
        ]
        logger.info(f"Losers to be eliminated: {len(losers)} - {losers}")

        all_eliminated = losers
        if all_eliminated:
            await eliminate_tournament_participants(tournament.tournament_id, completed_round.round_id, all_eliminated, psql_db)

        logger.info(f"Final winners: {len(winners)} - {winners}")

        if len(winners) == 0:
            # Boss retained in this round. Environment pays the top non-boss challengers
            # of the retention round as 2nd/3rd so the pool is not 100% champion-only.
            await _carry_forward_seeded_text_continuous(tournament, completed_round, psql_db)
            await _carry_forward_classification(tournament, psql_db)
            await _complete_with_defending_champion(
                tournament,
                completed_round,
                config,
                psql_db,
                reason=(
                    f"No winners found for round {completed_round.round_id}. "
                    "Setting base contestant as winner of the tournament."
                ),
            )
            return

        if completed_round.is_final_round and len(winners) == 1:
            winner = winners[0]

            # Keep the winner as-is (EMISSION_BURN_HOTKEY if defending champion won)
            # The base_winner_hotkey field already tracks the actual identity for display purposes
            logger.info(f"Processing final round completion for tournament {tournament.tournament_id}")
            logger.info(f"Final round winner: {winner}")
            if winner == EMISSION_BURN_HOTKEY and tournament.base_winner_hotkey:
                logger.info(
                    f"Defending champion {tournament.base_winner_hotkey} successfully defended (stored as EMISSION_BURN_HOTKEY)"
                )

            challenger = await get_challenger_participant_for_retained_boss(
                tournament, completed_round, winners, psql_db
            )
            if not challenger:
                logger.error(
                    f"Cannot identify boss-round challenger for tournament {tournament.tournament_id}; "
                    "holding completion"
                )
                return

            # New tournaments are reviewed before round 2. This only finishes a review
            # that the old boss-round gate already stored on the tournament row.
            integrity = await resolve_stored_boss_code_review(
                tournament, completed_round, challenger, psql_db
            )
            if integrity.halt:
                logger.info(
                    f"Stored boss-round code review is holding tournament {tournament.tournament_id}; "
                    "winner persistence, repository upload, and diff report will not run"
                )
                return

            diff_candidate = challenger
            if integrity.disqualified:
                winner = EMISSION_BURN_HOTKEY
                second_place = integrity.replacement_hotkey
                winners = [winner]
                diff_candidate = (
                    await get_tournament_participant(
                        tournament.tournament_id,
                        second_place,
                        psql_db,
                    )
                    if second_place
                    else None
                )
                logger.warning(
                    f"Boss challenger {challenger.hotkey} disqualified by the stored code review; "
                    f"boss retains and second place is {second_place}"
                )
            else:
                second_place = (
                    EMISSION_BURN_HOTKEY
                    if winner != EMISSION_BURN_HOTKEY
                    else challenger.hotkey
                )

            round_tasks = await get_tournament_tasks(completed_round.round_id, psql_db)
            logger.info(f"Found {len(round_tasks)} tasks in final round")

            # Get task IDs for logging
            task_ids = [task.task_id for task in round_tasks]
            logger.info(f"Tournament task IDs: {task_ids}")

            # BEFORE setting winner_hotkey (the re-entry guard): a failed advance raises out of the carry-forward and is
            # caught here, which holds completion; the winner stays unset, so the next cycle reprocesses the round and
            # retries (the advance is idempotent on the round id).
            # A disqualified challenger's model is never carried: only the boss's own evaluated repo can be.
            if tournament.tournament_type == TournamentType.TEXT:
                try:
                    carried = await _carry_forward_continuous_sft(
                        round_tasks,
                        completed_round.round_id,
                        psql_db,
                        only_hotkey=EMISSION_BURN_HOTKEY if integrity.disqualified else None,
                    )
                    if not carried:
                        # A seeded boss round that stopped before its continuous task closed the seed unplayed.
                        await _carry_forward_seeded_text_continuous(tournament, completed_round, psql_db)
                    await _carry_forward_classification(
                        tournament, psql_db, exclude_hotkeys=[challenger.hotkey] if integrity.disqualified else []
                    )
                except Exception:
                    logger.error(
                        f"Continuous-SFT or classification carry-forward failed for tournament {tournament.tournament_id}; "
                        "holding completion so the next cycle retries",
                        exc_info=True,
                    )
                    return

            third_place: str | None = None
            if tournament.tournament_type == TournamentType.QUANT:
                third_place = await get_quant_pre_boss_runner_up(
                    tournament.tournament_id, completed_round, challenger.hotkey, psql_db
                )
                if third_place is None:
                    third_place = await get_pre_boss_knockout_loser(
                        tournament, completed_round, challenger.hotkey, psql_db
                    )
            elif plays_plan:
                # No pre-boss knockout: third is the runner-up of round 3's standings.
                third_place = await get_planned_runner_up(tournament, challenger.hotkey, psql_db)
            elif tournament.tournament_type in (TournamentType.TEXT, TournamentType.IMAGE):
                third_place = await get_pre_boss_knockout_loser(
                    tournament, completed_round, challenger.hotkey, psql_db
                )

            if third_place is not None and third_place in {winner, second_place}:
                logger.warning(
                    f"Computed 3rd place {third_place} collides with winner/second_place "
                    f"for tournament {tournament.tournament_id}; omitting 3rd place"
                )
                third_place = None

            if winner == EMISSION_BURN_HOTKEY and plays_plan:
                await _record_boss_rank_comparisons(tournament.tournament_id, second_place, third_place, psql_db)
            if plays_plan:
                # Crown taken or kept: the head-to-heads against the boss that set the bonus of places 2 and 3, and the
                # Affine task prize. A disqualified challenger holds no place and never takes the prize.
                await record_boss_head_to_heads(
                    tournament.tournament_id,
                    second_place,
                    third_place,
                    psql_db,
                    winner=winner,
                    prize_excluded=[challenger.hotkey] if integrity.disqualified else [],
                    discord_url=config.discord_url,
                )

            await update_tournament_placements(
                tournament.tournament_id,
                winner,
                second_place,
                third_place,
                psql_db,
            )
            # await update_tournament_status(tournament.tournament_id, TournamentStatus.COMPLETED, psql_db)
            logger.info(f"Tournament {tournament.tournament_id} completed with winner: {winner}. Please update DB manually.")

            if winner != EMISSION_BURN_HOTKEY:
                try:
                    logger.info(f"Creating benchmark tasks for tournament winner {winner}")
                    benchmark_task_ids = await create_benchmark_tasks_for_tournament_winner(
                        tournament.tournament_id, winner, config
                    )
                    logger.info(f"Created {len(benchmark_task_ids)} benchmark tasks for tournament winner {winner}")
                except Exception as e:
                    logger.error(f"Error creating benchmark tasks for tournament winner {winner}: {str(e)}")

            # The winner's repository is uploaded only once the tournament is marked completed
            # (upload_completed_tournament_winner).
            await _publish_boss_round_decoded(tournament, config, psql_db)

            challenger_repo = diff_candidate.training_repo if diff_candidate else None
            challenger_commit_hash = diff_candidate.training_commit_hash if diff_candidate else None
            challenger_github_token = diff_candidate.github_token if diff_candidate else None
            if winner == EMISSION_BURN_HOTKEY:
                if integrity.disqualified:
                    result_summary = (
                        f"Boss retained after challenger {challenger.hotkey} was disqualified; "
                        f"promoted second place is {diff_candidate.hotkey if diff_candidate else 'unavailable'}."
                    )
                else:
                    result_summary = f"Boss retained; challenger was {challenger.hotkey}."
            else:
                result_summary = f"Winner changed; new winner hotkey: {winner}."

            asyncio.create_task(
                # Scheduled only after placement persistence.
                generate_diff_report_and_notify_tournament_completed(
                    tournament,
                    challenger_repo,
                    result_summary,
                    winner,
                    config.discord_url,
                    psql_db,
                    challenger_commit_hash=challenger_commit_hash,
                    challenger_github_token=challenger_github_token,
                )
            )
            return
        else:
            # R2 gates: before building round 2, check entrants for duplicates and cheating.
            # Flags HALT until a human approves. Approved DQs are replaced from the R1 bench
            # (next in cumulative rank). Replacements get both checks.
            if completed_round.round_number == 1:
                challengers, _eliminated, halt = await _resolve_r2_entry_after_integrity_gates(
                    tournament, completed_round, config, psql_db
                )
                winners = list(challengers)
                if halt:
                    return
                if not any(hotkey != EMISSION_BURN_HOTKEY for hotkey in winners):
                    await _carry_forward_seeded_text_continuous(tournament, completed_round, psql_db)
                    await _carry_forward_classification(tournament, psql_db)
                    await _complete_with_defending_champion(
                        tournament,
                        completed_round,
                        config,
                        psql_db,
                        reason=(
                            f"No challengers left to enter round 2 of {tournament.tournament_id} "
                            "after integrity gates; defending champion retains."
                        ),
                    )
                    return
                logger.info(f"R2 field after integrity gates: {winners}")
            if completed_round.round_number == _last_miner_round_number(tournament, plays_plan):
                # The round-3 cut leaves the last contender, about to meet the boss. Rounds 1-3 are its first three
                # head-to-heads: if the crown is already out of reach the tournament ends here and no boss round is built.
                challenger_hotkey = next((hotkey for hotkey in winners if hotkey != EMISSION_BURN_HOTKEY), None)
                if challenger_hotkey is not None:
                    try:
                        verdict = await _round_crown_verdict(tournament, challenger_hotkey, psql_db)
                    except CrownEvaluationFault as fault:
                        await _alert_crown_evaluation_fault(tournament, completed_round, fault.task_ids, config)
                        return
                    if not verdict.can_still_be_crowned:
                        await _complete_without_boss_round(
                            tournament,
                            completed_round,
                            challenger_hotkey,
                            f"{challenger_hotkey} cannot be crowned after round {completed_round.round_number}: {verdict.reason}",
                            config,
                            psql_db,
                        )
                        return
                    logger.info(f"Crown after round {completed_round.round_number}: still possible - {verdict.reason}")
            await create_next_round(tournament, completed_round, winners, config, psql_db)


async def create_basic_tournament(tournament_type: TournamentType, psql_db: PSQLDB, config: Config) -> str:
    """Create a basic tournament in the database without participants or rounds."""
    tournament_id = generate_tournament_id()

    base_contestant = await get_base_contestant(psql_db, tournament_type, config)

    # Get the actual champion's hotkey (not EMISSION_BURN_HOTKEY)
    latest_winner = await get_latest_tournament_winner_participant(psql_db, tournament_type, config)
    base_winner_hotkey = latest_winner.hotkey if latest_winner else None

    logger.info(f"Base winner hotkey (actual champion): {base_winner_hotkey}")
    logger.info(f"Base contestant hotkey (EMISSION_BURN): {base_contestant.hotkey if base_contestant else None}")

    tournament_data = TournamentData(
        tournament_id=tournament_id,
        tournament_type=tournament_type,
        status=TournamentStatus.PENDING,
        base_winner_hotkey=base_winner_hotkey,  # Store actual champion's hotkey
    )

    await create_tournament(tournament_data, psql_db)

    if base_contestant and base_contestant.hotkey:
        base_participant = TournamentParticipant(
            tournament_id=tournament_id,
            hotkey=base_contestant.hotkey,  # This will be EMISSION_BURN_HOTKEY
            training_repo=base_contestant.training_repo,
            training_commit_hash=base_contestant.training_commit_hash,
            requested_datasets=base_contestant.requested_datasets,
        )
        if tournament_type == TournamentType.QUANT:
            base_participant = await _with_boss_decoder_snapshot(base_participant)
            if not base_participant.has_decoder_snapshot:
                await _alert_boss_decoder_missing(tournament_id, config)
        await add_tournament_participants([base_participant], psql_db)

    logger.info(f"Created basic tournament {tournament_id} with type {tournament_type.value}")

    return tournament_id


def _with_decoder_snapshot(participant: TournamentParticipant, snapshot: DecoderSnapshot | None) -> TournamentParticipant:
    if snapshot is None:
        return participant
    return participant.model_copy(
        update={
            "decoder_object_name": snapshot.object_name,
            "decoder_xz_bytes": snapshot.xz_bytes,
            "decoder_sha256": snapshot.xz_sha256,
            "decoder_tar_sha256": snapshot.tar_sha256,
            "decoder_tree_sha": snapshot.tree_sha,
            "decoder_xz_version": snapshot.xz_version,
        }
    )


_DETERMINISTIC_DECODER_ERRORS = (DecoderMissing, DecoderNotRunnable, DecoderTooLarge, DecoderUnsafeMembers)


class BossDecoderAttempt(BaseModel):
    """Outcome of snapshotting the boss's decoder: a snapshot, or why there is none and whether a retry could help."""

    snapshot: DecoderSnapshot | None = None
    deterministic: bool = False


async def _attempt_boss_decoder_snapshot(participant: TournamentParticipant, attempts: int) -> BossDecoderAttempt:
    """Snapshot the boss's decoder/ at its pinned commit, retrying transient failures up to `attempts` times.

    A boss with no pinned repo/commit, or whose decoder/ is missing, unsafe, too large or not runnable, will never
    have a usable decoder: that is deterministic and is not retried. Anything else (clone timeout, MinIO, OSError)
    may pass next time. Never raises.
    """
    if not participant.training_repo or not participant.training_commit_hash:
        logger.error("Boss has no pinned repo/commit to snapshot a decoder from; it will scored-fail every freeform task")
        return BossDecoderAttempt(deterministic=True)
    for attempt in range(1, attempts + 1):
        try:
            snapshot = await snapshot_decoder(
                participant.training_repo, participant.training_commit_hash, None, service_cst.BUCKET_NAME
            )
        except _DETERMINISTIC_DECODER_ERRORS as e:
            logger.error(
                f"Boss {participant.training_repo}@{participant.training_commit_hash} has no usable decoder snapshot "
                f"({e}); it will scored-fail every freeform task"
            )
            return BossDecoderAttempt(deterministic=True)
        except Exception as e:
            # RuntimeError is already token-sanitised by decoder_snapshot; the boss repo is public anyway.
            logger.error(
                f"Boss decoder snapshot attempt {attempt}/{attempts} failed for "
                f"{participant.training_repo}@{participant.training_commit_hash}: {type(e).__name__}: {e}"
            )
            if attempt < attempts:
                await asyncio.sleep(t_cst.BOSS_DECODER_SNAPSHOT_RETRY_SLEEP_SECONDS)
            continue
        return BossDecoderAttempt(snapshot=snapshot)
    return BossDecoderAttempt()


async def _with_boss_decoder_snapshot(participant: TournamentParticipant, attempts: int | None = None) -> TournamentParticipant:
    """Snapshot the boss's decoder/ at its pinned commit; on failure the snapshot fields stay None.

    Every repo must carry a decoder: a boss without one scored-fails every freeform task, which is
    how a pre-quant champion loses the freeform slot. Never raises, so the tournament row is never left
    without its boss participant; a deterministic failure is remembered so the pending loop does not retry it.
    """
    outcome = await _attempt_boss_decoder_snapshot(participant, attempts or t_cst.BOSS_DECODER_SNAPSHOT_ATTEMPTS)
    if outcome.deterministic:
        _BOSS_DECODER_DETERMINISTIC.add(participant.tournament_id)
    return _with_decoder_snapshot(participant, outcome.snapshot)


async def _alert_boss_decoder_missing(tournament_id: str, config: Config) -> None:
    """Once per tournament and failure kind per process: a quant boss without a decoder snapshot scored-fails freeform tasks."""
    deterministic = tournament_id in _BOSS_DECODER_DETERMINISTIC
    if deterministic:
        message = (
            f"Quant tournament {tournament_id}: the boss repo has no usable decoder snapshot (missing, unsafe, too large "
            f"or not runnable at its pinned commit). It will scored-fail every freeform task. Not retrying."
        )
    else:
        message = (
            f"Quant tournament {tournament_id}: the boss decoder snapshot failed with a transient error and is still "
            f"being retried while the tournament is pending. Until it succeeds the boss will scored-fail freeform tasks."
        )
    try:
        await _alert_once(f"{tournament_id}:{deterministic}", _BOSS_DECODER_ALERTED, message, config)
    except Exception as e:
        logger.error(f"Could not send boss decoder alert for tournament {tournament_id}: {e}")


async def _repair_quant_boss_participant(tournament_id: str, config: Config) -> None:
    """While a quant tournament is pending, give it its boss row and a decoder snapshot if either is missing.

    A transient snapshot failure (or one lost to a restart: nothing remembers it was transient) is retried no more
    often than the cooldown; a boss with no usable decoder for good is not retried. Never raises.
    """
    try:
        psql_db = config.psql_db
        participants = await get_tournament_participants(tournament_id, psql_db)
        boss = next((p for p in participants if p.hotkey == EMISSION_BURN_HOTKEY), None)
        if boss is not None and boss.has_decoder_snapshot:
            _BOSS_DECODER_NEXT_REPAIR_AT.pop(tournament_id, None)
            return
        if boss is not None and tournament_id in _BOSS_DECODER_DETERMINISTIC:
            await _alert_boss_decoder_missing(tournament_id, config)
            return
        if time.monotonic() < _BOSS_DECODER_NEXT_REPAIR_AT.get(tournament_id, 0.0):
            return
        _BOSS_DECODER_NEXT_REPAIR_AT[tournament_id] = time.monotonic() + t_cst.BOSS_DECODER_REPAIR_COOLDOWN_SECONDS

        if boss is None:
            base_contestant = await get_base_contestant(psql_db, TournamentType.QUANT, config)
            if not base_contestant or not base_contestant.hotkey:
                logger.error(f"Quant tournament {tournament_id} has no boss participant and no base contestant to rebuild it")
                return
            logger.warning(f"Quant tournament {tournament_id} has no boss participant; recreating it")
            boss = TournamentParticipant(
                tournament_id=tournament_id,
                hotkey=base_contestant.hotkey,
                training_repo=base_contestant.training_repo,
                training_commit_hash=base_contestant.training_commit_hash,
                requested_datasets=base_contestant.requested_datasets,
            )
            current = await _with_boss_decoder_snapshot(boss, attempts=1)
            await add_tournament_participants([current], psql_db)
        else:
            current = await _with_boss_decoder_snapshot(boss, attempts=1)
            if current.has_decoder_snapshot:
                await set_tournament_participant_decoder_snapshot(current, psql_db)
                logger.info(f"Boss decoder snapshot recovered for quant tournament {tournament_id}")
        if not current.has_decoder_snapshot:
            await _alert_boss_decoder_missing(tournament_id, config)
        else:
            _BOSS_DECODER_NEXT_REPAIR_AT.pop(tournament_id, None)
    except Exception as e:
        logger.error(f"Boss participant repair failed for quant tournament {tournament_id}: {e}", exc_info=True)


async def _snapshot_participant_decoder(responding_node: RespondingNode) -> bool:
    """Lint the entrant's build and snapshot its decoder/ at the registered commit; False excludes it.

    One clone serves both: the build lint (registration_lint.check_registration_lint, immutable
    dependencies) runs on it first, then the snapshot. While QUANT_REGISTRATION_LINT_ENFORCE is False the lint is warn-only: it
    logs a failing entrant's violations and the entrant is enrolled. When it is True a failure raises RegistrationLintFailed here.

    The snapshot is taken once, here, and uploaded to MinIO: the trainer's decode only ever runs that
    tar, never a fresh clone, so a miner cannot swap decoders after review. A decoder/ stored in git
    LFS archives as pointer files and decodes to nothing (their loss). A huge decoder/ times out xz
    (RuntimeError) and is excluded like an oversized one.
    """
    repo = responding_node.training_repo_response
    hotkey = responding_node.node.hotkey
    with LogContext(node_hotkey=hotkey):
        try:
            responding_node.decoder_snapshot = await snapshot_decoder(
                repo.github_repo,
                repo.commit_hash,
                repo.github_token,
                service_cst.BUCKET_NAME,
                repo_check=check_registration_lint,
            )
        except RegistrationLintFailed as e:
            logger.warning(f"Excluding {hotkey}: build lint failed at {repo.commit_hash}: {e}")
            return False
        except DecoderUnsafeMembers as e:
            logger.warning(f"Excluding {hotkey}: {e}")
            return False
        except DecoderMissing:
            logger.warning(f"Excluding {hotkey}: no decoder/ at the pinned commit {repo.commit_hash}")
            return False
        except DecoderTooLarge as e:
            logger.warning(f"Excluding {hotkey}: decoder/ is {e.xz_bytes} bytes after xz, cap is {e.cap}")
            return False
        except DecoderNotRunnable as e:
            logger.warning(f"Excluding {hotkey}: {e} at the pinned commit {repo.commit_hash}")
            return False
        except RuntimeError as e:
            # Already token-sanitised by decoder_snapshot.
            logger.warning(f"Excluding {hotkey}: decoder snapshot failed: {e}")
            return False
        except Exception as e:
            # Anything else (an OSError on the scratch dir, a MinIO error) excludes this node only; raising
            # would abort the gather and with it the whole registration pass. The message of an arbitrary
            # error may carry the clone URL and its token, so it is sanitised like decoder_snapshot's own.
            error = sanitize_git_text(str(e), repo.github_token)
            logger.error(f"Excluding {hotkey}: unexpected decoder snapshot error: {type(e).__name__}: {error}")
            return False
    return True


async def _nodes_with_decoder_snapshots(responding_nodes: list[RespondingNode]) -> list[RespondingNode]:
    # Each clone can take up to CLONE_TIMEOUT_SECONDS, so run them in parallel under a cap.
    semaphore = asyncio.Semaphore(DECODER_SNAPSHOT_CONCURRENCY)

    async def bounded(responding_node: RespondingNode) -> bool:
        async with semaphore:
            return await _snapshot_participant_decoder(responding_node)

    passed = await asyncio.gather(*[bounded(responding_node) for responding_node in responding_nodes])
    return [responding_node for responding_node, ok in zip(responding_nodes, passed) if ok]


async def _report_short_tournament(tournament: TournamentData, miner_count: int, min_required: int, config: Config) -> None:
    """A pending tournament below the miner minimum: warn on every pass, ping Discord once per process.

    The caller returns 0 and the pending loop moves on to the next tournament; this tournament is retried once
    TOURNAMENT_PARTICIPANT_RETRY_INTERVAL_SECONDS has passed.
    """
    retry_minutes = t_cst.TOURNAMENT_PARTICIPANT_RETRY_INTERVAL_SECONDS // 60
    logger.warning(
        f"Tournament {tournament.tournament_id} only has {miner_count} miners that accept and give repos, "
        f"need at least {min_required}. Not activating; retrying in {retry_minutes} minutes"
    )
    await _alert_once(
        tournament.tournament_id,
        _SHORT_TOURNAMENTS_ALERTED,
        f"{tournament.tournament_type.value} tournament {tournament.tournament_id} is short of miners: {miner_count} "
        f"enrolled, needs {min_required}. It stays pending and is retried every {retry_minutes} minutes; "
        f"other pending tournaments are not blocked.",
        config,
    )


async def populate_tournament_participants(tournament_id: str, config: Config, psql_db: PSQLDB) -> int:
    logger.info(
        f"Populating participants for tournament {tournament_id} with minimum requirement of {t_cst.MIN_MINERS_FOR_TOURN} miners"
    )

    tournament = await get_tournament(tournament_id, psql_db)
    if not tournament:
        logger.error(f"Tournament {tournament_id} not found")
        return 0

    if tournament.tournament_type == TournamentType.ENVIRONMENT:
        logger.info(f"Skipping environment tournament {tournament_id}; environment tournaments are retired")
        return 0

    if tournament.tournament_type == TournamentType.TEXT:
        participation_fee_rao = t_cst.TOURNAMENT_TEXT_PARTICIPATION_FEE_RAO
    elif tournament.tournament_type == TournamentType.QUANT:
        participation_fee_rao = t_cst.TOURNAMENT_QUANT_PARTICIPATION_FEE_RAO
    elif tournament.tournament_type == TournamentType.IMAGE:
        participation_fee_rao = t_cst.TOURNAMENT_IMAGE_PARTICIPATION_FEE_RAO
    else:
        raise ValueError(f"Unknown tournament type: {tournament.tournament_type}")

    fee_description = f"{participation_fee_rao / 1_000_000_000:g} TAO"
    logger.info(f"Tournament type: {tournament.tournament_type.value}, participation fee: {fee_description}")

    min_required_miners = t_cst.MIN_MINERS_FOR_TOURN

    persisted_participants = await get_tournament_participants(tournament_id, psql_db)
    persisted_hotkeys = {
        participant.hotkey
        for participant in persisted_participants
        if participant.hotkey != EMISSION_BURN_HOTKEY
    }
    if len(persisted_hotkeys) >= min_required_miners:
        logger.info(
            f"Tournament {tournament_id} already has sufficient persisted miners "
            f"({len(persisted_hotkeys)} >= {min_required_miners})"
        )
        _PARTICIPANT_NEXT_PASS_AT.pop(tournament_id, None)
        return len(persisted_hotkeys)

    # The persisted-count check above is a cheap DB read and runs on every call; only the ping pass is spaced out.
    if time.monotonic() < _PARTICIPANT_NEXT_PASS_AT.get(tournament_id, 0.0):
        logger.info(
            f"Tournament {tournament_id} has {len(persisted_hotkeys)} of {min_required_miners} miners; "
            f"next enrolment pass is not due yet"
        )
        return 0
    _PARTICIPANT_NEXT_PASS_AT[tournament_id] = time.monotonic() + t_cst.TOURNAMENT_PARTICIPANT_RETRY_INTERVAL_SECONDS

    all_nodes = await get_all_nodes(psql_db)

    persisted_coldkeys: set[str] = set()
    for participant in persisted_participants:
        if participant.hotkey == EMISSION_BURN_HOTKEY:
            continue
        enrolled_node = await get_node_by_hotkey(participant.hotkey, psql_db)
        if enrolled_node and enrolled_node.coldkey:
            persisted_coldkeys.add(enrolled_node.coldkey)

    # Existing participant rows are durable proof that their fee was already charged.
    eligible_nodes = []
    for node in all_nodes:
        if node.hotkey == EMISSION_BURN_HOTKEY or node.hotkey in persisted_hotkeys:
            continue
        if node.coldkey in persisted_coldkeys:
            logger.warning(
                f"Rejecting {node.hotkey} — duplicate coldkey '{node.coldkey[:12]}…' "
                f"(coldkey already enrolled in tournament {tournament_id})"
            )
            continue
        eligible_nodes.append(node)

    if not eligible_nodes:
        logger.warning("No eligible nodes found for tournament")
        # Cheap (no pings), so keep the every-cycle recheck rather than waiting out the retry interval.
        _PARTICIPANT_NEXT_PASS_AT.pop(tournament_id, None)
        await _report_short_tournament(tournament, len(persisted_hotkeys), min_required_miners, config)
        return 0

    logger.info(f"Found {len(eligible_nodes)} eligible nodes in database")

    responding_nodes: list[RespondingNode] = []
    batch_size = t_cst.TOURNAMENT_PARTICIPANT_PING_BATCH_SIZE

    for i in range(0, len(eligible_nodes), batch_size):
        batch = eligible_nodes[i : i + batch_size]
        logger.info(
            f"Processing batch {i // batch_size + 1}/{(len(eligible_nodes) + batch_size - 1) // batch_size} "
            f"with {len(batch)} nodes"
        )

        batch_results = await asyncio.gather(
            *[_get_miner_training_repo(node, config, tournament.tournament_type) for node in batch],
            return_exceptions=True,
        )

        for node, result in zip(batch, batch_results):
            with LogContext(node_hotkey=node.hotkey):
                if isinstance(result, Exception):
                    logger.warning(f"Exception pinging {node.hotkey}: {result}")
                elif result:
                    responding_node = RespondingNode(node=node, training_repo_response=result)
                    responding_nodes.append(responding_node)
                    logger.info(f"Node responded with training repo {result.github_repo}@{result.commit_hash}")

    logger.info(f"Got {len(responding_nodes)} responding nodes")

    await validate_github_tokens(responding_nodes)

    pre_dedup_ip = len(responding_nodes)
    responding_nodes = deduplicate_by_ip_address(responding_nodes)
    if len(responding_nodes) < pre_dedup_ip:
        logger.info(
            f"Deduplicated IP addresses: {pre_dedup_ip} -> {len(responding_nodes)} nodes"
        )

    pre_dedup = len(responding_nodes)
    responding_nodes = deduplicate_by_github_account(responding_nodes)
    if len(responding_nodes) < pre_dedup:
        logger.info(
            f"Deduplicated GitHub accounts: {pre_dedup} -> {len(responding_nodes)} nodes"
        )

    pre_dedup_coldkey = len(responding_nodes)
    responding_nodes = deduplicate_by_coldkey(responding_nodes)
    if len(responding_nodes) < pre_dedup_coldkey:
        logger.info(
            f"Deduplicated coldkeys: {pre_dedup_coldkey} -> {len(responding_nodes)} nodes"
        )

    logger.info(f"Processing {len(responding_nodes)} responding nodes")

    logger.info("Validating obfuscation and license for participants...")
    validated_nodes: list[RespondingNode] = []

    for responding_node in responding_nodes:
        with LogContext(node_hotkey=responding_node.node.hotkey):
            repo_url = responding_node.training_repo_response.github_repo
            commit_hash = responding_node.training_repo_response.commit_hash
            github_token = responding_node.training_repo_response.github_token

            if not re.fullmatch(r"[0-9a-f]{40}", commit_hash.lower()):
                logger.warning(
                    f"Miner {responding_node.node.hotkey} submitted invalid commit hash '{commit_hash}' "
                    f"for repo {repo_url}. Must be a 40-char hex SHA. Excluding from tournament."
                )
                continue

            logger.info(f"Checking obfuscation for {responding_node.node.hotkey}'s repo: {repo_url}")

            is_not_obfuscated = await validate_repo_obfuscation(repo_url, commit_hash, github_token)

            if not is_not_obfuscated:
                logger.warning(
                    f"Repository {repo_url} failed obfuscation validation for hotkey {responding_node.node.hotkey}. "
                    f"Excluding from tournament."
                )
                continue

            logger.info(f"Checking license for {responding_node.node.hotkey}'s repo: {repo_url}")

            has_valid_license = await validate_repo_license(
                repo_url, github_token, commit_hash if tournament.tournament_type == TournamentType.QUANT else None
            )

            if not has_valid_license:
                logger.warning(
                    f"Repository {repo_url} failed license validation for hotkey {responding_node.node.hotkey}. "
                    f"Excluding from tournament."
                )
                continue

            validated_nodes.append(responding_node)
            logger.info(
                f"Repository {repo_url} passed obfuscation and license checks for hotkey "
                f"{responding_node.node.hotkey}"
            )

    if tournament.tournament_type == TournamentType.QUANT:
        validated_nodes = await _nodes_with_decoder_snapshots(validated_nodes)

    logger.info(
        f"Validation complete: {len(validated_nodes)} participants selected from {len(responding_nodes)} responding nodes"
    )

    for responding_node in validated_nodes:
        with LogContext(node_hotkey=responding_node.node.hotkey):
            miner_datasets = validate_requested_datasets(
                responding_node.training_repo_response.requested_datasets
            ) or None
            if miner_datasets:
                logger.info(
                    f"Miner {responding_node.node.hotkey} requested datasets: {miner_datasets}"
                )

            participant = TournamentParticipant(
                tournament_id=tournament_id,
                hotkey=responding_node.node.hotkey,
                training_repo=responding_node.training_repo_response.github_repo,
                training_commit_hash=responding_node.training_repo_response.commit_hash,
                github_token=responding_node.training_repo_response.github_token,
                requested_datasets=miner_datasets,
            )
            if tournament.tournament_type == TournamentType.QUANT:
                participant = _with_decoder_snapshot(participant, responding_node.decoder_snapshot)
            enrolled = await enroll_tournament_participant_with_fee(
                participant,
                responding_node.node.coldkey,
                participation_fee_rao,
                psql_db,
            )
            if enrolled:
                logger.info(f"Added {responding_node.node.hotkey} to tournament {tournament_id}")
            else:
                logger.warning(
                    f"Could not enroll {responding_node.node.hotkey}; "
                    "the participant and fee were both left unchanged"
                )

    persisted_participants = await get_tournament_participants(tournament_id, psql_db)
    persisted_miner_count = sum(
        participant.hotkey != EMISSION_BURN_HOTKEY
        for participant in persisted_participants
    )
    logger.info(f"Tournament {tournament_id} now has {persisted_miner_count} persisted miners")

    if persisted_miner_count >= min_required_miners:
        logger.info(
            f"Tournament {tournament_id} has sufficient miners "
            f"({persisted_miner_count} >= {min_required_miners})"
        )
        _PARTICIPANT_NEXT_PASS_AT.pop(tournament_id, None)
        return persisted_miner_count

    await _report_short_tournament(tournament, persisted_miner_count, min_required_miners, config)
    return 0


async def _get_miner_training_repo(node: Node, config: Config, tournament_type: TournamentType) -> TrainingRepoResponse | None:
    """Get training repo from a miner, similar to how submissions are fetched in the main validator cycle."""
    try:
        url = f"{TRAINING_REPO_ENDPOINT}/{tournament_type.value}"
        response = await process_non_stream_fiber_get(url, config, node)

        if not response:
            return None

        if not isinstance(response, dict):
            logger.warning(f"Invalid response format from {node.hotkey}: {response}")
            return None

        training_repo = TrainingRepoResponse(**response)

        if not training_repo.github_repo or not training_repo.commit_hash:
            logger.warning(
                f"Miner {node.hotkey} returned empty repo or commit hash: "
                f"repo={training_repo.github_repo!r} commit={training_repo.commit_hash!r}"
            )
            return None

        return training_repo

    except Exception as e:
        logger.error(f"Failed to get training repo from {node.hotkey}: {e}")
        return None


async def create_first_round_for_active_tournament(tournament_id: str, config: Config, psql_db: PSQLDB) -> bool:
    logger.info(f"Checking if tournament {tournament_id} needs first round creation")

    existing_rounds = await get_tournament_rounds(tournament_id, psql_db)
    if existing_rounds:
        logger.info(f"Tournament {tournament_id} already has {len(existing_rounds)} rounds")
        return False

    tournament = await get_tournament(tournament_id, psql_db)
    if not tournament:
        logger.error(f"Tournament {tournament_id} not found")
        return False

    if tournament.tournament_type == TournamentType.QUANT and await bind_quant_source_tournament(tournament_id, config) is None:
        # A quant tournament takes every task from a text tournament that has its boss tasks: until one is bound, no seed and
        # no round is created, and nothing is halted (this is retried every cycle).
        return False

    participants = await get_tournament_participants(tournament_id, psql_db)
    if not participants:
        logger.error(f"No participants found for tournament {tournament_id}")
        return False

    participant_nodes = []
    for participant in participants:
        if participant.hotkey == EMISSION_BURN_HOTKEY:
            continue

        node = await get_node_by_hotkey(participant.hotkey, psql_db)
        if node:
            participant_nodes.append(node)

    if not participant_nodes:
        logger.error(f"No valid nodes found for tournament {tournament_id} participants")
        return False

    # R1 pre-training de-dup: detect exact/normalized hash duplicates and exclude them from the
    # bracket (they've already paid the entry fee — they forfeit it and don't get to train).
    dedup_result = None
    if t_cst.TOURN_DEDUP_ENABLED:
        dedup_result = await detect_r1_hash_duplicates(tournament, [n.hotkey for n in participant_nodes], psql_db)
        flagged = set(dedup_result.flagged_hotkeys)
        if flagged:
            participant_nodes = [n for n in participant_nodes if n.hotkey not in flagged]
            logger.info(f"R1 dedup excluded {len(flagged)} duplicate(s) from the bracket for {tournament_id}")
        if not participant_nodes:
            logger.error(f"All participants for {tournament_id} were flagged as duplicates; cannot create first round")
            return False

    if tournament.tournament_type in (TournamentType.QUANT, TournamentType.TEXT):
        # Everything the boss trains starts now. Idempotent per role, so a retry after a partial failure
        # only fills the missing roles; the first round waits until all of them exist.
        order = seed_creation_order(tournament.tournament_type)
        seeds = await create_seed_tasks(tournament_id, config, tournament.tournament_type)
        # A role out of replacements (`failed`) counts as present: the tournament goes on without its seed.
        failed_roles = {
            row.role
            for row in await seeds_sql.get_latest_seed_tasks(tournament_id, psql_db)
            if row.status == SeedStatus.FAILED
        }
        present = {seed.role for seed in seeds} | (failed_roles & set(order))
        if len(present) < len(order):
            logger.error(f"Tournament {tournament_id}: only {len(present)}/{len(order)} seed tasks exist; retrying")
            return False

    logger.info(f"Creating first round for tournament {tournament_id} with {len(participant_nodes)} participants")

    await _create_first_round(tournament_id, tournament.tournament_type, participant_nodes, psql_db, config)

    # Eliminate the flagged duplicates now that the R1 round row exists (FK on eliminated_in_round_id)
    if dedup_result is not None:
        await apply_r1_eliminations(tournament, generate_round_id(tournament_id, 1), dedup_result, config, psql_db)

    logger.info(f"Successfully created first round for tournament {tournament_id}")
    return True


async def process_pending_tournaments(config: Config) -> list[str]:
    """
    Process all pending tournaments by populating participants and activating them.
    """
    while True:
        logger.info("Processing pending tournaments...")

        try:
            pending_tournaments = await get_tournaments_with_status(TournamentStatus.PENDING, config.psql_db)

            logger.info(f"Found {len(pending_tournaments)} pending tournaments")

            activated_tournaments = []

            for tournament in pending_tournaments:
                # One tournament raising must not stop the ones after it.
                try:
                    with LogContext(tournament_id=tournament.tournament_id):
                        if tournament.tournament_type == TournamentType.ENVIRONMENT:
                            logger.info(
                                f"Skipping environment tournament {tournament.tournament_id}; "
                                f"environment tournaments are retired"
                            )
                            continue

                        logger.info(f"Processing pending tournament {tournament.tournament_id}")

                        if tournament.tournament_type == TournamentType.QUANT:
                            await _repair_quant_boss_participant(tournament.tournament_id, config)

                        num_participants = await populate_tournament_participants(
                            tournament.tournament_id, config, config.psql_db
                        )

                        if num_participants > 0:
                            activated = await activate_pending_tournament(tournament.tournament_id, config.psql_db)
                            if activated:
                                activated_tournaments.append(tournament.tournament_id)
                                logger.info(
                                    f"Activated tournament {tournament.tournament_id} "
                                    f"with {num_participants} participants"
                                )
                                await notify_tournament_started(
                                    tournament.tournament_id,
                                    tournament.tournament_type.value,
                                    num_participants,
                                    config.discord_url,
                                )
                        else:
                            logger.warning(
                                f"Tournament {tournament.tournament_id} has too few participants, staying pending"
                            )
                except Exception as e:
                    logger.error(
                        f"Error processing pending tournament {tournament.tournament_id}: {e}", exc_info=True
                    )

            logger.info(f"Activated tournaments: {activated_tournaments}")
        except Exception as e:
            logger.error(f"Error processing pending tournaments: {e}")
        finally:
            await asyncio.sleep(t_cst.TOURNAMENT_PENDING_CYCLE_INTERVAL)


async def check_if_all_tasks_have_nodes_assigned(round_id: str, config: Config) -> bool:
    """
    True if all tasks have nodes assigned, False otherwise
    """
    logger.info(f"Checking if all tasks in round {round_id} have nodes assigned...")

    round_tasks = await get_tournament_tasks(round_id, config.psql_db)

    if not round_tasks:
        logger.warning(f"No tasks found for round {round_id}")
        return False

    logger.info(f"Found {len(round_tasks)} tasks for round {round_id}")

    tasks_without_nodes = []
    tasks_with_nodes = []

    for task in round_tasks:
        assigned_nodes = await task_sql.get_nodes_assigned_to_task(task.task_id, config.psql_db)
        if assigned_nodes:
            tasks_with_nodes.append(task.task_id)
            logger.info(f"Task {task.task_id} has {len(assigned_nodes)} nodes assigned")
        else:
            tasks_without_nodes.append(task.task_id)
            logger.warning(f"Task {task.task_id} has no nodes assigned")

    if tasks_without_nodes:
        logger.warning(f"Round {round_id} has {len(tasks_without_nodes)} tasks without nodes: {tasks_without_nodes}")
        logger.warning(f"Round {round_id} has {len(tasks_with_nodes)} tasks with nodes: {tasks_with_nodes}")
        return False

    logger.info(f"All {len(round_tasks)} tasks in round {round_id} have nodes assigned")
    return True


async def _alert_missing_boss_round_seeds(error: MissingBossRoundSeeds, round_id: str, config: Config) -> None:
    """A round stays PENDING while a role has no live seed (seed_tasks re-draws it each cycle): tell a human, once."""
    await alert_seed_issue(
        f"{error.tournament_id}:boss-round-missing-seeds:{','.join(sorted(error.roles))}",
        f"Tournament {error.tournament_id}: round {round_id} cannot start, no live seed for {error.roles}. "
        f"The round stays PENDING while the seed is re-drawn each cycle.",
        config,
    )


async def process_pending_rounds(config: Config):
    """
    Process all pending rounds by creating tasks and assigning nodes to them.
    """
    logger.info("Processing pending rounds...")

    while True:
        try:
            pending_rounds = await get_tournament_rounds_with_status(RoundStatus.PENDING, config.psql_db)

            logger.info(f"Found {len(pending_rounds)} pending rounds")

            for round_data in pending_rounds:
                with LogContext(tournament_id=round_data.tournament_id, round_id=round_data.round_id):
                    logger.info(f"Processing pending round {round_data.round_id} (type: {round_data.round_type})")

                    try:
                        tournament = await get_tournament(round_data.tournament_id, config.psql_db)
                        logger.info(f"Found tournament {tournament.tournament_id} with status {tournament.status}")

                        if round_data.round_type == RoundType.GROUP:
                            logger.info("Processing GROUP round")
                            groups_data = await get_tournament_groups(round_data.round_id, config.psql_db)
                            logger.info(f"Found {len(groups_data)} groups")
                            groups = []
                            for group_data in groups_data:
                                members = await get_tournament_group_members(group_data.group_id, config.psql_db)
                                member_ids = [member.hotkey for member in members]
                                groups.append(Group(member_ids=member_ids))
                                logger.info(f"Group {group_data.group_id}: {len(member_ids)} members")
                            round_structure = GroupRound(
                                groups=groups, round_id=round_data.round_id, round_number=round_data.round_number,
                            )
                        else:
                            logger.info("Processing KNOCKOUT round")
                            pairs = await get_tournament_pairs(round_data.round_id, config.psql_db)
                            logger.info(f"Found {len(pairs)} pairs: {[(p.hotkey1, p.hotkey2) for p in pairs]}")
                            round_structure = KnockoutRound(
                                pairs=[(pair.hotkey1, pair.hotkey2) for pair in pairs],
                                round_id=round_data.round_id, round_number=round_data.round_number,
                            )

                        logger.info(f"About to create tournament tasks for round {round_data.round_id}")
                        tasks = await _create_tournament_tasks(
                            round_data.tournament_id,
                            round_structure,
                            tournament.tournament_type,
                            round_data.is_final_round,
                            config,
                        )
                        logger.info(f"Created {len(tasks)} tasks for round {round_data.round_id}")

                        logger.info("About to assign nodes to tournament tasks")
                        await assign_nodes_to_tournament_tasks(
                            round_data.tournament_id,
                            round_structure,
                            config.psql_db,
                            round_data.is_final_round,
                        )
                        logger.info("Finished assigning nodes to tournament tasks")

                        if await check_if_all_tasks_have_nodes_assigned(round_data.round_id, config):
                            logger.info(f"Setting round {round_data.round_id} to ACTIVE status")
                            await update_round_status(round_data.round_id, RoundStatus.ACTIVE, config.psql_db)
                            logger.info(f"Successfully processed pending round {round_data.round_id} with {len(tasks)} tasks")
                        else:
                            logger.warning(
                                f"Round {round_data.round_id} has tasks without nodes assigned. Keeping round as PENDING."
                            )
                            logger.info(f"Round {round_data.round_id} will be processed again in the next cycle")

                    except MissingBossRoundSeeds as e:
                        await _alert_missing_boss_round_seeds(e, round_data.round_id, config)
                    except Exception as e:
                        logger.error(f"Error processing pending round {round_data.round_id}: {e}")

        except Exception as e:
            logger.error(f"Error processing pending rounds: {e}")
        finally:
            await asyncio.sleep(t_cst.TOURNAMENT_PENDING_ROUND_CYCLE_INTERVAL)


async def _alert_if_near_weekly_deadline(tournament: TournamentData, config: Config) -> None:
    """Ping Discord once if this tournament is still active within the alert window before the
    Friday completion deadline (see TOURNAMENT_DEADLINE_* in constants.py).

    Completion is a manual step, so this is a reminder only - it never forces a tournament to
    finish, and it doesn't try to guess whether the deadline will actually be missed.
    """
    now = datetime.now(timezone.utc)
    if now.weekday() != t_cst.TOURNAMENT_DEADLINE_DAY_OF_WEEK:
        return
    deadline = now.replace(hour=t_cst.TOURNAMENT_DEADLINE_HOUR, minute=0, second=0, microsecond=0)
    alert_start = deadline - timedelta(minutes=t_cst.TOURNAMENT_DEADLINE_ALERT_MINUTES_BEFORE)
    if not (alert_start <= now < deadline):
        return

    await _alert_once(
        tournament.tournament_id,
        _DEADLINE_ALERTED_TOURNAMENTS,
        f"Tournament deadline approaching\n"
        f"Tournament: {tournament.tournament_id} ({tournament.tournament_type.value})\n"
        f"Still ACTIVE with under {t_cst.TOURNAMENT_DEADLINE_ALERT_MINUTES_BEFORE} minutes left before the "
        f"{t_cst.TOURNAMENT_DEADLINE_HOUR}:00 UTC Friday deadline. If it's actually finished, complete it manually now.",
        config,
    )


async def process_active_tournaments(config: Config):
    """
    Process all active tournaments by advancing them if needed.
    """
    logger.info("Processing active tournaments...")

    while True:
        try:
            active_tournaments = await get_tournaments_with_status(TournamentStatus.ACTIVE, config.psql_db)
            for tournament in active_tournaments:
                # One tournament raising must not stop the ones after it.
                try:
                    with LogContext(tournament_id=tournament.tournament_id):
                        if tournament.tournament_type == TournamentType.ENVIRONMENT:
                            logger.info(
                                f"Skipping environment tournament {tournament.tournament_id}; "
                                f"environment tournaments are retired"
                            )
                            continue

                        logger.info(f"Processing active tournament {tournament.tournament_id}")
                        await _alert_if_near_weekly_deadline(tournament, config)
                        if tournament.tournament_type in (TournamentType.QUANT, TournamentType.TEXT):
                            await process_tournament_seed_tasks(tournament.tournament_id, config)
                            halt_reason = await seed_halt_reason(tournament.tournament_id, config.psql_db)
                            if halt_reason:
                                logger.error(f"Tournament {tournament.tournament_id} is halted, not advancing: {halt_reason}")
                                continue
                        rounds = await get_tournament_rounds(tournament.tournament_id, config.psql_db)
                        if not rounds:
                            logger.info(f"Tournament {tournament.tournament_id} has no rounds, creating first round...")
                            await create_first_round_for_active_tournament(tournament.tournament_id, config, config.psql_db)
                        else:
                            current_round = rounds[-1]
                            if current_round.status == RoundStatus.ACTIVE:
                                if await check_if_round_is_completed(current_round, config):
                                    await update_round_status(current_round.round_id, RoundStatus.COMPLETED, config.psql_db)
                                    logger.info(
                                        f"Tournament {tournament.tournament_id} round {current_round.round_id} is completed, "
                                        f"advancing..."
                                    )
                                    await advance_tournament(tournament, current_round, config, config.psql_db)
                            elif current_round.status == RoundStatus.COMPLETED:
                                # If the round is already completed but tournament is still active,
                                # we need to advance the tournament
                                logger.info(
                                    f"Tournament {tournament.tournament_id} round {current_round.round_id} is already completed, "
                                    f"checking if tournament should advance..."
                                )
                                await advance_tournament(tournament, current_round, config, config.psql_db)
                except Exception as e:
                    logger.error(
                        f"Error processing active tournament {tournament.tournament_id}: {e}", exc_info=True
                    )
        except Exception as e:
            logger.error(f"Error processing active tournaments: {e}", exc_info=True)
        finally:
            await asyncio.sleep(t_cst.TOURNAMENT_ACTIVE_CYCLE_INTERVAL)


async def process_freeform_publications(config: Config):
    """Re-derive and redo the freeform publications a restart or an HF outage lost; first pass at startup."""
    logger.info("Processing freeform publications...")

    while True:
        try:
            await reconcile_freeform_publications(config, config.psql_db)
        except Exception as e:
            logger.error(f"Error reconciling freeform publications: {type(e).__name__}", exc_info=True)
        finally:
            await asyncio.sleep(t_cst.FREEFORM_PUBLICATION_RECONCILE_INTERVAL)


async def _return_boss_round_for_node_assignment(
    tournament: TournamentData,
    completed_round: TournamentRoundData,
    outcome: RoundOutcome,
    config: Config,
    psql_db: PSQLDB,
) -> None:
    """Put a boss round that holds tasks with no assigned nodes back to PENDING.

    PENDING is what gets the tasks trained: process_pending_rounds assigns nodes to anything in the
    round without them and flips it back to ACTIVE, after which the round completes and advances normally.
    A task that never ran must not be scored against anyone, so the round is not resolved around it.
    """
    if not outcome.unassigned_task_ids:
        logger.error(f"Round {completed_round.round_id} deferred with no unassigned tasks attached; not advancing")
        return

    await update_round_status(completed_round.round_id, RoundStatus.PENDING, psql_db)
    logger.warning(
        f"Round {completed_round.round_id} returned to PENDING to assign nodes to "
        f"{len(outcome.unassigned_task_ids)} orphaned task(s): {outcome.unassigned_task_ids}"
    )
    await _notify_discord(
        f"Boss round returned for node assignment\n"
        f"Tournament: {tournament.tournament_id} ({tournament.tournament_type.value})\n"
        f"Round: {completed_round.round_id}\n"
        f"{outcome.deferred_reason}\n"
        f"Most likely a crash between creating a task and returning the round to PENDING. "
        f"No action needed unless it repeats.",
        config,
    )


async def _add_boss_round_deciders(
    tournament: TournamentData,
    completed_round: TournamentRoundData,
    outcome: RoundOutcome,
    config: Config,
    psql_db: PSQLDB,
) -> None:
    """Add the boss round's decider tasks and put the round back to PENDING.

    PENDING is what gets the tasks trained: process_pending_rounds assigns nodes to anything in the
    round without them (giving each decider its own expected_repo_name) and flips it back to ACTIVE,
    after which the round completes and advances normally. Boss-round task creation is idempotent on
    the task count, so the pending pass will not add a second set.

    Failure to create leaves the round COMPLETED and unadvanced, so the next cycle retries. The
    partial batch is rolled back by the creator, so the retry starts from the same state this one did.
    """
    # A boss round of a seeded text or planned image tournament has no draws (it is decided on the crown rule), so it has no
    # deciders.
    if tournament.tournament_type != TournamentType.QUANT and await plays_round_plan(tournament, psql_db):
        raise RuntimeError(
            f"Tournament {tournament.tournament_id} plays the round plan: its boss round never adds deciders"
        )

    # Nothing to create - the round already holds tasks that never got nodes (a crash between
    # creating deciders and this status flip). PENDING is the whole fix: node assignment picks them
    # up and the round runs them.
    if outcome.unassigned_task_ids:
        await update_round_status(completed_round.round_id, RoundStatus.PENDING, psql_db)
        logger.warning(
            f"Round {completed_round.round_id} returned to PENDING to assign nodes to "
            f"{len(outcome.unassigned_task_ids)} orphaned task(s): {outcome.unassigned_task_ids}"
        )
        await _notify_discord(
            f"Boss round returned for node assignment\n"
            f"Tournament: {tournament.tournament_id} ({tournament.tournament_type.value})\n"
            f"Round: {completed_round.round_id}\n"
            f"{outcome.deferred_reason}\n"
            f"Most likely a crash between creating a draw decider and returning the round to PENDING. "
            f"No action needed unless it repeats.",
            config,
        )
        return

    resolution = outcome.draw_resolution
    if resolution is None:
        logger.error(f"Round {completed_round.round_id} deferred with no draw resolution attached; not advancing")
        return

    logger.info(
        f"Boss round {completed_round.round_id} drew {len(resolution.drawn_task_ids)} task(s) "
        f"({resolution.drawn_task_ids}); adding deciders before it can be resolved"
    )

    try:
        tasks = await create_boss_round_decider_tasks(
            tournament.tournament_id,
            completed_round.round_id,
            config,
            resolution.decider_task_types,
        )
    except Exception as e:
        logger.error(
            f"Failed to create boss-round decider tasks for round {completed_round.round_id}: {e}. "
            f"Round stays completed and unadvanced; retrying next cycle.",
            exc_info=True,
        )
        # Some causes retry out of it (a flaky content service), some never will - an unknown
        # continuous-SFT lineage, or a drawn task whose type has no creation route. Those spin
        # silently on a 60s loop forever, so say so once, as every other blocking path here does.
        await _alert_once(
            completed_round.round_id,
            _DECIDER_CREATION_FAILED_ROUNDS,
            f"Boss round decider creation FAILED\n"
            f"Tournament: {tournament.tournament_id} ({tournament.tournament_type.value})\n"
            f"Round: {completed_round.round_id}\n"
            f"Error: {e}\n"
            f"Types requested: {[t.value for t in resolution.decider_task_types]}\n"
            f"The round will retry every cycle but will NOT advance until this succeeds.",
            config,
        )
        return

    await update_round_status(completed_round.round_id, RoundStatus.PENDING, psql_db)
    logger.info(f"Round {completed_round.round_id} returned to PENDING with {len(tasks)} decider task(s)")

    await _notify_discord(
        f"Boss round extended - drawn task(s)\n"
        f"Tournament: {tournament.tournament_id} ({tournament.tournament_type.value})\n"
        f"Round: {completed_round.round_id}\n"
        f"{resolution.reason}\n"
        f"Added {len(tasks)} task(s): {[str(task.task_id) for task in tasks]}\n"
        f"The drawn task(s) keep their results but do not count toward the dethrone tally.",
        config,
    )


async def _add_seeded_text_big_task(
    tournament: TournamentData,
    completed_round: TournamentRoundData,
    outcome: RoundOutcome,
    config: Config,
    psql_db: PSQLDB,
) -> None:
    """Stage 2 of a seeded text boss round: add the big task and put the round back to PENDING.

    PENDING is what gets it trained: process_pending_rounds assigns both players to the new task and flips the round back
    to ACTIVE, after which it completes and is resolved over all seven tasks. Creation is idempotent (a round that already
    holds its big task only gets the status flip), so a crash between the two is repaired on the next pass.

    Failure to create leaves the round COMPLETED and unadvanced, so the next cycle retries, with a one-time alert.
    """
    try:
        task = await create_seeded_text_big_task(tournament.tournament_id, completed_round.round_id, config)
    except Exception as e:
        logger.error(
            f"Failed to create the big task of boss round {completed_round.round_id}: {e}. "
            f"Round stays completed and unadvanced; retrying next cycle.",
            exc_info=True,
        )
        await _alert_once(
            completed_round.round_id,
            _BIG_TASK_CREATION_FAILED_ROUNDS,
            f"Boss round big task creation FAILED\n"
            f"Tournament: {tournament.tournament_id} ({tournament.tournament_type.value})\n"
            f"Round: {completed_round.round_id}\n"
            f"Error: {e}\n"
            f"The round will retry every cycle but will NOT advance until this succeeds.",
            config,
        )
        return

    await update_round_status(completed_round.round_id, RoundStatus.PENDING, psql_db)
    logger.info(f"Round {completed_round.round_id} returned to PENDING with its big task {task.task_id}")
    await _notify_discord(
        f"Boss round extended - big task\n"
        f"Tournament: {tournament.tournament_id} ({tournament.tournament_type.value})\n"
        f"Round: {completed_round.round_id}\n"
        f"{outcome.deferred_reason}\n"
        f"Added task {task.task_id} ({task.model_id}).",
        config,
    )


async def _alert_empty_score_groups(
    tournament: TournamentData,
    completed_round: TournamentRoundData,
    empty_score_groups: list[EmptyScoreGroup],
    config: Config,
) -> None:
    """Shout about a round we refuse to advance, once per round per process.

    The log line repeats every cycle so the wedge stays visible in `pm2 logs`; the Discord ping
    does not, because this fires on a 60s loop and would otherwise hammer the webhook until
    someone intervenes.
    """
    detail = "\n".join(
        f"  {group.group_id} (task {group.task_id}, {group.participants} participants)" for group in empty_score_groups
    )
    logger.error(
        f"REFUSING TO ADVANCE tournament {tournament.tournament_id} from round {completed_round.round_id}: "
        f"{len(empty_score_groups)} group(s) finished with no valid scores.\n{detail}"
    )

    await _alert_once(
        completed_round.round_id,
        _EMPTY_SCORE_ROUNDS_ALERTED,
        f"Tournament advancement BLOCKED\n"
        f"Tournament: {tournament.tournament_id} ({tournament.tournament_type.value})\n"
        f"Round: {completed_round.round_id}\n"
        f"{len(empty_score_groups)} group(s) completed with no valid scores:\n{detail}\n"
        f"The next round has NOT been created and no one has been eliminated. "
        f"Evaluation data is missing for these groups — fix the scores, then the cycle will advance on its own.",
        config,
    )


async def _alert_crown_evaluation_fault(
    tournament: TournamentData, completed_round: TournamentRoundData, task_ids: list[str], config: Config
) -> None:
    """Hold a round whose crown tasks have an evaluation fault, once per round per process (as _alert_empty_score_groups).

    Nothing is advanced, decided or changed: the round stays completed and unadvanced, so the next cycle reads the results
    again and the round proceeds on its own once the evaluation results exist.
    """
    logger.error(
        f"HOLDING tournament {tournament.tournament_id} at round {completed_round.round_id}: both entries trained and neither "
        f"has a result on task(s) {task_ids}"
    )
    await _alert_once(
        completed_round.round_id,
        _CROWN_EVALUATION_FAULT_ROUNDS_ALERTED,
        f"Tournament crown evaluation fault\n"
        f"Tournament: {tournament.tournament_id} ({tournament.tournament_type.value})\n"
        f"Round: {completed_round.round_id}\n"
        f"Task(s) {', '.join(task_ids)}: the contender's and the boss's trainings both succeeded and neither has an "
        f"evaluation result.\n"
        f"Nothing has been advanced or decided. Evaluation data is missing for these tasks; the round resolves on its own "
        f"once the results exist.",
        config,
    )


async def _alert_once(round_id: str, already_alerted: set[str], message: str, config: Config) -> None:
    """Ping Discord once per round per process for a condition that retries on a 60s loop."""
    if round_id in already_alerted:
        return
    already_alerted.add(round_id)
    await _notify_discord(message, config)


async def _notify_discord(message: str, config: Config) -> None:
    discord_url = config.discord_url
    if discord_url:
        try:
            await send_to_discord(
                webhook=discord_url,
                message=message,
            )
        except Exception as e:
            logger.error(f"Failed to send Discord notification: {e}")


async def _majority_failure_blocks_completion(tournament_task: TournamentTask, config: Config) -> bool:
    """Hold a mostly-failed task behind a manual review gate.

    Returns True while the task must not be treated as complete.

    The failed trainings are terminal, so the failure ratio never improves on its own. Without
    a gate the round wedges forever and the Discord warning re-fires every cycle. Instead we
    open one review row per task and alert once; a human decides whether the failures are the
    miners' own (approve, and the round advances) or an infrastructure fault (reset the
    trainings instead, and the gate clears itself once they pass).
    """
    trainings = await get_training_status_for_task(tournament_task.task_id, config.psql_db)
    if not exceeds_failure_threshold(trainings):
        return False

    review = await task_failure_reviews_sql.get_task_failure_review(tournament_task.task_id, config.psql_db)
    if review and review.status == TaskFailureReviewStatus.APPROVED:
        logger.info(
            f"Task {tournament_task.task_id} has majority training failures but was manually approved "
            f"at {review.reviewed_at}; allowing it to complete."
        )
        return False

    failed_hotkeys = [
        hotkey
        for hotkey, status in trainings.items()
        if status in {TaskStatus.FAILURE.value, TaskStatus.PREP_TASK_FAILURE.value}
    ]
    logger.info(
        f"More than half of the trainings for task {tournament_task.task_id} failed "
        f"({len(failed_hotkeys)}/{len(trainings)}); awaiting manual review."
    )

    newly_opened = await task_failure_reviews_sql.insert_task_failure_review(
        TournamentTaskFailureReview(
            task_id=tournament_task.task_id,
            tournament_id=tournament_task.tournament_id,
            round_id=tournament_task.round_id,
            failed_hotkeys=failed_hotkeys,
            total_trainings=len(trainings),
        ),
        config.psql_db,
    )

    # Only ping on the cycle that opened the gate; it is re-checked every ~60s thereafter.
    if newly_opened:
        await _notify_discord(
            f"Warning: Task {tournament_task.task_id} in Tournament Round {tournament_task.round_id} "
            f"has more than half tasks failed, please investigate.\n"
            f"Failed {len(failed_hotkeys)}/{len(trainings)}: {', '.join(hk[:8] for hk in failed_hotkeys)}\n"
            f"The round will NOT advance until this is reviewed. If the failures are legitimate, approve with:\n"
            f"UPDATE tournament_task_failure_reviews SET status='approved', reviewed_at=now() "
            f"WHERE task_id='{tournament_task.task_id}';",
            config,
        )

    return True


async def _quant_task_completion(
    tournament_task: TournamentTask, task_obj: AnyTypeTask, config: Config
) -> tuple[bool, str] | None:
    """The quant-only completion outcomes; None leaves the task to the ordinary rules.

    A boss-round seed (the task of the boss's entry) is never replaced once attached. When it failed prep after attach,
    or failed with the boss's row failed, and the challenger has a usable run, it counts as completed and the round
    result gives the slot to the challenger. A boss-round seed that failed prep with no usable challenger run also counts
    as completed, and the boss keeps the slot by default. A successful task whose majority of failed trainings is the
    boss's own failed entry is resolved by the round, so it needs no review.
    """
    if task_obj.status == TaskStatus.SUCCESS.value:
        trainings = await get_training_status_for_task(tournament_task.task_id, config.psql_db)
        if exceeds_failure_threshold(trainings) and await seeds_sql.boss_compression_entry_failed(
            tournament_task.task_id, config.psql_db
        ):
            logger.info(f"Task {tournament_task.task_id}: the boss's compression entry failed; the round resolves it, no review")
            return True, "Task completed successfully"
        return None

    seed_role = await seeds_sql.boss_side_seed_failure(tournament_task.task_id, task_obj.status, config.psql_db)
    if seed_role is not None:
        # An attached boss-round seed is never replaced: the round counts the slot as the boss's failure
        # (round_results.get_knockout_winners).
        stage = "prep" if task_obj.status == TaskStatus.PREP_TASK_FAILURE.value else "training"
        reason = f"boss-side seed {seed_role.value} failed {stage} after attach"
        await alert_seed_issue(
            boss_side_failure_key(tournament_task.tournament_id, tournament_task.task_id),
            f"Tournament {tournament_task.tournament_id} round {tournament_task.round_id}: {reason} (task {task_obj.task_id}, "
            f"status {task_obj.status}); not replaced, the slot goes to the challenger",
            config,
        )
        return True, f"Boss-side seed failure ({reason}); the challenger takes the slot."

    if task_obj.status == TaskStatus.PREP_TASK_FAILURE.value:
        seed = await seeds_sql.get_seed_task_by_task_id(tournament_task.task_id, config.psql_db)
        if seed is not None and seed.role in ANY_BOSS_ROUND_SEED_ROLES:
            # Nobody has a result here, and an attached boss-round seed is never replaced.
            await alert_seed_issue(
                boss_side_failure_key(tournament_task.tournament_id, tournament_task.task_id),
                f"Tournament {tournament_task.tournament_id} round {tournament_task.round_id}: boss-round seed "
                f"{seed.role.value} failed prep and nobody has a usable result (task {task_obj.task_id}); "
                f"not replaced, the slot stays with the boss",
                config,
            )
            return True, (
                f"Boss-round seed {seed.role.value} failed prep and nobody has a result; "
                f"not replaced, the boss keeps the slot by default."
            )

    if task_obj.status == TaskStatus.FAILURE.value and await seeds_sql.boss_compression_entry_failed(
        tournament_task.task_id, config.psql_db
    ):
        # The boss's run and the challenger's both came to nothing: the ordinary rule holds, the boss wins the task by default.
        return True, "The boss's compression entry failed and the challenger has no successful run; boss wins by default."

    if task_obj.status == TaskStatus.AWAITING_UPSTREAM.value:
        return False, "Held until its upstream instruct task is scored"

    return None


async def is_tourn_task_completed(
    tournament_task: TournamentTask, task_obj: AnyTypeTask, config: Config, final_round: bool = False
) -> tuple[bool, str]:
    """
    Checks if the tournament task is completed.
    If completed successfully, checks if majority trainings failed.
    If completed with failure, notifies via Discord once and keeps the round blocked.
    If completed with prep task failure, creates a replacement immediately.
    If not completed, returns False.

    Returns a tuple of (is_completed, reason)
    """

    if task_obj.task_type in QUANT_TASK_TYPES:
        quant_completion = await _quant_task_completion(tournament_task, task_obj, config)
        if quant_completion is not None:
            return quant_completion

    if task_obj.status == TaskStatus.SUCCESS.value:
        if await _majority_failure_blocks_completion(tournament_task, config):
            return False, "More than half of the trainings failed - awaiting manual review"
        return True, "Task completed successfully"

    elif task_obj.status == TaskStatus.FAILURE.value:
        await _alert_once(
            str(tournament_task.task_id),
            _FAILED_TASKS_ALERTED,
            f"Warning: Task {tournament_task.task_id} in Tournament Round {tournament_task.round_id} "
            f"has failed, please investigate.",
            config,
        )
        return False, "Tournament task failed."

    elif task_obj.status == TaskStatus.PREP_TASK_FAILURE.value:
        seed = await seeds_sql.get_seed_task_by_task_id(tournament_task.task_id, config.psql_db)
        if seed is not None and seed.role in SWAPPED_SEED_ROLES and seed.status != SeedStatus.FAILED:
            # A text or quant round seed is redrawn by the seed loop, which moves its place in the round to the new task.
            # Once the role is out of replacements (`failed`) the loop is done with it: the ordinary replacement below
            # takes over.
            return False, "seed task failed prep; the seed is redrawn"
        logger.info(f"Task {task_obj.task_id} failed during preparation, creating replacement immediately.")
        new_task_id = await replace_tournament_task(
            tournament_task.task_id,
            tournament_task.tournament_id,
            tournament_task.round_id,
            tournament_task.group_id,
            tournament_task.pair_id,
            config,
            is_final_round=final_round,
        )
        return False, f"Task failed during preparation. Replaced with a new task {new_task_id}."

    return False, "Tournament task not completed. Status: " + task_obj.status


async def check_if_round_is_completed(round_data: TournamentRoundData, config: Config) -> bool:
    """Check if a round should be marked as completed based on task completion."""
    logger.info(f"Checking if round {round_data.round_id} should be completed...")

    round_tasks = await get_tournament_tasks(round_data.round_id, config.psql_db)

    if not round_tasks:
        logger.info(f"No tasks found for round {round_data.round_id}")
        return False

    task_objects = [await task_sql.get_task(task.task_id, config.psql_db) for task in round_tasks]

    task_completion_checks = [
        await is_tourn_task_completed(tournament_task, task_obj, config, round_data.is_final_round)
        for tournament_task, task_obj in zip(round_tasks, task_objects)
    ]

    assert len(round_tasks) == len(task_completion_checks), "Number of tasks and completion checks do not match"

    logger.info("Task completion check summary:")
    for task, completion_check in zip(round_tasks, task_completion_checks):
        if not completion_check[0]:
            logger.info(f"Task {task.task_id} is not completed. Reason: {completion_check[1]}")
        else:
            logger.info(f"Task {task.task_id} is completed. Reason: {completion_check[1]}")

    if all(completion_check[0] for completion_check in task_completion_checks):
        logger.info(f"Round {round_data.round_id} is completed.")
        return True
    if round_data.is_final_round and await _close_boss_round_early(round_data, config):
        logger.info(f"Round {round_data.round_id} is completed: it stopped before the tasks nobody started.")
        return True
    logger.info(f"Round {round_data.round_id} is not completed.")
    return False


async def _close_boss_round_early(round_data: TournamentRoundData, config: Config) -> bool:
    """Close the unstarted tasks of a boss round played in order once the challenger can no longer be crowned on rounds 1-3
    and the boss-round tasks scored so far (boss_round_order.BossRoundTurn.closes_early).

    Every unstarted task is set to SUCCESS, unplayed, in one statement that applies only from a status before training
    starts (UNSTARTED_TASK_STATUSES) and while none of its training rows has left pending (task_sql.close_unstarted_task),
    so a task that moved on or was dispatched meanwhile is left alone and rechecked. A task still training is cancelled
    first (boss_round_cancel.cancel_boss_round_tasks: closed like an unstarted one, its runs stopped on the trainers), and
    the round is rechecked next cycle. Nothing is deleted:
    its rows stay pending and are never fetched (tournament_sql.get_tournament_training_tasks), and the head-to-heads leave
    it out (round_results.challenger_head_to_heads). A task already past training is evaluated and scored as usual; its
    result cannot bring the crown back. Returns True when the round is complete after that: nothing is in flight. The close
    waits while the boss's own run on a text seed (made at tournament start) is not trained and evaluated, so its output can
    still be carried forward. Any other round is left alone (False).
    """
    try:
        turn = await boss_round_turn_of(round_data.tournament_id, round_data.round_id, config.psql_db)
    except CrownEvaluationFault as fault:
        # The round's rows wait meanwhile (orchestrator.BossRoundOrderHold); it resolves on its own once the results exist.
        tournament = await get_tournament(round_data.tournament_id, config.psql_db)
        await _alert_crown_evaluation_fault(tournament, round_data, fault.task_ids, config)
        return False
    if turn is None:
        return False
    await _alert_if_boss_round_stalled(round_data, turn, config)
    if turn.cancels_early:
        for task in turn.cancels_early:
            if await boss_run_made_upfront(task.task_id, config.psql_db) and not await _boss_upfront_run_settled(
                task.task_id, config.psql_db
            ):
                logger.info(
                    f"Boss round {round_data.round_id}: the boss's own run on seed task {task.task_id} is not trained and "
                    f"evaluated yet; the task is cancelled once it is, so its output can still be carried forward"
                )
                return False
        cancelled = await cancel_boss_round_tasks(turn, config)
        logger.info(
            f"Boss round {round_data.round_id}: the challenger cannot be crowned ({turn.crown_reason}); cancelled the "
            f"task(s) still training {cancelled}"
        )
        # Rechecked next cycle with the cancelled tasks read as unplayed.
        return False
    if not turn.closes_early:
        return False
    unstarted = [task.task_id for task in turn.unstarted]
    logger.info(
        f"Boss round {round_data.round_id}: the challenger cannot be crowned ({turn.crown_reason}); closing the unstarted "
        f"task(s) {unstarted} unplayed"
    )
    for task_id in unstarted:
        if await boss_run_made_upfront(task_id, config.psql_db) and not await _boss_upfront_run_settled(task_id, config.psql_db):
            logger.info(
                f"Boss round {round_data.round_id}: the boss's own run on seed task {task_id} is not trained and evaluated "
                f"yet; the round stops once it is, so its output can still be carried forward"
            )
            return False
    for task_id in unstarted:
        upfront = await boss_run_made_upfront(task_id, config.psql_db)
        closed = await task_sql.close_unstarted_task(task_id, EMISSION_BURN_HOTKEY if upfront else None, config.psql_db)
        if not closed:
            logger.warning(f"Boss-round task {task_id} moved on before it could be closed; rechecked next cycle")
            return False
    return not turn.in_flight


async def _alert_if_boss_round_stalled(round_data: TournamentRoundData, turn: BossRoundTurn, config: Config) -> None:
    """Alert once per round when a boss round has had no task blocking (nothing training) for
    BOSS_ROUND_STALL_ALERT_SECONDS because a task still in prep keeps it from releasing the next one
    (BossRoundTurn.stalled_on), naming the task(s) and their status. The wait is measured from the first time this process
    saw the round stalled; it changes nothing."""
    stalled_on = turn.stalled_on
    if not stalled_on:
        _BOSS_ROUND_STALLED_SINCE.pop(round_data.round_id, None)
        return
    since = _BOSS_ROUND_STALLED_SINCE.setdefault(round_data.round_id, time.monotonic())
    if time.monotonic() - since < t_cst.BOSS_ROUND_STALL_ALERT_SECONDS:
        return
    blocking = ", ".join(f"{task.task_id} ({task.task_type.value}, {task.status.value})" for task in stalled_on)
    logger.warning(f"Boss round {round_data.round_id}: nothing training; waiting for the prep of {blocking}")
    await _alert_once(
        round_data.round_id,
        _BOSS_ROUND_STALL_ALERTED,
        f"Boss round stalled\n"
        f"Tournament: {round_data.tournament_id}\n"
        f"Round: {round_data.round_id}\n"
        f"Nothing has been training for over {t_cst.BOSS_ROUND_STALL_ALERT_SECONDS // 3600} h: the round plays its tasks "
        f"in order of GPU hours and waits for the prep of {blocking}.",
        config,
    )


async def _boss_upfront_run_settled(task_id: str, psql_db: PSQLDB) -> bool:
    """Whether the boss is done with its run on a text seed: the run failed, or it trained and its evaluation finished."""
    boss_status = (await get_training_status_for_task(task_id, psql_db)).get(EMISSION_BURN_HOTKEY)
    if boss_status == TrainingStatus.FAILURE.value:
        return True
    if boss_status != TrainingStatus.SUCCESS.value:
        return False
    return any(
        row[db_cst.HOTKEY] == EMISSION_BURN_HOTKEY and row[db_cst.EVALUATION_STATUS] in _FINISHED_EVALUATION_STATUSES
        for row in await task_sql.get_task_evaluation_rows(UUID(task_id), psql_db)
    )


async def process_tournament_scheduling(config: Config):
    """
    Process tournament scheduling to automatically start new tournaments when the previous ones finish.
    Checks text, image and quant tournaments independently. A type in PAUSED_TOURNAMENT_TYPES opens no new tournament.
    Environment tournaments are retired and no longer scheduled.

    Tournaments open only at their designated UTC day and hour. A start up to
    TOURNAMENT_START_DELAY_TOLERANCE_HOURS late is still accepted; after that the
    system waits until the next week's designated time. The first tournament of a type
    uses the same window.
    """
    logger.info("Processing tournament scheduling...")

    while True:
        try:
            for tournament_type in [TournamentType.TEXT, TournamentType.IMAGE, TournamentType.QUANT]:
                await check_and_start_tournament(tournament_type, config.psql_db, config)

        except Exception as e:
            logger.error(f"Error processing tournament scheduling: {e}")
        finally:
            await asyncio.sleep(t_cst.TOURNAMENT_ACTIVE_CYCLE_INTERVAL)


async def check_and_start_tournament(tournament_type: TournamentType, psql_db: PSQLDB, config: Config):
    """
    Check if we should start a new tournament of the given type.
    """
    with LogContext(tournament_type=tournament_type.value):
        # Before anything else, so the next tournament's boss is seeded from the uploaded repository.
        await upload_completed_tournament_winner(tournament_type, psql_db, config)

        # Check if there's already an active tournament of this type
        active_tournament = await get_active_tournament(psql_db, tournament_type)
        if active_tournament:
            logger.info(f"Active {tournament_type.value} tournament exists: {active_tournament.tournament_id}")
            return

        # A paused type opens no new tournament; the winner upload above and a tournament already running still go on.
        if tournament_type in t_cst.PAUSED_TOURNAMENT_TYPES:
            logger.info(f"{tournament_type.value} tournaments are paused - not opening a new one")
            return

        # Check if there's a pending tournament of this type
        pending_tournaments = await get_tournaments_with_status(TournamentStatus.PENDING, psql_db)
        pending_of_type = [t for t in pending_tournaments if t.tournament_type == tournament_type]
        if pending_of_type:
            logger.info(f"Pending {tournament_type.value} tournament exists: {pending_of_type[0].tournament_id}")
            return

        # Get the latest tournament and open a new one only inside the designated window.
        latest_tournament, created_at = await get_latest_tournament_with_created_at(psql_db, tournament_type)

        reference = None
        if latest_tournament and latest_tournament.status not in {TournamentStatus.ACTIVE, TournamentStatus.PENDING}:
            completed_at = await get_tournament_completion_time(latest_tournament.tournament_id, psql_db)
            reference = completed_at or created_at
        elif latest_tournament:
            return

        if await should_start_new_tournament_after_interval(reference, tournament_type):
            if latest_tournament:
                previous = f" (previous tournament {latest_tournament.tournament_id})"
            else:
                previous = " (first of this type)"
            logger.info(f"Starting new {tournament_type.value} tournament at designated time{previous}")
            new_tournament_id = await create_basic_tournament(tournament_type, psql_db, config)
            logger.info(f"Created new {tournament_type.value} tournament: {new_tournament_id}")
        else:
            logger.info(f"Waiting for next designated start time for {tournament_type.value} tournament")


async def get_tournament_completion_time(tournament_id: str, psql_db: PSQLDB) -> datetime | None:
    """Get the completion time (updated_at) for a completed tournament."""
    async with await psql_db.connection() as connection:
        query = """
            SELECT updated_at
            FROM tournaments
            WHERE tournament_id = $1 AND status = 'completed'
        """
        result = await connection.fetchval(query, tournament_id)
        return result


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment


def _upcoming_designated_start(
    now: datetime, tournament_type: TournamentType, not_before: datetime | None = None
) -> datetime:
    """The next designated start that can still be used, including one whose delay window is open."""
    now = _as_utc(now)
    target_weekday, target_hour = _get_tournament_schedule(tournament_type)
    days_until = (target_weekday - now.weekday()) % 7
    candidate = (now + timedelta(days=days_until)).replace(hour=target_hour, minute=0, second=0, microsecond=0)
    tolerance = timedelta(hours=t_cst.TOURNAMENT_START_DELAY_TOLERANCE_HOURS)
    if now >= candidate + tolerance:
        candidate += timedelta(days=7)
    if not_before is not None and candidate <= _as_utc(not_before):
        candidate += timedelta(days=7)
    return candidate


def _in_designated_start_window(now: datetime, tournament_type: TournamentType, not_before: datetime | None) -> bool:
    """True from the designated start until one hour later, and only for a slot after not_before."""
    now = _as_utc(now)
    start = _upcoming_designated_start(now, tournament_type, not_before)
    tolerance = timedelta(hours=t_cst.TOURNAMENT_START_DELAY_TOLERANCE_HOURS)
    return start <= now < start + tolerance


async def should_start_new_tournament_after_interval(last_created_at, tournament_type: TournamentType) -> bool:
    """
    True only inside the designated start window for this tournament type.

    The window opens at the scheduled UTC day and hour and stays open for
    TOURNAMENT_START_DELAY_TOLERANCE_HOURS. A missed window waits until next week.
    The first tournament of a type uses the same window. A tournament already opened
    in the current window does not open another one until the following week.
    """
    now = datetime.now(timezone.utc)
    not_before = _as_utc(last_created_at) if last_created_at else None
    upcoming = _upcoming_designated_start(now, tournament_type, not_before)
    tolerance = timedelta(hours=t_cst.TOURNAMENT_START_DELAY_TOLERANCE_HOURS)

    if _in_designated_start_window(now, tournament_type, not_before):
        logger.info(
            f"{tournament_type.value} tournament - in designated window "
            f"({upcoming.strftime('%Y-%m-%d %H:%M UTC')} "
            f"for {t_cst.TOURNAMENT_START_DELAY_TOLERANCE_HOURS}h) - ready to start"
        )
        return True

    hours_until = (upcoming - now).total_seconds() / 3600
    scheduled_day, scheduled_hour = _get_tournament_schedule(tournament_type)
    on_scheduled_day = now.weekday() == scheduled_day
    todays_start = now.replace(hour=scheduled_hour, minute=0, second=0, microsecond=0)
    missed_today = on_scheduled_day and now >= todays_start + tolerance and (not_before is None or todays_start > not_before)
    if missed_today:
        logger.info(
            f"{tournament_type.value} tournament - missed designated window, "
            f"next opportunity: {upcoming.strftime('%Y-%m-%d %H:%M UTC')} (in {hours_until:.2f} hours)"
        )
    else:
        logger.info(
            f"{tournament_type.value} tournament - next designated start: {upcoming.strftime('%Y-%m-%d %H:%M UTC')} "
            f"(in {hours_until:.2f} hours) - waiting for scheduled time"
        )
    return False


def _get_tournament_schedule(tournament_type: TournamentType) -> tuple[int, int]:
    """
    Get the scheduled day of week and hour for a specific tournament type.

    Returns (day_of_week, hour) where day_of_week is 0=Monday through 6=Sunday.
    """
    if tournament_type == TournamentType.TEXT:
        return (t_cst.TOURNAMENT_SCHEDULE_TEXT_DAY_OF_WEEK, t_cst.TOURNAMENT_SCHEDULE_TEXT_HOUR)
    elif tournament_type == TournamentType.IMAGE:
        return (t_cst.TOURNAMENT_SCHEDULE_IMAGE_DAY_OF_WEEK, t_cst.TOURNAMENT_SCHEDULE_IMAGE_HOUR)
    elif tournament_type == TournamentType.QUANT:
        return (t_cst.TOURNAMENT_SCHEDULE_QUANT_DAY_OF_WEEK, t_cst.TOURNAMENT_SCHEDULE_QUANT_HOUR)
    else:
        # Default fallback
        return (0, 14)


def _calculate_next_tournament_start_time(last_created_at: datetime, tournament_type: TournamentType) -> datetime:
    """
    Calculate the next valid tournament start time based on configured day of week and hour for the tournament type.

    Returns the next occurrence of the scheduled day/hour that is after last_created_at.
    """
    # Get current time for reference
    now = datetime.now(timezone.utc)

    # Use the later of last_created_at or now as our reference point
    reference_time = max(last_created_at, now)

    target_weekday, target_hour = _get_tournament_schedule(tournament_type)

    # Find the next occurrence of the target day
    current_weekday = reference_time.weekday()
    days_until_target = (target_weekday - current_weekday) % 7

    # If days_until_target is 0, we're on the target day - check if time has passed
    if days_until_target == 0:
        candidate = reference_time.replace(hour=target_hour, minute=0, second=0, microsecond=0)
        if reference_time.hour == target_hour:
            return candidate
        if candidate > reference_time:
            return candidate
        # Time has passed today, schedule for next week
        days_until_target = 7

    next_target_day = reference_time + timedelta(days=days_until_target)
    next_start = next_target_day.replace(hour=target_hour, minute=0, second=0, microsecond=0)

    return next_start



_winner_upload_attempted_at: dict[str, datetime] = {}


async def upload_completed_tournament_winner(tournament_type: TournamentType, psql_db: PSQLDB, config: Config) -> None:
    """Upload the winner's repository of the latest completed tournament of a type, once it is marked completed.

    Completion is a manual step, so the winner's code stays private until then. Idempotent: a winner whose backup_repo is
    set is skipped. A failed upload is retried at most every WINNER_UPLOAD_RETRY_INTERVAL seconds. Never raises.
    """
    try:
        tournament = await get_latest_completed_tournament(psql_db, tournament_type)
        if not tournament or not tournament.winner_hotkey:
            return
        winner = await get_tournament_participant(tournament.tournament_id, tournament.winner_hotkey, psql_db)
        if not winner or winner.backup_repo or not winner.training_repo:
            return
        now = datetime.now(timezone.utc)
        last_attempt = _winner_upload_attempted_at.get(tournament.tournament_id)
        if last_attempt and (now - last_attempt).total_seconds() < t_cst.WINNER_UPLOAD_RETRY_INTERVAL:
            return
        _winner_upload_attempted_at[tournament.tournament_id] = now
        logger.info(f"Tournament {tournament.tournament_id} is completed; uploading winner repository for {winner.hotkey}")
        await upload_participant_repository(
            tournament.tournament_id, tournament.tournament_type, winner.hotkey, 1, config, psql_db
        )
    except Exception as e:
        logger.error(f"Winner repository upload for {tournament_type.value} failed: {type(e).__name__}: {e}", exc_info=True)


async def upload_participant_repository(
    tournament_id: str, tournament_type: str, hotkey: str, position: int, config: Config, psql_db: PSQLDB
):
    logger.info(f"Uploading repository for tournament participant: {hotkey} (position: {position})")

    participant = await get_tournament_participant(tournament_id, hotkey, psql_db)

    if not participant or not participant.training_repo:
        logger.warning(f"No training repository found for participant {hotkey}")
        return None

    backup_repo_url = await upload_tournament_participant_repository(
        tournament_id=tournament_id,
        tournament_type=tournament_type,
        participant_hotkey=hotkey,
        training_repo=participant.training_repo,
        commit_hash=participant.training_commit_hash or "",
        config=config,
        position=position,
        participant_github_token=participant.github_token,
    )

    if backup_repo_url:
        await update_tournament_participant_backup_repo(tournament_id, hotkey, backup_repo_url, psql_db)
        logger.info(f"Successfully stored backup repository URL for {hotkey}: {backup_repo_url}")
        if tournament_type == TournamentType.QUANT:
            try:
                schedule_freeform_release(tournament_id, hotkey, config, psql_db)
            except Exception as e:
                logger.error(f"Decoder release could not be scheduled for {hotkey}: {type(e).__name__}")
    else:
        logger.warning(f"Repository upload failed for participant {hotkey}")

    return backup_repo_url
