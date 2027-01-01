import asyncio
import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import NamedTuple

from fastapi import APIRouter
from fastapi import Depends
from fastapi import HTTPException

import validator.scoring.constants as cts
import validator.tournament.constants as tourn_cst
from core.logging import get_logger
from core.models.quant_models import QuantFreeformRule
from core.models.task_models import QUANT_TASK_TYPES
from core.models.task_models import TaskType
from validator.app.config import Config
from validator.app.dependencies import get_api_key
from validator.app.dependencies import get_config
from validator.db import constants as db_cst
from validator.db.sql import continuous_sft as continuous_sft_sql
from validator.db.sql import gpu_costs
from validator.db.sql import tasks as task_sql
from validator.db.sql import tournament_seeds as seeds_sql
from validator.db.sql import tournaments as tournament_sql
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.emission_balance import get_emission_base_weights
from validator.scoring.tournaments import calculate_tournament_type_scores_from_data
from validator.scoring.tournaments import paid_place_shares
from validator.scoring.weights import get_tournament_burn_details
from validator.scoring.weights import stored_boss_head_to_heads
from validator.scoring.weights import stored_boss_rank_comparisons
from validator.tasks.models import QuantFreeformRawTask
from validator.tasks.models import RawTask
from validator.tasks.models import freeform_penalty_policy
from validator.tasks.models import is_absolutely_scored_grpo
from validator.tournament.classification import is_classification_task
from validator.tournament.constants import LATEST_TOURNAMENTS_CACHE_KEY
from validator.tournament.constants import LATEST_TOURNAMENTS_CACHE_TTL
from validator.tournament.cost_calculator import calculate_weekly_costs
from validator.tournament.cost_calculator import get_week_window
from validator.tournament.models import ActiveTournamentInfo
from validator.tournament.models import ActiveTournamentParticipant
from validator.tournament.models import ActiveTournamentsResponse
from validator.tournament.models import BossComparison
from validator.tournament.models import ClassificationTaskInfo
from validator.tournament.models import DetailedTournamentRoundResult
from validator.tournament.models import DetailedTournamentTaskScore
from validator.tournament.models import LatestTournamentsDetailsResponse
from validator.tournament.models import NextTournamentDates
from validator.tournament.models import NextTournamentInfo
from validator.tournament.models import PairedExampleWins
from validator.tournament.models import PvPIndividualEnvScore
from validator.tournament.models import PvPPairEnvResult
from validator.tournament.models import RoundStatus
from validator.tournament.models import TaskKind
from validator.tournament.models import TextRoundSpec
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentDetailsResponse
from validator.tournament.models import TournamentHistoryEntry
from validator.tournament.models import TournamentHistoryResponse
from validator.tournament.models import TournamentParticipant
from validator.tournament.models import TournamentResultsWithWinners
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TournamentType
from validator.tournament.models import WeeklyTournamentGpuCostsResponse
from validator.tournament.performance_calculator import calculate_boss_round_performance_differences
from validator.tournament.performance_calculator import get_tournament_performance_data
from validator.tournament.round_results import plays_round_plan
from validator.tournament.round_results import round_task_boss_comparisons
from validator.tournament.thresholds import PASS_RATE_RULE
from validator.tournament.thresholds import summarise_paired_examples
from validator.tournament.tournament_manager import _calculate_next_tournament_start_time
from validator.tournament.tournament_manager import _get_tournament_schedule
from validator.tournament.tournament_manager import get_tournament_completion_time
from validator.transfers.tao_price import get_tao_price_usd


logger = get_logger(__name__)


def _participants_without_github_tokens(participants: list[TournamentParticipant]) -> list[TournamentParticipant]:
    """Strip PATs before HTTP/Redis; internal DB/orchestration still uses full TournamentParticipant."""
    return [p.model_copy(update={"github_token": None}) for p in participants]


def _public_participants(participants: list[TournamentParticipant]) -> list[TournamentParticipant]:
    """Strip what must never leave the validator before HTTP/Redis; internal DB/orchestration keeps the full model.

    The PAT and, for quant tournaments, the decoder snapshot's MinIO object name. The training repo URL stays (it names
    the repo, which stays private until the champion handover; results are labelled by it), and the snapshot hashes
    are public.
    """
    return [p.model_copy(update={"decoder_object_name": None}) for p in _participants_without_github_tokens(participants)]


async def _get_paired_example_wins(
    task_id: str, task_details, participant_scores: list[dict], psql_db
) -> PairedExampleWins | None:
    """Per-example split for a head-to-head task, or None where the winner came from the mean loss.

    Only asked for on knockout and boss rounds, and only for the task types that store per-example
    vectors - everything else, including every task run before the vectors existed and every GRPO
    task scored within its batch, reports None and leaves its consumer on the losses. A GRPO task
    scored absolutely is split per prompt with no dead zone, in points of score.
    """
    if task_details is None or task_details.task_type not in (
        *tourn_cst.PAIRED_BOSS_ROUND_TASK_TYPES,
        *tourn_cst.QUANT_PAIRED_TASK_TYPES,
        *tourn_cst.GRPO_PAIRED_TASK_TYPES,
    ):
        return None

    # Must be the same two submissions the winner logic compared, or this reports a split between
    # a pair that never contested the task. A submission rejected as a non-finetune carries
    # SCORE_PENALTY (-1) and is excluded from winning; the read-time test for that is a
    # non-negative score, since the resolved loser is persisted at 0.0 and has to stay in.
    eligible = [
        score[db_cst.HOTKEY]
        for score in participant_scores
        if score.get(db_cst.TEST_LOSS) is not None and (score.get(db_cst.TASK_NODE_QUALITY_SCORE) or 0) >= 0
    ]
    if len(eligible) != 2:
        # Byes, failed evaluations and penalised submissions: nothing to pair against.
        return None

    if task_details.task_type in QUANT_TASK_TYPES:
        return await summarise_paired_examples(task_id, eligible[0], eligible[1], psql_db, task_type=task_details.task_type)
    if task_details.task_type in tourn_cst.GRPO_PAIRED_TASK_TYPES:
        return await summarise_paired_examples(
            task_id,
            eligible[0],
            eligible[1],
            psql_db,
            deadzone_nats=PASS_RATE_RULE.deadzone,
            strict_fingerprint=True,
            unit=PASS_RATE_RULE.unit,
        )
    return await summarise_paired_examples(task_id, eligible[0], eligible[1], psql_db)


def _group_round_split_scores(task_details, participant_scores: list[dict]) -> list[dict] | None:
    """The boss's and the best-scoring miner's score rows on a group round's absolutely scored GRPO task, the two a per-prompt
    split is reported for; None for any other task, or when either side has no result."""
    if task_details is None or not is_absolutely_scored_grpo(task_details):
        return None
    scored = [score for score in participant_scores if score.get(db_cst.TEST_LOSS) is not None]
    boss = next((score for score in scored if score[db_cst.HOTKEY] == EMISSION_BURN_HOTKEY), None)
    miners = [score for score in scored if score[db_cst.HOTKEY] != EMISSION_BURN_HOTKEY]
    if boss is None or not miners:
        return None
    best = max(miners, key=lambda score: score.get(db_cst.TASK_NODE_QUALITY_SCORE) or 0)
    return [boss, best]


async def _no_split() -> None:
    return None


# A finished round's results do not change, so its comparisons are computed once and kept for a while.
BOSS_COMPARISONS_TTL_SECONDS = 600
# Kept in Redis for every process. The key carries a schema version and a fingerprint of the scores the verdicts were
# computed from, so a replayed round or a changed shape never reads an earlier answer.
BOSS_COMPARISONS_REDIS_TTL_SECONDS = 24 * 60 * 60
# "No comparisons" (a tournament that does not play the round plan, a failed or timed-out computation) is remembered
# briefly so such a request does not recompute every time.
BOSS_COMPARISONS_NEGATIVE_TTL_SECONDS = 60
BOSS_COMPARISONS_COMPUTE_TIMEOUT_SECONDS = 60


class BossComparisonsKey(NamedTuple):
    tournament_id: str
    task_id: str
    scores_fingerprint: str


_boss_comparisons_cache: dict[BossComparisonsKey, tuple[float, list[BossComparison]]] = {}


class _KeyedLocks:
    """One lock per key, dropped again once nobody holds or awaits it."""

    def __init__(self) -> None:
        self._locks: dict[BossComparisonsKey, tuple[asyncio.Lock, int]] = {}

    @asynccontextmanager
    async def hold(self, key: BossComparisonsKey):
        lock, users = self._locks.get(key) or (asyncio.Lock(), 0)
        self._locks[key] = (lock, users + 1)
        try:
            async with lock:
                yield
        finally:
            lock, users = self._locks[key]
            if users <= 1:
                del self._locks[key]
            else:
                self._locks[key] = (lock, users - 1)


_boss_comparisons_locks = _KeyedLocks()


def _scores_fingerprint(participant_scores: list[dict]) -> str:
    """A short hash of what the verdicts are computed from: each miner's score and test loss on the task."""
    rows = sorted(
        (str(score[db_cst.HOTKEY]), score.get(db_cst.TASK_NODE_QUALITY_SCORE), score.get(db_cst.TEST_LOSS))
        for score in participant_scores
    )
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


def _cached_boss_comparisons(key: BossComparisonsKey) -> list[BossComparison] | None:
    entry = _boss_comparisons_cache.get(key)
    if entry is None or entry[0] < time.monotonic():
        return None
    return entry[1]


def _store_boss_comparisons(
    key: BossComparisonsKey, comparisons: list[BossComparison], ttl: float = BOSS_COMPARISONS_TTL_SECONDS
) -> None:
    now = time.monotonic()
    for stale in [k for k, (expires, _) in _boss_comparisons_cache.items() if expires < now]:
        del _boss_comparisons_cache[stale]
    _boss_comparisons_cache[key] = (now + ttl, comparisons)


def _boss_comparisons_redis_key(key: BossComparisonsKey) -> str:
    return (
        f"{tourn_cst.BOSS_COMPARISONS_REDIS_PREFIX}:v{tourn_cst.BOSS_COMPARISONS_SCHEMA_VERSION}:"
        f"{key.tournament_id}:{key.task_id}:{key.scores_fingerprint}"
    )


async def _redis_boss_comparisons(redis_db, key: BossComparisonsKey) -> list[BossComparison] | None:
    """A finished round's comparisons as another process (or an earlier request) stored them; None when none are stored."""
    if redis_db is None:
        return None
    try:
        raw = await redis_db.get(_boss_comparisons_redis_key(key))
        return None if not raw else [BossComparison.model_validate(item) for item in json.loads(raw)]
    except Exception:
        logger.warning("Failed to read cached boss comparisons", exc_info=True)
        return None


async def _store_redis_boss_comparisons(
    redis_db, key: BossComparisonsKey, comparisons: list[BossComparison], ttl: int = BOSS_COMPARISONS_REDIS_TTL_SECONDS
) -> None:
    if redis_db is None:
        return
    try:
        payload = json.dumps([comparison.model_dump(mode="json") for comparison in comparisons])
        await redis_db.set(_boss_comparisons_redis_key(key), payload, ex=ttl)
    except Exception:
        logger.warning("Failed to cache boss comparisons", exc_info=True)


async def _get_boss_comparisons(
    tournament, round_data, tasks, task_details, participant_scores: list[dict], psql_db, redis_db=None
) -> list[BossComparison] | None:
    """Each scored miner's head-to-head against the boss on the one task of a finished round 1-3 of a tournament that plays
    the round plan (the verdict the crown uses), or None anywhere else or when it cannot be read.

    Reporting only: a failure here leaves the field out and never fails the endpoint.
    """
    if tournament.tournament_type == TournamentType.ENVIRONMENT:
        return None
    if round_data.status != RoundStatus.COMPLETED or round_data.is_final_round or len(tasks) != 1 or task_details is None:
        return None
    if round_data.round_number not in {spec.round_number for spec in tourn_cst.round_plan(tournament.tournament_type)}:
        return None
    key = BossComparisonsKey(
        str(tournament.tournament_id), str(tasks[0].task_id), _scores_fingerprint(participant_scores)
    )
    cached = _cached_boss_comparisons(key)
    if cached is not None:
        return cached or None
    try:
        # One computation per round task at a time: a request that waited finds the answer of the one before it.
        async with _boss_comparisons_locks.hold(key):
            cached = _cached_boss_comparisons(key)
            if cached is None:
                cached = await _redis_boss_comparisons(redis_db, key)
            if cached is None:
                if not await plays_round_plan(tournament, psql_db):
                    _store_boss_comparisons(key, [], BOSS_COMPARISONS_NEGATIVE_TTL_SECONDS)
                    await _store_redis_boss_comparisons(redis_db, key, [], BOSS_COMPARISONS_NEGATIVE_TTL_SECONDS)
                    return None
                hotkeys = [score[db_cst.HOTKEY] for score in participant_scores]
                try:
                    cached = await asyncio.wait_for(
                        round_task_boss_comparisons(tournament, key.task_id, task_details, hotkeys, psql_db),
                        timeout=BOSS_COMPARISONS_COMPUTE_TIMEOUT_SECONDS,
                    )
                except Exception:
                    _store_boss_comparisons(key, [], BOSS_COMPARISONS_NEGATIVE_TTL_SECONDS)
                    raise
                if cached:
                    await _store_redis_boss_comparisons(redis_db, key, cached)
                else:
                    await _store_redis_boss_comparisons(redis_db, key, cached, BOSS_COMPARISONS_NEGATIVE_TTL_SECONDS)
            _store_boss_comparisons(
                key, cached, BOSS_COMPARISONS_TTL_SECONDS if cached else BOSS_COMPARISONS_NEGATIVE_TTL_SECONDS
            )
        return cached or None
    except Exception:
        logger.warning(f"Failed to get boss comparisons for round {round_data.round_id}", exc_info=True)
        return None


async def _seeded_text_seed_task_ids(tournament: TournamentData, psql_db) -> frozenset[str] | None:
    """Every seed task (any role, any attempt) of a seeded text tournament; None for any other tournament, or when the seed
    rows cannot be read (the task kinds are then left out)."""
    if tournament.tournament_type != TournamentType.TEXT:
        return None
    try:
        history = await seeds_sql.get_seed_task_history(tournament.tournament_id, psql_db)
    except Exception:
        logger.warning(f"Failed to read the seed rows of tournament {tournament.tournament_id}", exc_info=True)
        return None
    return frozenset(str(seed.task_id) for seed in history) or None


def _text_round_spec(seed_task_ids: frozenset[str] | None, round_data) -> TextRoundSpec | None:
    """The TEXT_ROUND_PLAN entry of a seeded text tournament's miner round; None for any other round."""
    if seed_task_ids is None or round_data.round_type != "group":
        return None
    return next((spec for spec in tourn_cst.TEXT_ROUND_PLAN if spec.round_number == round_data.round_number), None)


def _round_task_kind(task: RawTask | None, seed_task_ids: frozenset[str]) -> TaskKind | None:
    """The kind of a task of a seeded text round with no seed role (round 3): its classification task, or the fallback
    instruct task (task_creator.draw_classification_fallback_task): an instruct task that is not a seed and carves no
    calibration set. An instruct task drawn for a failed seed role (draw_text_round_task) carves one; a GRPO task is
    neither kind."""
    if task is None:
        return None
    if is_classification_task(task):
        return "classification"
    if task.task_type == TaskType.INSTRUCTTEXTTASK and str(task.task_id) not in seed_task_ids and not task.carve_calibration:
        return "classification_fallback"
    return None


async def _classification_infos(task_ids: list[str], psql_db) -> dict[str, ClassificationTaskInfo]:
    """The lineage and chunk index of each classification task, from its stored chunk record (one batched query)."""
    if not task_ids:
        return {}
    try:
        chunks = await continuous_sft_sql.get_continuous_sft_task_chunks(task_ids, psql_db)
    except Exception:
        logger.warning(f"Failed to read the chunk records of tasks {task_ids}", exc_info=True)
        return {}
    return {
        task_id: ClassificationTaskInfo(lineage=chunk.lineage, chunk_index=chunk.train_index)
        for task_id, chunk in chunks.items()
    }


GET_TOURNAMENT_DETAILS_ENDPOINT = "/v1/tournaments/{tournament_id}/details"
GET_LATEST_TOURNAMENTS_DETAILS_ENDPOINT = "/v1/tournaments/latest/details"
GET_TOURNAMENT_COSTS_ENDPOINT = "/v1/tournaments/costs"
GET_NEXT_TOURNAMENT_DATES_ENDPOINT = "/v1/tournaments/next-dates"
GET_ACTIVE_TOURNAMENTS_ENDPOINT = "/v1/tournaments/active"
GET_TOURNAMENT_HISTORY_ENDPOINT = "/v1/tournaments/history"


async def get_tournament_details(
    tournament_id: str,
    config: Config = Depends(get_config),
) -> TournamentDetailsResponse:
    try:
        # Fetch tournament, participants, and rounds in parallel
        tournament_task = tournament_sql.get_tournament(tournament_id, config.psql_db)
        participants_task = tournament_sql.get_tournament_participants(tournament_id, config.psql_db)
        rounds_task = tournament_sql.get_tournament_rounds(tournament_id, config.psql_db)

        tournament, participants, rounds = await asyncio.gather(tournament_task, participants_task, rounds_task)

        if not tournament:
            raise HTTPException(status_code=404, detail="Tournament not found")

        tournament_type = TournamentType(tournament.tournament_type)
        is_environment_tournament = tournament_type == TournamentType.ENVIRONMENT

        # The live pools the weight setter is using (the participation-driven split, or the fixed split once it is on),
        # so the reported figures match what actually gets set on chain.
        base_weights, _ = await get_emission_base_weights(config.psql_db)
        seed_task_ids = await _seeded_text_seed_task_ids(tournament, config.psql_db)

        detailed_rounds = []
        for round_data in rounds:
            tasks = await tournament_sql.get_tournament_tasks(round_data.round_id, config.psql_db)
            text_spec = _text_round_spec(seed_task_ids, round_data)

            round_participants = []
            if round_data.round_type == "group":
                groups = await tournament_sql.get_tournament_groups(round_data.round_id, config.psql_db)
                for group in groups:
                    group_members = await tournament_sql.get_tournament_group_members(group.group_id, config.psql_db)
                    round_participants.extend([member.hotkey for member in group_members])
            else:
                pairs = await tournament_sql.get_tournament_pairs(round_data.round_id, config.psql_db)
                for pair in pairs:
                    round_participants.extend([pair.hotkey1, pair.hotkey2])

            detailed_tasks = []

            # Collect all task IDs for batch operations
            task_ids = [task.task_id for task in tasks]

            # Fetch all task details, scores, and winners in parallel
            if task_ids:
                task_details_tasks = [task_sql.get_task(task_id, config.psql_db) for task_id in task_ids]
                scores_tasks = [
                    tournament_sql.get_all_scores_and_losses_for_task(task_id, config.psql_db) for task_id in task_ids
                ]
                winners_task = tournament_sql.get_task_winners(task_ids, config.psql_db)
                pvp_pairs_tasks = []
                pvp_individual_tasks = []
                if is_environment_tournament:
                    pvp_pairs_tasks = [
                        tournament_sql.get_pvp_pair_results(str(task_id), config.psql_db) for task_id in task_ids
                    ]
                    pvp_individual_tasks = [
                        tournament_sql.get_individual_scores(str(task_id), config.psql_db) for task_id in task_ids
                    ]

                task_details_results = await asyncio.gather(*task_details_tasks)
                scores_results = await asyncio.gather(*scores_tasks)
                task_winners = await winners_task
                pvp_pairs_results = await asyncio.gather(*pvp_pairs_tasks) if pvp_pairs_tasks else []
                pvp_individual_results = await asyncio.gather(*pvp_individual_tasks) if pvp_individual_tasks else []

                # A two-way split needs two competitors: a knockout or boss-round task has them. A group round ranks N
                # miners, so only its absolutely scored GRPO task (round 3, which the boss plays) is split, as the boss
                # against the best-scoring miner (_group_round_split_scores).
                paired_wins_results: list[PairedExampleWins | None] = [None] * len(tasks)
                if round_data.round_type != "group":
                    paired_wins_results = await asyncio.gather(
                        *[
                            _get_paired_example_wins(
                                str(task.task_id), task_details_results[i], scores_results[i], config.psql_db
                            )
                            for i, task in enumerate(tasks)
                        ]
                    )
                else:
                    group_splits = [
                        _group_round_split_scores(details, scores)
                        for details, scores in zip(task_details_results, scores_results, strict=True)
                    ]
                    paired_wins_results = await asyncio.gather(
                        *[
                            _get_paired_example_wins(str(task.task_id), task_details_results[i], split, config.psql_db)
                            if split is not None
                            else _no_split()
                            for i, (task, split) in enumerate(zip(tasks, group_splits, strict=True))
                        ]
                    )

                boss_comparisons = await _get_boss_comparisons(
                    tournament,
                    round_data,
                    tasks,
                    task_details_results[0],
                    scores_results[0],
                    config.psql_db,
                    getattr(config, "redis_db", None),
                )

                task_kinds: list[TaskKind | None] = [None] * len(tasks)
                if text_spec is not None and text_spec.seed_role is None:
                    task_kinds = [_round_task_kind(details, seed_task_ids) for details in task_details_results]
                classification_infos = await _classification_infos(
                    [str(task.task_id) for task, kind in zip(tasks, task_kinds, strict=True) if kind == "classification"],
                    config.psql_db,
                )

                for i, task in enumerate(tasks):
                    task_details = task_details_results[i]
                    participant_scores = scores_results[i]
                    winner = task_winners.get(str(task.task_id))
                    environment_names = None
                    pvp_pair_results = None
                    pvp_individual_scores = None
                    if is_environment_tournament:
                        if task_details and getattr(task_details, "environment_names", None):
                            environment_names = [str(getattr(env, "value", env)) for env in task_details.environment_names]
                        pvp_pair_results = [
                            PvPPairEnvResult(
                                hotkey_a=row.hotkey_a,
                                hotkey_b=row.hotkey_b,
                                environment_name=row.environment_name,
                                hotkey_a_wins=row.model_a_wins,
                                hotkey_b_wins=row.model_b_wins,
                                draws=row.draws,
                                total_games=row.total_games,
                            )
                            for row in pvp_pairs_results[i]
                            if row.is_complete
                        ] or None
                        pvp_individual_scores = [
                            PvPIndividualEnvScore(
                                hotkey=row.hotkey,
                                environment_name=row.environment_name,
                                score=row.score,
                            )
                            for row in pvp_individual_results[i]
                            if row.is_complete
                        ] or None

                    rule = (
                        QuantFreeformRule.of(freeform_penalty_policy(task_details))
                        if isinstance(task_details, QuantFreeformRawTask)
                        else QuantFreeformRule()
                    )
                    detailed_task = DetailedTournamentTaskScore(
                        task_id=str(task.task_id),
                        group_id=task.group_id,
                        pair_id=task.pair_id,
                        winner=winner,
                        participant_scores=participant_scores,
                        task_type=task_details.task_type if task_details else None,
                        environment_names=environment_names,
                        pvp_pair_results=pvp_pair_results,
                        pvp_individual_scores=pvp_individual_scores,
                        paired_example_wins=paired_wins_results[i],
                        boss_comparisons=boss_comparisons,
                        task_kind=task_kinds[i],
                        classification=classification_infos.get(str(task.task_id)),
                        **rule.model_dump(),
                    )
                    detailed_tasks.append(detailed_task)

            detailed_round = DetailedTournamentRoundResult(
                round_id=round_data.round_id,
                round_number=round_data.round_number,
                round_type=round_data.round_type,
                is_final_round=round_data.is_final_round,
                status=round_data.status,
                participants=list(set(round_participants)),
                tasks=detailed_tasks,
                round_task_top=text_spec.round_task_top if text_spec is not None else None,
            )
            detailed_rounds.append(detailed_round)

        tournament_results_with_winners = TournamentResultsWithWinners(
            tournament_id=tournament.tournament_id,
            rounds=detailed_rounds,
            base_winner_hotkey=tournament.base_winner_hotkey,
            winner_hotkey=tournament.winner_hotkey,
            final_positions={p.hotkey: p.final_position for p in participants if p.final_position is not None},
            # Decides the place shares, as in the weight setter's payload.
            created_at=tournament.created_at,
            # The same stored comparisons the weight setter reads, so a redirected share shows as it is set.
            boss_rank_comparisons=await stored_boss_rank_comparisons(tournament.tournament_id, config.psql_db),
            # The same stored head-to-heads the weight setter reads, so the place shares show as they are set.
            boss_head_to_heads=await stored_boss_head_to_heads(tournament.tournament_id, config.psql_db),
        )
        # Environment tournaments are retired from weight setting, so the dynamic split no longer
        # carries an environment base. Historical environment tournaments are still scored for
        # display using the (equivalent) image anchor as a stable stand-in weight.
        type_weight = base_weights.get(tournament_type, cts.TOURNAMENT_IMAGE_WEIGHT)
        tournament_type_result = calculate_tournament_type_scores_from_data(
            tournament_type, tournament_results_with_winners, type_weight
        )

        boss_round_performance = None
        sync_performance = None

        # The validator records the winner when it has decided, which can be before the status is set to completed.
        if tournament.status == TournamentStatus.COMPLETED or tournament.winner_hotkey:
            final_round = next((r for r in detailed_rounds if r.is_final_round), None)
            if final_round:
                try:
                    boss_round_performance = await calculate_boss_round_performance_differences(
                        tournament.tournament_id, config.psql_db
                    )
                except Exception as e:
                    logger.warning(f"Failed to get boss round performance data: {e}")

        if tournament.status == TournamentStatus.COMPLETED:
            try:
                sync_performance = await get_tournament_performance_data(tournament.tournament_id, config.psql_db)
            except Exception as e:
                logger.warning(f"Failed to get sync performance data: {e}")

        response = TournamentDetailsResponse(
            tournament_id=tournament.tournament_id,
            tournament_type=tournament.tournament_type,
            status=tournament.status,
            base_winner_hotkey=tournament.base_winner_hotkey,
            winner_hotkey=tournament.winner_hotkey,
            diff_report=tournament.diff_report,
            participants=_public_participants(participants),
            rounds=detailed_rounds,
            final_scores=tournament_type_result.scores,
            text_tournament_weight=base_weights[TournamentType.TEXT],
            image_tournament_weight=base_weights[TournamentType.IMAGE],
            quant_tournament_weight=base_weights.get(TournamentType.QUANT, 0.0),
            boss_round_performance=boss_round_performance,
            sync_performance=sync_performance,
            boss_head_to_heads=tournament_results_with_winners.boss_head_to_heads,
            place_shares=paid_place_shares(tournament_type, tournament_results_with_winners),
        )

        logger.info(f"Retrieved tournament details for {tournament_id}")
        return response

    except Exception as e:
        logger.error(f"Error retrieving tournament details for {tournament_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


async def get_latest_tournaments_details(
    config: Config = Depends(get_config),
) -> LatestTournamentsDetailsResponse:
    try:
        cached_data = await config.redis_db.get(LATEST_TOURNAMENTS_CACHE_KEY)
        if cached_data:
            logger.info("Returning cached latest tournament details")
            cached_dict = json.loads(cached_data)
            return LatestTournamentsDetailsResponse.model_validate(cached_dict)

        latest_text = await tournament_sql.get_latest_completed_tournament(config.psql_db, TournamentType.TEXT)
        latest_image = await tournament_sql.get_latest_completed_tournament(config.psql_db, TournamentType.IMAGE)
        latest_quant = await tournament_sql.get_latest_completed_tournament(config.psql_db, TournamentType.QUANT)

        text_details = None
        image_details = None
        quant_details = None

        if latest_text:
            text_details = await get_tournament_details(latest_text.tournament_id, config)

        if latest_image:
            image_details = await get_tournament_details(latest_image.tournament_id, config)

        if latest_quant:
            quant_details = await get_tournament_details(latest_quant.tournament_id, config)

        burn_data = await get_tournament_burn_details(config.psql_db)

        result = LatestTournamentsDetailsResponse(
            text=text_details,
            image=image_details,
            burn_data=burn_data,
            quant=quant_details,
        )

        cache_data = result.model_dump()
        await config.redis_db.set(LATEST_TOURNAMENTS_CACHE_KEY, json.dumps(cache_data), ex=LATEST_TOURNAMENTS_CACHE_TTL)
        logger.info(f"Cached latest tournament details for {LATEST_TOURNAMENTS_CACHE_TTL} seconds")

        logger.info(
            f"Retrieved latest tournament details: text={latest_text.tournament_id if latest_text else None}, "
            f"image={latest_image.tournament_id if latest_image else None}, "
            f"quant={latest_quant.tournament_id if latest_quant else None}, "
            f"burn_weight={burn_data.burn_weight:.4f}, "
            f"text_weight={burn_data.text_tournament_weight:.4f}, "
            f"image_weight={burn_data.image_tournament_weight:.4f}, "
            f"quant_weight={burn_data.quant_tournament_weight:.4f}"
        )
        return result

    except Exception as e:
        logger.error(f"Error retrieving latest tournament details: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


async def get_next_tournament_dates(
    config: Config = Depends(get_config),
) -> NextTournamentDates:
    """Get the next tournament info - either countdown to next tournament or current round number."""
    try:

        async def get_tournament_info_for_type(tournament_type: TournamentType) -> NextTournamentInfo:
            # Check if there's an active tournament first
            active_tournament = await tournament_sql.get_active_tournament(config.psql_db, tournament_type)
            if active_tournament:
                # Get current round number
                rounds = await tournament_sql.get_tournament_rounds(active_tournament.tournament_id, config.psql_db)
                current_round = len(rounds) if rounds else 1

                # Get tournament-specific schedule
                scheduled_day, scheduled_hour = _get_tournament_schedule(tournament_type)

                return NextTournamentInfo(
                    tournament_type=tournament_type,
                    current_round_number=current_round,
                    tournament_status="active",
                    interval_hours=tourn_cst.TOURNAMENT_INTERVAL_HOURS,
                    scheduled_day_of_week=scheduled_day,
                    scheduled_hour=scheduled_hour,
                    scheduled_minute=0,
                )

            # Check if there's a pending tournament
            pending_tournaments = await tournament_sql.get_tournaments_with_status(TournamentStatus.PENDING, config.psql_db)
            pending_of_type = [t for t in pending_tournaments if t.tournament_type == tournament_type]
            if pending_of_type:
                # Get tournament-specific schedule
                scheduled_day, scheduled_hour = _get_tournament_schedule(tournament_type)

                # Calculate next start date for pending tournament
                # Use current time as reference since pending tournaments are newly created
                current_time = datetime.now(timezone.utc)
                next_start = _calculate_next_tournament_start_time(current_time, tournament_type)

                return NextTournamentInfo(
                    tournament_type=tournament_type,
                    next_start_date=next_start,
                    current_round_number=1,
                    tournament_status="pending",
                    interval_hours=tourn_cst.TOURNAMENT_INTERVAL_HOURS,
                    scheduled_day_of_week=scheduled_day,
                    scheduled_hour=scheduled_hour,
                    scheduled_minute=0,
                )

            # A paused type opens no new tournament: no next start is advertised.
            if tournament_type in tourn_cst.PAUSED_TOURNAMENT_TYPES:
                return NextTournamentInfo(tournament_type=tournament_type, tournament_status="paused")

            # No active/pending tournament, calculate next start time using same logic as scheduler
            tournament, created_at = await tournament_sql.get_latest_tournament_with_created_at(config.psql_db, tournament_type)

            current_time = datetime.now(timezone.utc)

            if not tournament:
                # No previous tournament, calculate next scheduled day/hour
                next_start = _calculate_next_tournament_start_time(current_time, tournament_type)
            else:
                # Check completion time like the scheduler does
                if tournament.status == TournamentStatus.COMPLETED:
                    completed_at = await get_tournament_completion_time(tournament.tournament_id, config.psql_db)
                    time_reference = completed_at or created_at
                else:
                    time_reference = created_at

                # Calculate when the scheduled start time will be
                if time_reference.tzinfo is None:
                    time_reference = time_reference.replace(tzinfo=timezone.utc)

                next_start = _calculate_next_tournament_start_time(time_reference, tournament_type)

            # Get tournament-specific schedule
            scheduled_day, scheduled_hour = _get_tournament_schedule(tournament_type)

            return NextTournamentInfo(
                tournament_type=tournament_type,
                next_start_date=next_start,
                next_end_date=None,
                tournament_status="waiting",
                interval_hours=tourn_cst.TOURNAMENT_INTERVAL_HOURS,
                scheduled_day_of_week=scheduled_day,
                scheduled_hour=scheduled_hour,
                scheduled_minute=0,
            )

        response = NextTournamentDates(
            text=await get_tournament_info_for_type(TournamentType.TEXT),
            image=await get_tournament_info_for_type(TournamentType.IMAGE),
            # Not advertised while the scheduler will not start one.
            quant=await get_tournament_info_for_type(TournamentType.QUANT),
        )

        logger.info("Retrieved tournament info")
        return response

    except Exception as e:
        logger.error(f"Error retrieving tournament info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


async def get_active_tournaments(
    config: Config = Depends(get_config),
) -> ActiveTournamentsResponse:
    """Get currently active tournaments with participants."""
    try:

        async def get_active_tournament_info(tournament_type: TournamentType) -> ActiveTournamentInfo | None:
            tournament = await tournament_sql.get_active_tournament(config.psql_db, tournament_type)
            if not tournament:
                return None

            _, created_at = await tournament_sql.get_tournament_with_created_at(tournament.tournament_id, config.psql_db)
            participants = await tournament_sql.get_tournament_participants(tournament.tournament_id, config.psql_db)

            active_participants = [
                ActiveTournamentParticipant(
                    hotkey=p.hotkey,
                )
                for p in participants
            ]

            return ActiveTournamentInfo(
                tournament_id=tournament.tournament_id,
                tournament_type=tournament_type,
                status=tournament.status,
                participants=active_participants,
                created_at=created_at,
            )

        text_info = await get_active_tournament_info(TournamentType.TEXT)
        image_info = await get_active_tournament_info(TournamentType.IMAGE)
        quant_info = await get_active_tournament_info(TournamentType.QUANT)

        logger.info(
            f"Retrieved active tournaments: text={text_info.tournament_id if text_info else None}, "
            f"image={image_info.tournament_id if image_info else None}, "
            f"quant={quant_info.tournament_id if quant_info else None}"
        )

        return ActiveTournamentsResponse(text=text_info, image=image_info, quant=quant_info)

    except Exception as e:
        logger.error(f"Error retrieving active tournaments: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


async def get_tournament_history(
    config: Config = Depends(get_config),
) -> TournamentHistoryResponse:
    """Get the history of all active and completed tournaments."""
    try:
        # Get all active tournaments
        active_tournaments = await tournament_sql.get_tournaments_with_status(TournamentStatus.ACTIVE, config.psql_db)

        # Get all completed tournaments
        completed_tournaments = await tournament_sql.get_tournaments_with_status(TournamentStatus.COMPLETED, config.psql_db)

        # Combine and sort by created_at (newest first)
        all_tournaments = active_tournaments + completed_tournaments

        # Get created_at dates for sorting
        tournament_entries = []
        for tournament in all_tournaments:
            _, created_at = await tournament_sql.get_tournament_with_created_at(tournament.tournament_id, config.psql_db)

            tournament_entries.append(
                TournamentHistoryEntry(
                    tournament_id=tournament.tournament_id,
                    tournament_type=tournament.tournament_type,
                    status=tournament.status,
                    winner_hotkey=tournament.winner_hotkey,
                    base_winner_hotkey=tournament.base_winner_hotkey,
                    created_at=created_at,
                )
            )

        # Sort by created_at (newest first)
        tournament_entries.sort(key=lambda x: x.created_at or datetime.min.replace(tzinfo=timezone.utc), reverse=True)

        response = TournamentHistoryResponse(tournaments=tournament_entries)

        logger.info(f"Retrieved tournament history: {len(tournament_entries)} tournaments")
        return response

    except Exception as e:
        logger.error(f"Error retrieving tournament history: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


async def get_tournament_costs(
    week_offset: int = 0,
    week_start: datetime | None = None,
    config: Config = Depends(get_config),
) -> WeeklyTournamentGpuCostsResponse:
    """Return accumulated GPU costs for a Monday 09:00 UTC reporting week."""
    try:
        now = datetime.now(timezone.utc)
        window_start, default_end = get_week_window(
            now=now,
            week_offset=week_offset,
            explicit_start=week_start,
        )
        tournament_window_end = window_start + timedelta(days=7)
        is_current_window = window_start <= now < tournament_window_end
        window_end = now if is_current_window else default_end
        rows = await gpu_costs.get_weekly_cost_rows(
            window_start=window_start,
            window_end=window_end,
            tournament_window_end=tournament_window_end,
            psql_db=config.psql_db,
        )
        if not is_current_window and rows["tournaments"]:
            completed = [row for row in rows["tournaments"] if str(row["status"]) == "completed"]
            if len(completed) == len(rows["tournaments"]):
                completion_end = max(row["updated_at"] for row in completed)
                if completion_end != window_end:
                    window_end = completion_end
                    rows = await gpu_costs.get_weekly_cost_rows(
                        window_start=window_start,
                        window_end=window_end,
                        tournament_window_end=tournament_window_end,
                        psql_db=config.psql_db,
                    )
        tao_price_usd = await get_tao_price_usd()
        return calculate_weekly_costs(
            rows=rows,
            window_start=window_start,
            window_end=window_end,
            week_offset=week_offset,
            is_current_window=is_current_window,
            tao_price_usd=tao_price_usd,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error calculating tournament GPU costs: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to calculate tournament GPU costs")


def factory_router() -> APIRouter:
    router = APIRouter(tags=["Tournament Analytics"], dependencies=[Depends(get_api_key)])
    router.add_api_route(GET_LATEST_TOURNAMENTS_DETAILS_ENDPOINT, get_latest_tournaments_details, methods=["GET"])
    router.add_api_route(GET_TOURNAMENT_DETAILS_ENDPOINT, get_tournament_details, methods=["GET"])
    router.add_api_route(GET_TOURNAMENT_COSTS_ENDPOINT, get_tournament_costs, methods=["GET"])
    router.add_api_route(GET_NEXT_TOURNAMENT_DATES_ENDPOINT, get_next_tournament_dates, methods=["GET"])
    router.add_api_route(GET_ACTIVE_TOURNAMENTS_ENDPOINT, get_active_tournaments, methods=["GET"])
    router.add_api_route(GET_TOURNAMENT_HISTORY_ENDPOINT, get_tournament_history, methods=["GET"])
    return router
