import json
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from uuid import UUID

from pydantic import ValidationError

import validator.db.constants as cst
from core.constants.network import NETUID
from core.logging import get_logger
from core.models.pvp_models import PvPEnvironmentResult
from core.models.pvp_models import PvPIndividualScoreDbRow
from core.models.pvp_models import PvPPairDbRow
from core.models.pvp_models import PvPPairResult
from core.models.task_models import QUANT_TASK_TYPES
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from core.models.trainer_contract_models import GPUInfo
from core.models.trainer_contract_models import GPUInterconnect
from validator.db.database import PSQLDB
from validator.db.sql import gpu_costs
from validator.db.sql import tasks as task_sql
from validator.db.sql.submissions_and_scoring import get_all_scores_and_losses_for_task
from validator.db.sql.submissions_and_scoring import get_task_winners
from validator.tasks.details import normalise_float
from validator.tournament import constants as t_cst
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import BossRankComparison
from validator.tournament.models import GroupRound
from validator.tournament.models import HotkeyTaskParticipation
from validator.tournament.models import PendingDecoderRelease
from validator.tournament.models import RoundType
from validator.tournament.models import TaskTrainingAssignment
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentGroupData
from validator.tournament.models import TournamentPairData
from validator.tournament.models import TournamentParticipant
from validator.tournament.models import TournamentResults
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentRoundResult
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TournamentTask
from validator.tournament.models import TournamentTaskScore
from validator.tournament.models import TournamentTaskTraining
from validator.tournament.models import TournamentType
from validator.tournament.models import TrainerInfo
from validator.tournament.models import TrainingRepoInfo
from validator.tournament.models import TrainingRowAge
from validator.tournament.models import TrainingStatus


logger = get_logger(__name__)


def _row_count(command_tag: str) -> int:
    try:
        return int(command_tag.split()[-1])
    except (IndexError, ValueError):
        return 0


def _parse_requested_datasets(raw_value: object) -> list[str] | None:
    """Parse requested_datasets from JSONB columns with strict type expectations."""
    if raw_value is None:
        return None

    if isinstance(raw_value, str):
        raw_value = json.loads(raw_value)

    if not isinstance(raw_value, list):
        raise TypeError(
            f"Expected {cst.REQUESTED_DATASETS} to be list or None, got {type(raw_value).__name__}"
        )

    if not all(isinstance(dataset, str) for dataset in raw_value):
        raise TypeError(f"Expected {cst.REQUESTED_DATASETS} to contain only strings")

    return raw_value


def is_champion_winner(winner_hotkey: str | None, base_winner_hotkey: str | None, champion_hotkey: str) -> bool:
    """
    Check if champion_hotkey won the tournament.

    Handles the case where the defending champion defends successfully
    (winner_hotkey == EMISSION_BURN_HOTKEY but base_winner_hotkey == champion_hotkey).

    Args:
        winner_hotkey: The tournament's winner_hotkey field
        base_winner_hotkey: The tournament's base_winner_hotkey field
        champion_hotkey: The hotkey to check

    Returns:
        True if champion_hotkey won the tournament
    """
    from validator.scoring.constants import EMISSION_BURN_HOTKEY

    if not winner_hotkey:
        return False

    return winner_hotkey == champion_hotkey or (winner_hotkey == EMISSION_BURN_HOTKEY and base_winner_hotkey == champion_hotkey)


async def create_tournament(tournament: TournamentData, psql_db: PSQLDB) -> str:
    async with await psql_db.connection() as connection:
        query = f"""
            INSERT INTO {cst.TOURNAMENTS_TABLE}
            ({cst.TOURNAMENT_ID}, {cst.TOURNAMENT_TYPE}, {cst.TOURNAMENT_STATUS},
             {cst.BASE_WINNER_HOTKEY}, {cst.WINNER_HOTKEY}, {cst.CREATED_AT}, {cst.UPDATED_AT})
            VALUES ($1, $2, $3, $4, $5, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            RETURNING {cst.TOURNAMENT_ID}
        """
        result = await connection.fetchrow(
            query,
            tournament.tournament_id,
            tournament.tournament_type,
            tournament.status,
            tournament.base_winner_hotkey,
            tournament.winner_hotkey,
        )
        logger.info(f"Created tournament: {tournament.tournament_id}")
        return result[cst.TOURNAMENT_ID]


async def insert_tournament_round(round_data: TournamentRoundData, psql_db: PSQLDB) -> str:
    async with await psql_db.connection() as connection:
        query = f"""
            INSERT INTO {cst.TOURNAMENT_ROUNDS_TABLE}
            ({cst.ROUND_ID}, {cst.TOURNAMENT_ID}, {cst.ROUND_NUMBER}, {cst.ROUND_TYPE},
             {cst.IS_FINAL_ROUND}, {cst.ROUND_STATUS}, {cst.CREATED_AT})
            VALUES ($1, $2, $3, $4, $5, $6, CURRENT_TIMESTAMP)
            RETURNING {cst.ROUND_ID}
        """
        result = await connection.fetchrow(
            query,
            round_data.round_id,
            round_data.tournament_id,
            round_data.round_number,
            round_data.round_type,
            round_data.is_final_round,
            round_data.status,
        )
        logger.info(f"Created tournament round: {round_data.round_id}")
        return result[cst.ROUND_ID]


async def insert_tournament_groups_with_members(round_id: str, round_structure: GroupRound, psql_db: PSQLDB) -> list[str]:
    group_ids = []
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            for i, group in enumerate(round_structure.groups):
                group_id = f"{round_id}_group_{i + 1:03d}"

                group_query = f"""
                    INSERT INTO {cst.TOURNAMENT_GROUPS_TABLE}
                    ({cst.GROUP_ID}, {cst.ROUND_ID}, {cst.CREATED_AT})
                    VALUES ($1, $2, CURRENT_TIMESTAMP)
                    RETURNING {cst.GROUP_ID}
                """
                await connection.execute(group_query, group_id, round_id)

                member_query = f"""
                    INSERT INTO {cst.TOURNAMENT_GROUP_MEMBERS_TABLE}
                    ({cst.GROUP_ID}, {cst.HOTKEY}, {cst.CREATED_AT})
                    VALUES ($1, $2, CURRENT_TIMESTAMP)
                """
                for hotkey in group.member_ids:
                    await connection.execute(member_query, group_id, hotkey)

                group_ids.append(group_id)

            logger.info(f"Created {len(group_ids)} groups for round {round_id}")
    return group_ids


async def insert_tournament_pairs(round_id: str, hotkey_pairs: list[tuple[str, str]], psql_db: PSQLDB) -> list[str]:
    pair_ids = []
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            query = f"""
                INSERT INTO {cst.TOURNAMENT_PAIRS_TABLE}
                ({cst.PAIR_ID}, {cst.ROUND_ID}, {cst.HOTKEY1}, {cst.HOTKEY2}, {cst.CREATED_AT})
                VALUES ($1, $2, $3, $4, CURRENT_TIMESTAMP)
                RETURNING {cst.PAIR_ID}
            """
            for i, (hotkey1, hotkey2) in enumerate(hotkey_pairs):
                pair_id = f"{round_id}_pair_{i + 1:03d}"
                await connection.execute(query, pair_id, round_id, hotkey1, hotkey2)
                pair_ids.append(pair_id)

            logger.info(f"Created {len(pair_ids)} pairs for round {round_id}")
    return pair_ids


async def add_tournament_participants(participants: list[TournamentParticipant], psql_db: PSQLDB):
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            query = f"""
                INSERT INTO {cst.TOURNAMENT_PARTICIPANTS_TABLE}
                ({cst.TOURNAMENT_ID}, {cst.HOTKEY}, {cst.TRAINING_REPO}, {cst.TRAINING_COMMIT_HASH},
                 {cst.REQUESTED_DATASETS}, {cst.DECODER_OBJECT_NAME}, {cst.DECODER_XZ_BYTES}, {cst.DECODER_SHA256},
                 {cst.DECODER_TAR_SHA256}, {cst.DECODER_TREE_SHA}, {cst.DECODER_XZ_VERSION}, {cst.CREATED_AT})
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, CURRENT_TIMESTAMP)
                ON CONFLICT ({cst.TOURNAMENT_ID}, {cst.HOTKEY}) DO NOTHING
            """
            for participant in participants:
                await connection.execute(
                    query,
                    participant.tournament_id,
                    participant.hotkey,
                    participant.training_repo,
                    participant.training_commit_hash,
                    json.dumps(participant.requested_datasets) if participant.requested_datasets else None,
                    participant.decoder_object_name,
                    participant.decoder_xz_bytes,
                    participant.decoder_sha256,
                    participant.decoder_tar_sha256,
                    participant.decoder_tree_sha,
                    participant.decoder_xz_version,
                )
            logger.info(f"Added {len(participants)} participants to tournament")


async def set_tournament_participant_decoder_snapshot(participant: TournamentParticipant, psql_db: PSQLDB) -> bool:
    """Persist a decoder snapshot taken after the row was created (add_tournament_participants never updates a row).

    Only fills a row that has no snapshot yet, so a snapshot already stored is never overwritten.
    """
    async with await psql_db.connection() as connection:
        result = await connection.execute(
            f"""
            UPDATE {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            SET {cst.DECODER_OBJECT_NAME} = $3, {cst.DECODER_XZ_BYTES} = $4, {cst.DECODER_SHA256} = $5,
                {cst.DECODER_TAR_SHA256} = $6, {cst.DECODER_TREE_SHA} = $7, {cst.DECODER_XZ_VERSION} = $8
            WHERE {cst.TOURNAMENT_ID} = $1 AND {cst.HOTKEY} = $2 AND {cst.DECODER_OBJECT_NAME} IS NULL
            """,
            participant.tournament_id,
            participant.hotkey,
            participant.decoder_object_name,
            participant.decoder_xz_bytes,
            participant.decoder_sha256,
            participant.decoder_tar_sha256,
            participant.decoder_tree_sha,
            participant.decoder_xz_version,
        )
    return result == "UPDATE 1"


class _InsufficientTournamentBalance(Exception):
    pass


async def enroll_tournament_participant_with_fee(
    participant: TournamentParticipant,
    coldkey: str,
    fee_amount_rao: int,
    psql_db: PSQLDB,
) -> bool:
    """Atomically enroll a participant and charge their tournament fee.

    The participant primary key is the idempotency guard. If a restart retries
    the same tournament/hotkey, the existing row prevents another deduction.

    Only one entry is allowed per coldkey: if this coldkey already paid a
    participation fee for the tournament (via another hotkey), enrollment is refused.
    """
    try:
        async with await psql_db.connection() as connection:
            async with connection.transaction():
                await connection.fetchrow(
                    """
                    SELECT coldkey
                    FROM coldkey_balances
                    WHERE coldkey = $1
                    FOR UPDATE
                    """,
                    coldkey,
                )

                existing_fee = await connection.fetchval(
                    """
                    SELECT 1
                    FROM balance_events
                    WHERE tournament_id = $1
                      AND coldkey = $2
                      AND event_type = 'participation_fee'
                    LIMIT 1
                    """,
                    participant.tournament_id,
                    coldkey,
                )
                if existing_fee is not None:
                    already_enrolled = await connection.fetchval(
                        f"""
                        SELECT 1
                        FROM {cst.TOURNAMENT_PARTICIPANTS_TABLE}
                        WHERE {cst.TOURNAMENT_ID} = $1 AND {cst.HOTKEY} = $2
                        """,
                        participant.tournament_id,
                        participant.hotkey,
                    )
                    if already_enrolled is not None:
                        logger.info(
                            f"Participant {participant.hotkey} is already enrolled in "
                            f"tournament {participant.tournament_id}; skipping fee"
                        )
                        return True
                    logger.warning(
                        f"Rejecting {participant.hotkey}: coldkey {coldkey[:12]}… already "
                        f"has a tournament entry in {participant.tournament_id}"
                    )
                    return False

                inserted = await connection.fetchrow(
                    f"""
                    INSERT INTO {cst.TOURNAMENT_PARTICIPANTS_TABLE}
                    ({cst.TOURNAMENT_ID}, {cst.HOTKEY}, {cst.TRAINING_REPO},
                     {cst.TRAINING_COMMIT_HASH}, {cst.GITHUB_TOKEN},
                     {cst.REQUESTED_DATASETS}, {cst.DECODER_OBJECT_NAME}, {cst.DECODER_XZ_BYTES},
                     {cst.DECODER_SHA256}, {cst.DECODER_TAR_SHA256}, {cst.DECODER_TREE_SHA},
                     {cst.DECODER_XZ_VERSION}, {cst.CREATED_AT})
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, CURRENT_TIMESTAMP)
                    ON CONFLICT ({cst.TOURNAMENT_ID}, {cst.HOTKEY}) DO NOTHING
                    RETURNING {cst.HOTKEY}
                    """,
                    participant.tournament_id,
                    participant.hotkey,
                    participant.training_repo,
                    participant.training_commit_hash,
                    participant.github_token,
                    json.dumps(participant.requested_datasets) if participant.requested_datasets else None,
                    participant.decoder_object_name,
                    participant.decoder_xz_bytes,
                    participant.decoder_sha256,
                    participant.decoder_tar_sha256,
                    participant.decoder_tree_sha,
                    participant.decoder_xz_version,
                )

                if inserted is None:
                    logger.info(
                        f"Participant {participant.hotkey} is already enrolled in "
                        f"tournament {participant.tournament_id}; skipping fee"
                    )
                    return True

                debit_result = await connection.execute(
                    """
                    UPDATE coldkey_balances
                    SET balance_rao = balance_rao - $2,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE coldkey = $1
                      AND balance_rao >= $2
                    """,
                    coldkey,
                    fee_amount_rao,
                )
                if debit_result != "UPDATE 1":
                    raise _InsufficientTournamentBalance

                await connection.execute(
                    """
                    INSERT INTO balance_events
                    (tournament_id, coldkey, event_type, amount_rao, description)
                    VALUES ($1, $2, 'participation_fee', $3, $4)
                    """,
                    participant.tournament_id,
                    coldkey,
                    -fee_amount_rao,
                    f"Tournament participation fee for {participant.tournament_id}",
                )

        logger.info(
            f"Enrolled {participant.hotkey} and deducted {fee_amount_rao:,} RAO "
            f"for tournament {participant.tournament_id}"
        )
        return True
    except _InsufficientTournamentBalance:
        logger.warning(
            f"Insufficient balance for {coldkey} to pay {fee_amount_rao:,} RAO "
            f"for participant {participant.hotkey}"
        )
        return False
    except Exception as e:
        logger.error(
            f"Failed to enroll {participant.hotkey} in tournament "
            f"{participant.tournament_id}: {e}"
        )
        return False


async def add_tournament_tasks(tasks: list[TournamentTask], psql_db: PSQLDB):
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            query = f"""
                INSERT INTO {cst.TOURNAMENT_TASKS_TABLE}
                ({cst.TOURNAMENT_ID}, {cst.ROUND_ID}, {cst.TASK_ID}, {cst.GROUP_ID}, {cst.PAIR_ID}, {cst.CREATED_AT})
                VALUES ($1, $2, $3, $4, $5, CURRENT_TIMESTAMP)
            """
            for task in tasks:
                await connection.execute(query, task.tournament_id, task.round_id, task.task_id, task.group_id, task.pair_id)
            logger.info(f"Added {len(tasks)} tasks to tournament")


async def get_tournament(tournament_id: str, psql_db: PSQLDB) -> TournamentData | None:
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.TOURNAMENT_TYPE}, {cst.TOURNAMENT_STATUS},
                   {cst.BASE_WINNER_HOTKEY}, {cst.WINNER_HOTKEY}, {cst.CODE_REVIEW},
                   {cst.DIFF_REPORT}, {cst.WINNER_MODEL_REPO}, {cst.WINNER_MODEL_BASE}, {cst.CREATED_AT}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_ID} = $1
        """
        result = await connection.fetchrow(query, tournament_id)
        if result:
            return TournamentData(
                tournament_id=result[cst.TOURNAMENT_ID],
                tournament_type=result[cst.TOURNAMENT_TYPE],
                status=result[cst.TOURNAMENT_STATUS],
                base_winner_hotkey=result[cst.BASE_WINNER_HOTKEY],
                winner_hotkey=result[cst.WINNER_HOTKEY],
                code_review=result[cst.CODE_REVIEW],
                diff_report=result[cst.DIFF_REPORT],
                created_at=result[cst.CREATED_AT],
                winner_model_repo=result[cst.WINNER_MODEL_REPO],
                winner_model_base=result[cst.WINNER_MODEL_BASE],
            )
        return None


async def get_tournament_where_champion_first_won(
    psql_db: PSQLDB, tournament_type: TournamentType, champion_hotkey: str
) -> TournamentData | None:
    """
    Get the LATEST tournament where the champion's actual hotkey was in the winner_hotkey field.
    This finds when they actually won (not defended with a burn placeholder).
    """
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.TOURNAMENT_TYPE}, {cst.TOURNAMENT_STATUS},
                   {cst.BASE_WINNER_HOTKEY}, {cst.WINNER_HOTKEY},
                   {cst.DIFF_REPORT}, {cst.UPDATED_AT}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_TYPE} = $1
              AND {cst.TOURNAMENT_STATUS} = 'completed'
              AND {cst.WINNER_HOTKEY} = $2
            ORDER BY {cst.CREATED_AT} DESC
            LIMIT 1
        """
        result = await connection.fetchrow(query, tournament_type.value, champion_hotkey)
        if result:
            return TournamentData(
                tournament_id=result[cst.TOURNAMENT_ID],
                tournament_type=result[cst.TOURNAMENT_TYPE],
                status=result[cst.TOURNAMENT_STATUS],
                base_winner_hotkey=result[cst.BASE_WINNER_HOTKEY],
                winner_hotkey=result[cst.WINNER_HOTKEY],
                diff_report=result[cst.DIFF_REPORT],
                updated_at=result[cst.UPDATED_AT],
            )
        return None


async def get_last_tournament_before_current_champion(
    psql_db: PSQLDB, tournament_type: TournamentType, current_champion_hotkey: str
) -> TournamentData | None:
    """
    Get the last tournament completed before the current champion started their reign.
    This represents the previous champion's final tournament.

    Returns None if:
    - Current champion never won
    - No tournament exists before current champion's first win
    """
    first_win_tournament = await get_tournament_where_champion_first_won(psql_db, tournament_type, current_champion_hotkey)

    if not first_win_tournament or not first_win_tournament.updated_at:
        return None

    # Get the tournament completed immediately before the current champion's first win
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.TOURNAMENT_TYPE}, {cst.TOURNAMENT_STATUS},
                   {cst.BASE_WINNER_HOTKEY}, {cst.WINNER_HOTKEY},
                   {cst.DIFF_REPORT}, {cst.UPDATED_AT}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_TYPE} = $1
              AND {cst.TOURNAMENT_STATUS} = 'completed'
              AND {cst.UPDATED_AT} < $2
            ORDER BY {cst.UPDATED_AT} DESC
            LIMIT 1
        """
        result = await connection.fetchrow(query, tournament_type.value, first_win_tournament.updated_at)

        if result:
            return TournamentData(
                tournament_id=result[cst.TOURNAMENT_ID],
                tournament_type=result[cst.TOURNAMENT_TYPE],
                status=result[cst.TOURNAMENT_STATUS],
                base_winner_hotkey=result[cst.BASE_WINNER_HOTKEY],
                winner_hotkey=result[cst.WINNER_HOTKEY],
                diff_report=result[cst.DIFF_REPORT],
                updated_at=result[cst.UPDATED_AT],
            )
        else:
            return None


async def get_latest_completed_tournament(
    psql_db: PSQLDB, tournament_type: TournamentType, exclude_tournament_id: str | None = None
) -> TournamentData | None:
    async with await psql_db.connection() as connection:
        exclude_clause = f"AND {cst.TOURNAMENT_ID} != $2" if exclude_tournament_id else ""
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.TOURNAMENT_TYPE}, {cst.TOURNAMENT_STATUS},
                   {cst.BASE_WINNER_HOTKEY}, {cst.WINNER_HOTKEY},
                   {cst.DIFF_REPORT}, {cst.UPDATED_AT}, {cst.CREATED_AT}, {cst.WINNER_MODEL_REPO}, {cst.WINNER_MODEL_BASE}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_TYPE} = $1 AND {cst.TOURNAMENT_STATUS} = 'completed'
            {exclude_clause}
            ORDER BY {cst.CREATED_AT} DESC
            LIMIT 1
        """
        params = [tournament_type.value]
        if exclude_tournament_id:
            params.append(exclude_tournament_id)

        result = await connection.fetchrow(query, *params)
        if result:
            return TournamentData(
                tournament_id=result[cst.TOURNAMENT_ID],
                tournament_type=result[cst.TOURNAMENT_TYPE],
                status=result[cst.TOURNAMENT_STATUS],
                base_winner_hotkey=result[cst.BASE_WINNER_HOTKEY],
                winner_hotkey=result[cst.WINNER_HOTKEY],
                diff_report=result[cst.DIFF_REPORT],
                updated_at=result[cst.UPDATED_AT],
                created_at=result[cst.CREATED_AT],
                winner_model_repo=result[cst.WINNER_MODEL_REPO],
                winner_model_base=result[cst.WINNER_MODEL_BASE],
            )
        return None


async def get_tournament_rounds(tournament_id: str, psql_db: PSQLDB) -> list[TournamentRoundData]:
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.ROUND_ID}, {cst.TOURNAMENT_ID}, {cst.ROUND_NUMBER}, {cst.ROUND_TYPE},
                   {cst.IS_FINAL_ROUND}, {cst.ROUND_STATUS}
            FROM {cst.TOURNAMENT_ROUNDS_TABLE}
            WHERE {cst.TOURNAMENT_ID} = $1
            ORDER BY {cst.ROUND_NUMBER} ASC
        """
        results = await connection.fetch(query, tournament_id)
        return [
            TournamentRoundData(
                round_id=row[cst.ROUND_ID],
                tournament_id=row[cst.TOURNAMENT_ID],
                round_number=row[cst.ROUND_NUMBER],
                round_type=row[cst.ROUND_TYPE],
                is_final_round=row[cst.IS_FINAL_ROUND],
                status=row[cst.ROUND_STATUS],
            )
            for row in results
        ]


async def get_round_created_at(round_id: str, psql_db: PSQLDB) -> datetime | None:
    """When a round's row was created; None for an unknown round."""
    async with await psql_db.connection() as connection:
        return await connection.fetchval(
            f"SELECT {cst.CREATED_AT} FROM {cst.TOURNAMENT_ROUNDS_TABLE} WHERE {cst.ROUND_ID} = $1", round_id
        )


async def get_tournament_rounds_with_status(status: str, psql_db: PSQLDB) -> list[TournamentRoundData]:
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.ROUND_ID}, {cst.TOURNAMENT_ID}, {cst.ROUND_NUMBER}, {cst.ROUND_TYPE},
                   {cst.IS_FINAL_ROUND}, {cst.ROUND_STATUS}
            FROM {cst.TOURNAMENT_ROUNDS_TABLE}
            WHERE {cst.ROUND_STATUS} = $1
            ORDER BY {cst.TOURNAMENT_ID}, {cst.ROUND_NUMBER} ASC
        """
        results = await connection.fetch(query, status)
        return [
            TournamentRoundData(
                round_id=row[cst.ROUND_ID],
                tournament_id=row[cst.TOURNAMENT_ID],
                round_number=row[cst.ROUND_NUMBER],
                round_type=row[cst.ROUND_TYPE],
                is_final_round=row[cst.IS_FINAL_ROUND],
                status=row[cst.ROUND_STATUS],
            )
            for row in results
        ]


async def get_final_round_id(tournament_id: str, psql_db: PSQLDB) -> str | None:
    """Get the final round ID for a tournament."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.ROUND_ID}
            FROM {cst.TOURNAMENT_ROUNDS_TABLE}
            WHERE {cst.TOURNAMENT_ID} = $1 AND {cst.IS_FINAL_ROUND} = true
            LIMIT 1
        """
        result = await connection.fetchrow(query, tournament_id)
        return result[cst.ROUND_ID] if result else None


async def get_tournament_tasks(round_id: str, psql_db: PSQLDB) -> list[TournamentTask]:
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.ROUND_ID}, {cst.TASK_ID}, {cst.GROUP_ID}, {cst.PAIR_ID}
            FROM {cst.TOURNAMENT_TASKS_TABLE}
            WHERE {cst.ROUND_ID} = $1
            ORDER BY {cst.CREATED_AT}, {cst.TASK_ID}
        """
        results = await connection.fetch(query, round_id)
        return [
            TournamentTask(
                tournament_id=row[cst.TOURNAMENT_ID],
                round_id=row[cst.ROUND_ID],
                task_id=row[cst.TASK_ID],
                group_id=row[cst.GROUP_ID],
                pair_id=row[cst.PAIR_ID],
            )
            for row in results
        ]


async def is_planned_image_tournament(tournament_id: str, psql_db: PSQLDB) -> bool:
    """Whether a tournament is an image tournament of the round plan (one task per round, in one group): its round 1 does
    not exist yet, or is a group round holding fewer than SMALL_TOURNAMENT_GROUP_TASKS tasks (one, or two while a failed
    task and its replacement are both registered). An image tournament whose round 1 is a knockout round or holds the
    three tasks of the multi-match round 1 is not planned."""
    tournament = await get_tournament(tournament_id, psql_db)
    if tournament is None or tournament.tournament_type != TournamentType.IMAGE:
        return False
    first_round = next((r for r in await get_tournament_rounds(tournament_id, psql_db) if r.round_number == 1), None)
    if first_round is None:
        return True
    if first_round.round_type != RoundType.GROUP:
        return False
    return len(await get_tournament_tasks(first_round.round_id, psql_db)) < t_cst.SMALL_TOURNAMENT_GROUP_TASKS


async def get_tournament_task_ids_of_type(
    tournament_id: str, task_type: TaskType, psql_db: PSQLDB, final_round_only: bool = False
) -> list[str]:
    """Task ids of one task type in a tournament, oldest first; final_round_only keeps just the boss round's."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT tt.{cst.TASK_ID}
            FROM {cst.TOURNAMENT_TASKS_TABLE} tt
            JOIN {cst.TASKS_TABLE} t ON t.{cst.TASK_ID} = tt.{cst.TASK_ID}
            JOIN {cst.TOURNAMENT_ROUNDS_TABLE} tr ON tr.{cst.ROUND_ID} = tt.{cst.ROUND_ID}
            WHERE tt.{cst.TOURNAMENT_ID} = $1 AND t.{cst.TASK_TYPE} = $2
              AND ($3 = false OR tr.{cst.IS_FINAL_ROUND} = true)
            ORDER BY tt.{cst.CREATED_AT}, tt.{cst.TASK_ID}
        """
        rows = await connection.fetch(query, tournament_id, task_type.value, final_round_only)
        return [str(row[cst.TASK_ID]) for row in rows]


async def get_tournament_pairs(round_id: str, psql_db: PSQLDB) -> list[TournamentPairData]:
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.PAIR_ID}, {cst.ROUND_ID}, {cst.HOTKEY1}, {cst.HOTKEY2}
            FROM {cst.TOURNAMENT_PAIRS_TABLE}
            WHERE {cst.ROUND_ID} = $1
        """
        results = await connection.fetch(query, round_id)
        return [
            TournamentPairData(
                pair_id=row[cst.PAIR_ID],
                round_id=row[cst.ROUND_ID],
                hotkey1=row[cst.HOTKEY1],
                hotkey2=row[cst.HOTKEY2],
            )
            for row in results
        ]


async def get_tournament_groups(round_id: str, psql_db: PSQLDB) -> list[TournamentGroupData]:
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.GROUP_ID}, {cst.ROUND_ID}
            FROM {cst.TOURNAMENT_GROUPS_TABLE}
            WHERE {cst.ROUND_ID} = $1
        """
        results = await connection.fetch(query, round_id)
        return [TournamentGroupData(group_id=row[cst.GROUP_ID], round_id=row[cst.ROUND_ID]) for row in results]


async def get_tournament_group_members(group_id: str, psql_db: PSQLDB) -> list[TournamentParticipant]:
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.GROUP_ID}, {cst.HOTKEY}
            FROM {cst.TOURNAMENT_GROUP_MEMBERS_TABLE}
            WHERE {cst.GROUP_ID} = $1
        """
        results = await connection.fetch(query, group_id)
        # TODO: join with full participant table
        return [
            TournamentParticipant(
                tournament_id="",
                hotkey=row[cst.HOTKEY],
            )
            for row in results
        ]


async def update_round_status(round_id: str, status: str, psql_db: PSQLDB):
    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENT_ROUNDS_TABLE}
            SET {cst.ROUND_STATUS} = $2
            WHERE {cst.ROUND_ID} = $1
        """
        await connection.execute(query, round_id, status)
        logger.info(f"Updated round {round_id} status to {status}")


async def update_tournament_status(tournament_id: str, status: str, psql_db: PSQLDB):
    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENTS_TABLE}
            SET {cst.TOURNAMENT_STATUS} = $2, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TOURNAMENT_ID} = $1
        """
        await connection.execute(query, tournament_id, status)
        logger.info(f"Updated tournament {tournament_id} status to {status}")


async def activate_pending_tournament(tournament_id: str, psql_db: PSQLDB) -> bool:
    """Activate once, returning whether this call performed the transition."""
    async with await psql_db.connection() as connection:
        result = await connection.fetchrow(
            f"""
            UPDATE {cst.TOURNAMENTS_TABLE}
            SET {cst.TOURNAMENT_STATUS} = $2, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TOURNAMENT_ID} = $1
              AND {cst.TOURNAMENT_STATUS} = $3
            RETURNING {cst.TOURNAMENT_ID}
            """,
            tournament_id,
            TournamentStatus.ACTIVE,
            TournamentStatus.PENDING,
        )
    if result:
        logger.info(f"Activated pending tournament {tournament_id}")
        return True
    return False


async def update_tournament_winner_hotkey(tournament_id: str, winner_hotkey: str, psql_db: PSQLDB):
    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENTS_TABLE}
            SET {cst.WINNER_HOTKEY} = $2, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TOURNAMENT_ID} = $1
        """
        await connection.execute(query, tournament_id, winner_hotkey)
        logger.info(f"Updated tournament {tournament_id} winner hotkey to {winner_hotkey}")


async def update_participant_code_review(tournament_id: str, hotkey: str, status: str, psql_db: PSQLDB) -> None:
    async with await psql_db.connection() as connection:
        result = await connection.execute(
            f"""
            UPDATE {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            SET {cst.CODE_REVIEW} = $3
            WHERE {cst.TOURNAMENT_ID} = $1 AND {cst.HOTKEY} = $2
            """,
            tournament_id,
            hotkey,
            status,
        )
    if result != "UPDATE 1":
        raise RuntimeError(
            f"Failed to persist code_review={status} for participant {hotkey} in tournament {tournament_id}"
        )


async def update_tournament_code_review(tournament_id: str, status: str, psql_db: PSQLDB) -> None:
    async with await psql_db.connection() as connection:
        result = await connection.execute(
            f"""
            UPDATE {cst.TOURNAMENTS_TABLE}
            SET {cst.CODE_REVIEW} = $2, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TOURNAMENT_ID} = $1
            """,
            tournament_id,
            status,
        )
    if result != "UPDATE 1":
        raise RuntimeError(f"Failed to persist code_review={status} for tournament {tournament_id}")


async def update_tournament_placements(
    tournament_id: str,
    winner_hotkey: str,
    second_place_hotkey: str | None,
    third_place_hotkey: str | None,
    psql_db: PSQLDB,
) -> None:
    """Persist official top-three positions without rewriting match history."""
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            await connection.execute(
                f"""
                UPDATE {cst.TOURNAMENTS_TABLE}
                SET {cst.WINNER_HOTKEY} = $2, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
                WHERE {cst.TOURNAMENT_ID} = $1
                """,
                tournament_id,
                winner_hotkey,
            )
            await connection.execute(
                f"""
                UPDATE {cst.TOURNAMENT_PARTICIPANTS_TABLE}
                SET {cst.FINAL_POSITION} = CASE
                    WHEN {cst.HOTKEY} = $2 THEN 1
                    WHEN {cst.HOTKEY} = $3 THEN 2
                    WHEN {cst.HOTKEY} = $4 THEN 3
                    ELSE NULL
                END
                WHERE {cst.TOURNAMENT_ID} = $1
                """,
                tournament_id,
                winner_hotkey,
                second_place_hotkey,
                third_place_hotkey,
            )
    logger.info(
        f"Updated tournament {tournament_id} placements: "
        f"winner={winner_hotkey}, second={second_place_hotkey}, third={third_place_hotkey}"
    )


async def store_boss_rank_comparisons(tournament_id: str, comparisons: list[BossRankComparison], psql_db: PSQLDB) -> None:
    """Replace the tournament's boss rank comparisons with these (one row per contender)."""
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            await connection.execute(
                f"DELETE FROM {cst.TOURNAMENT_BOSS_RANK_COMPARISONS_TABLE} WHERE {cst.TOURNAMENT_ID} = $1", tournament_id
            )
            for comparison in comparisons:
                await connection.execute(
                    f"""
                    INSERT INTO {cst.TOURNAMENT_BOSS_RANK_COMPARISONS_TABLE}
                        ({cst.TOURNAMENT_ID}, {cst.HOTKEY}, {cst.FINAL_POSITION}, {cst.CONTENDER_AVERAGE_RANK},
                         {cst.BOSS_AVERAGE_RANK}, {cst.COMPARED_ROUND_NUMBERS}, {cst.SHARE_TO_BOSS})
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    """,
                    tournament_id,
                    comparison.hotkey,
                    comparison.final_position,
                    comparison.contender_average_rank,
                    comparison.boss_average_rank,
                    comparison.compared_round_numbers,
                    comparison.share_to_boss,
                )
    logger.info(f"Stored {len(comparisons)} boss rank comparison(s) for tournament {tournament_id}")


async def get_boss_rank_comparisons(tournament_id: str, psql_db: PSQLDB) -> list[BossRankComparison]:
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(
            f"""
            SELECT {cst.HOTKEY}, {cst.FINAL_POSITION}, {cst.CONTENDER_AVERAGE_RANK}, {cst.BOSS_AVERAGE_RANK},
                   {cst.COMPARED_ROUND_NUMBERS}, {cst.SHARE_TO_BOSS}
            FROM {cst.TOURNAMENT_BOSS_RANK_COMPARISONS_TABLE}
            WHERE {cst.TOURNAMENT_ID} = $1
            ORDER BY {cst.FINAL_POSITION}
            """,
            tournament_id,
        )
    return [
        BossRankComparison(
            hotkey=row[cst.HOTKEY],
            final_position=row[cst.FINAL_POSITION],
            contender_average_rank=row[cst.CONTENDER_AVERAGE_RANK],
            boss_average_rank=row[cst.BOSS_AVERAGE_RANK],
            compared_round_numbers=list(row[cst.COMPARED_ROUND_NUMBERS] or []),
            share_to_boss=row[cst.SHARE_TO_BOSS],
        )
        for row in rows
    ]


async def store_boss_head_to_heads(tournament_id: str, records: list[BossHeadToHeadRecord], psql_db: PSQLDB) -> None:
    """Add the tournament's boss head-to-heads (one row per miner and task), with their Affine task flags. A row already
    stored is left as it is."""
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            for record in records:
                await connection.execute(
                    f"""
                    INSERT INTO {cst.TOURNAMENT_BOSS_HEAD_TO_HEADS_TABLE}
                        ({cst.TOURNAMENT_ID}, {cst.HOTKEY}, {cst.FINAL_POSITION}, {cst.TASK_ID}, {cst.ROUND_NUMBER},
                         {cst.HEAD_TO_HEAD_OUTCOME}, {cst.HEAD_TO_HEAD_IS_AFFINE_TASK}, {cst.HEAD_TO_HEAD_AFFINE_TOP_SCORER})
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    ON CONFLICT ({cst.TOURNAMENT_ID}, {cst.HOTKEY}, {cst.TASK_ID}) DO NOTHING
                    """,
                    tournament_id,
                    record.hotkey,
                    record.final_position,
                    record.task_id,
                    record.round_number,
                    record.outcome.value,
                    record.is_affine_task,
                    record.affine_top_scorer,
                )
    logger.info(f"Stored {len(records)} boss head-to-head(s) for tournament {tournament_id}")


async def get_boss_head_to_heads(tournament_id: str, psql_db: PSQLDB) -> list[BossHeadToHeadRecord]:
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(
            f"""
            SELECT {cst.HOTKEY}, {cst.FINAL_POSITION}, {cst.TASK_ID}, {cst.ROUND_NUMBER}, {cst.HEAD_TO_HEAD_OUTCOME},
                   {cst.HEAD_TO_HEAD_IS_AFFINE_TASK}, {cst.HEAD_TO_HEAD_AFFINE_TOP_SCORER}
            FROM {cst.TOURNAMENT_BOSS_HEAD_TO_HEADS_TABLE}
            WHERE {cst.TOURNAMENT_ID} = $1
            ORDER BY {cst.FINAL_POSITION} NULLS LAST, {cst.ROUND_NUMBER}, {cst.TASK_ID}
            """,
            tournament_id,
        )
    return [
        BossHeadToHeadRecord(
            hotkey=row[cst.HOTKEY],
            final_position=row[cst.FINAL_POSITION],
            task_id=row[cst.TASK_ID],
            round_number=row[cst.ROUND_NUMBER],
            outcome=row[cst.HEAD_TO_HEAD_OUTCOME],
            is_affine_task=row[cst.HEAD_TO_HEAD_IS_AFFINE_TASK],
            affine_top_scorer=row[cst.HEAD_TO_HEAD_AFFINE_TOP_SCORER],
        )
        for row in rows
    ]


async def update_tournament_winner_model(
    tournament_id: str, winner_model_repo: str, winner_model_base: str, psql_db: PSQLDB,
) -> None:
    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENTS_TABLE}
            SET {cst.WINNER_MODEL_REPO} = $2, {cst.WINNER_MODEL_BASE} = $3, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TOURNAMENT_ID} = $1
        """
        await connection.execute(query, tournament_id, winner_model_repo, winner_model_base)
        logger.info(f"Updated tournament {tournament_id} winner model: {winner_model_repo} (base: {winner_model_base})")


async def update_tournament_diff_report(tournament_id: str, diff_report: str, psql_db: PSQLDB):
    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENTS_TABLE}
            SET {cst.DIFF_REPORT} = $2, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TOURNAMENT_ID} = $1
        """
        await connection.execute(query, tournament_id, diff_report)
        logger.info(f"Updated tournament {tournament_id} diff report")


async def get_tournaments_with_status(status: TournamentStatus, psql_db: PSQLDB) -> list[TournamentData]:
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.TOURNAMENT_TYPE}, {cst.TOURNAMENT_STATUS},
                   {cst.BASE_WINNER_HOTKEY}, {cst.WINNER_HOTKEY}, {cst.CODE_REVIEW}, {cst.DIFF_REPORT}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_STATUS} = $1
            ORDER BY {cst.CREATED_AT} DESC
        """
        results = await connection.fetch(query, status.value)
        return [
            TournamentData(
                tournament_id=row[cst.TOURNAMENT_ID],
                tournament_type=row[cst.TOURNAMENT_TYPE],
                status=row[cst.TOURNAMENT_STATUS],
                base_winner_hotkey=row[cst.BASE_WINNER_HOTKEY],
                winner_hotkey=row[cst.WINNER_HOTKEY],
                code_review=row[cst.CODE_REVIEW],
                diff_report=row[cst.DIFF_REPORT],
            )
            for row in results
        ]


async def get_completed_tournaments_since(
    tournament_type: TournamentType, since: datetime, psql_db: PSQLDB
) -> list[TournamentData]:
    """Tournaments of a type that completed at or after `since` (updated_at of a completed tournament is its completion
    time), newest created first."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.TOURNAMENT_TYPE}, {cst.TOURNAMENT_STATUS},
                   {cst.BASE_WINNER_HOTKEY}, {cst.WINNER_HOTKEY}, {cst.UPDATED_AT}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_TYPE} = $1
              AND {cst.TOURNAMENT_STATUS} = '{TournamentStatus.COMPLETED.value}'
              AND {cst.UPDATED_AT} >= $2
            ORDER BY {cst.CREATED_AT} DESC
        """
        results = await connection.fetch(query, tournament_type.value, since)
        return [
            TournamentData(
                tournament_id=row[cst.TOURNAMENT_ID],
                tournament_type=row[cst.TOURNAMENT_TYPE],
                status=row[cst.TOURNAMENT_STATUS],
                base_winner_hotkey=row[cst.BASE_WINNER_HOTKEY],
                winner_hotkey=row[cst.WINNER_HOTKEY],
                updated_at=row[cst.UPDATED_AT],
            )
            for row in results
        ]


async def update_tournament_participant_training_repo(
    tournament_id: str,
    hotkey: str,
    training_repo: str,
    training_commit_hash: str,
    github_token: str | None,
    requested_datasets: list[str] | None,
    psql_db: PSQLDB,
):
    """Update training repo info for a tournament participant."""
    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            SET {cst.TRAINING_REPO} = $1, {cst.TRAINING_COMMIT_HASH} = $2,
                {cst.GITHUB_TOKEN} = $3, {cst.REQUESTED_DATASETS} = $4
            WHERE {cst.TOURNAMENT_ID} = $5 AND {cst.HOTKEY} = $6
        """
        await connection.execute(
            query,
            training_repo,
            training_commit_hash,
            github_token,
            json.dumps(requested_datasets) if requested_datasets else None,
            tournament_id,
            hotkey,
        )
        logger.info(f"Updated training repo for participant {hotkey} in tournament {tournament_id}")


async def update_tournament_participant_backup_repo(tournament_id: str, hotkey: str, backup_repo: str, psql_db: PSQLDB):
    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            SET {cst.BACKUP_REPO} = $1
            WHERE {cst.TOURNAMENT_ID} = $2 AND {cst.HOTKEY} = $3
        """
        await connection.execute(query, backup_repo, tournament_id, hotkey)
        logger.info(f"Updated backup repo for participant {hotkey} in tournament {tournament_id}")


async def set_tournament_participant_training_commit(tournament_id: str, hotkey: str, commit_hash: str, psql_db: PSQLDB):
    """Pin a participant's training commit (the boss row, when the HEAD fetch at creation failed)."""
    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            SET {cst.TRAINING_COMMIT_HASH} = $1
            WHERE {cst.TOURNAMENT_ID} = $2 AND {cst.HOTKEY} = $3
        """
        await connection.execute(query, commit_hash, tournament_id, hotkey)
        logger.info(f"Pinned training commit {commit_hash} for participant {hotkey} in tournament {tournament_id}")


async def set_decoder_released(tournament_id: str, hotkey: str, url: str, released_at: datetime, psql_db: PSQLDB):
    """Record the public release of a participant's decoder snapshot (champion handover)."""
    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            SET {cst.DECODER_RELEASED_URL} = $1, {cst.DECODER_RELEASED_AT} = $2
            WHERE {cst.TOURNAMENT_ID} = $3 AND {cst.HOTKEY} = $4
        """
        await connection.execute(query, url, released_at, tournament_id, hotkey)
        logger.info(f"Recorded decoder release for participant {hotkey} in tournament {tournament_id}")


async def _winner_decoders_unreleased(burn_hotkey: str, has_backup_repo: bool, psql_db: PSQLDB) -> list[PendingDecoderRelease]:
    """Text-tournament winners (never the burn hotkey) whose decoder snapshot is not released, split by backup_repo.

    Keyed on winner_hotkey, not on COMPLETED: tournaments stay ACTIVE until a human flips them.
    """
    backup_clause = "IS NOT NULL" if has_backup_repo else "IS NULL"
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT tp.{cst.TOURNAMENT_ID}, tp.{cst.HOTKEY}
            FROM {cst.TOURNAMENT_PARTICIPANTS_TABLE} tp
            JOIN {cst.TOURNAMENTS_TABLE} t
                ON tp.{cst.TOURNAMENT_ID} = t.{cst.TOURNAMENT_ID} AND tp.{cst.HOTKEY} = t.{cst.WINNER_HOTKEY}
            WHERE tp.{cst.HOTKEY} <> $1
              AND t.{cst.TOURNAMENT_TYPE} = $2
              AND tp.{cst.DECODER_OBJECT_NAME} IS NOT NULL
              AND tp.{cst.DECODER_RELEASED_AT} IS NULL
              AND tp.{cst.BACKUP_REPO} {backup_clause}
            ORDER BY tp.{cst.TOURNAMENT_ID}, tp.{cst.HOTKEY}
        """
        rows = await connection.fetch(query, burn_hotkey, TournamentType.QUANT.value)
    return [PendingDecoderRelease(tournament_id=row[cst.TOURNAMENT_ID], hotkey=row[cst.HOTKEY]) for row in rows]


async def get_pending_decoder_releases(burn_hotkey: str, psql_db: PSQLDB) -> list[PendingDecoderRelease]:
    """Winners whose decoder is ready to release: snapshot taken, code pushed, not yet released."""
    return await _winner_decoders_unreleased(burn_hotkey, True, psql_db)


async def get_blocked_decoder_releases(burn_hotkey: str, psql_db: PSQLDB) -> list[PendingDecoderRelease]:
    """Winners with an unreleased decoder snapshot but no backup_repo: the release.json needs the pushed code."""
    return await _winner_decoders_unreleased(burn_hotkey, False, psql_db)


async def get_tournaments_with_pending_decoded_publication(psql_db: PSQLDB) -> list[str]:
    """Decided quant tournaments with a boss-round freeform decoded model not yet on HF."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT DISTINCT t.{cst.TOURNAMENT_ID}
            FROM {cst.TOURNAMENTS_TABLE} t
            JOIN {cst.TOURNAMENT_TASKS_TABLE} tt ON tt.{cst.TOURNAMENT_ID} = t.{cst.TOURNAMENT_ID}
            JOIN {cst.TOURNAMENT_ROUNDS_TABLE} tr ON tr.{cst.ROUND_ID} = tt.{cst.ROUND_ID}
            JOIN {cst.TASKS_TABLE} tk ON tk.{cst.TASK_ID} = tt.{cst.TASK_ID}
            JOIN {cst.TASK_NODES_TABLE} tn ON tn.{cst.TASK_ID} = tt.{cst.TASK_ID}
            WHERE t.{cst.TOURNAMENT_TYPE} = $1
              AND t.{cst.WINNER_HOTKEY} IS NOT NULL
              AND tr.{cst.IS_FINAL_ROUND} = true
              AND tk.{cst.TASK_TYPE} = $2
              AND tn.{cst.NETUID} = $3
              AND tn.{cst.DECODED_FILES} IS NOT NULL
              AND tn.{cst.DECODED_FILES} <> 'null'::jsonb
              AND tn.{cst.DECODED_FILES} <> '[]'::jsonb
              AND tn.{cst.DECODED_HF_REPO} IS NULL
            ORDER BY t.{cst.TOURNAMENT_ID}
        """
        rows = await connection.fetch(query, TournamentType.QUANT.value, TaskType.QUANTFREEFORMTASK.value, NETUID)
    return [row[cst.TOURNAMENT_ID] for row in rows]


async def get_tournament_participant(tournament_id: str, hotkey: str, psql_db: PSQLDB) -> TournamentParticipant | None:
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.HOTKEY}, {cst.ELIMINATED_IN_ROUND_ID},
                   {cst.FINAL_POSITION}, {cst.TRAINING_REPO}, {cst.TRAINING_COMMIT_HASH},
                   {cst.GITHUB_TOKEN}, {cst.BACKUP_REPO}, {cst.REQUESTED_DATASETS}, {cst.CODE_REVIEW},
                   {cst.DECODER_OBJECT_NAME}, {cst.DECODER_XZ_BYTES}, {cst.DECODER_SHA256},
                   {cst.DECODER_TAR_SHA256}, {cst.DECODER_TREE_SHA}, {cst.DECODER_XZ_VERSION},
                   {cst.DECODER_RELEASED_URL}, {cst.DECODER_RELEASED_AT}
            FROM {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            WHERE {cst.TOURNAMENT_ID} = $1 AND {cst.HOTKEY} = $2
        """
        result = await connection.fetchrow(query, tournament_id, hotkey)
        if result:
            return TournamentParticipant(
                tournament_id=result[cst.TOURNAMENT_ID],
                hotkey=result[cst.HOTKEY],
                eliminated_in_round_id=result[cst.ELIMINATED_IN_ROUND_ID],
                final_position=result[cst.FINAL_POSITION],
                training_repo=result[cst.TRAINING_REPO],
                training_commit_hash=result[cst.TRAINING_COMMIT_HASH],
                github_token=result[cst.GITHUB_TOKEN],
                backup_repo=result[cst.BACKUP_REPO],
                requested_datasets=_parse_requested_datasets(result[cst.REQUESTED_DATASETS]),
                code_review=result[cst.CODE_REVIEW],
                decoder_object_name=result[cst.DECODER_OBJECT_NAME],
                decoder_xz_bytes=result[cst.DECODER_XZ_BYTES],
                decoder_sha256=result[cst.DECODER_SHA256],
                decoder_tar_sha256=result[cst.DECODER_TAR_SHA256],
                decoder_tree_sha=result[cst.DECODER_TREE_SHA],
                decoder_xz_version=result[cst.DECODER_XZ_VERSION],
                decoder_released_url=result[cst.DECODER_RELEASED_URL],
                decoder_released_at=result[cst.DECODER_RELEASED_AT],
            )
        return None


async def get_tournament_participants(tournament_id: str, psql_db: PSQLDB) -> list[TournamentParticipant]:
    """Get all participants for a tournament with their training repo information."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.HOTKEY}, {cst.ELIMINATED_IN_ROUND_ID},
                   {cst.FINAL_POSITION}, {cst.TRAINING_REPO}, {cst.TRAINING_COMMIT_HASH},
                   {cst.GITHUB_TOKEN}, {cst.BACKUP_REPO}, {cst.REQUESTED_DATASETS}, {cst.CODE_REVIEW},
                   {cst.DECODER_OBJECT_NAME}, {cst.DECODER_XZ_BYTES}, {cst.DECODER_SHA256},
                   {cst.DECODER_TAR_SHA256}, {cst.DECODER_TREE_SHA}, {cst.DECODER_XZ_VERSION},
                   {cst.DECODER_RELEASED_URL}, {cst.DECODER_RELEASED_AT}
            FROM {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            WHERE {cst.TOURNAMENT_ID} = $1
        """
        results = await connection.fetch(query, tournament_id)
        return [
            TournamentParticipant(
                tournament_id=row[cst.TOURNAMENT_ID],
                hotkey=row[cst.HOTKEY],
                eliminated_in_round_id=row[cst.ELIMINATED_IN_ROUND_ID],
                final_position=row[cst.FINAL_POSITION],
                training_repo=row[cst.TRAINING_REPO],
                training_commit_hash=row[cst.TRAINING_COMMIT_HASH],
                github_token=row[cst.GITHUB_TOKEN],
                backup_repo=row[cst.BACKUP_REPO],
                requested_datasets=_parse_requested_datasets(row[cst.REQUESTED_DATASETS]),
                code_review=row[cst.CODE_REVIEW],
                decoder_object_name=row[cst.DECODER_OBJECT_NAME],
                decoder_xz_bytes=row[cst.DECODER_XZ_BYTES],
                decoder_sha256=row[cst.DECODER_SHA256],
                decoder_tar_sha256=row[cst.DECODER_TAR_SHA256],
                decoder_tree_sha=row[cst.DECODER_TREE_SHA],
                decoder_xz_version=row[cst.DECODER_XZ_VERSION],
                decoder_released_url=row[cst.DECODER_RELEASED_URL],
                decoder_released_at=row[cst.DECODER_RELEASED_AT],
            )
            for row in results
        ]


async def get_recent_completed_tournament_ids(psql_db: PSQLDB, tournament_type: TournamentType, limit: int) -> list[str]:
    """Ids of the last ``limit`` completed tournaments of this type, newest first (emission auto-balancer).

    Pending, active and cancelled tournaments are left out by status."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_TYPE} = $1 AND {cst.TOURNAMENT_STATUS} = 'completed'
            ORDER BY {cst.CREATED_AT} DESC
            LIMIT $2
        """
        results = await connection.fetch(query, tournament_type.value, limit)
        return [row[cst.TOURNAMENT_ID] for row in results]


async def count_round_one_completers(psql_db: PSQLDB, tournament_id: str) -> int:
    """Hotkeys that completed at least one round-1 task of the tournament: training succeeded and the evaluation stored a
    finite test loss. The emission balancer's fallback when the round-1 ranking against the boss cannot be computed."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT COUNT(DISTINCT n.{cst.HOTKEY})
            FROM {cst.TOURNAMENT_ROUNDS_TABLE} r
            JOIN {cst.TOURNAMENT_TASKS_TABLE} tt ON tt.{cst.ROUND_ID} = r.{cst.ROUND_ID}
            JOIN {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE} h
              ON h.{cst.TASK_ID} = tt.{cst.TASK_ID} AND h.{cst.TRAINING_STATUS} = '{TrainingStatus.SUCCESS.value}'
            JOIN {cst.TASK_NODES_TABLE} n
              ON n.{cst.TASK_ID} = h.{cst.TASK_ID} AND n.{cst.HOTKEY} = h.{cst.HOTKEY}
            WHERE r.{cst.TOURNAMENT_ID} = $1 AND r.{cst.ROUND_NUMBER} = 1
              AND n.{cst.TEST_LOSS} IS NOT NULL
              AND n.{cst.TEST_LOSS} NOT IN ('NaN'::float8, 'Infinity'::float8, '-Infinity'::float8)
        """
        return await connection.fetchval(query, tournament_id)


async def add_trainer_gpus(trainer_ip: str, gpu_infos: list[GPUInfo], psql_db: PSQLDB):
    """Add or update GPU information for a trainer"""
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            await gpu_costs.reconcile_trainer_capacity(connection, trainer_ip, gpu_infos)

            # Remove GPUs the trainer no longer reports. Keeping unchanged rows
            # avoids turning every availability refresh into a capacity change.
            delete_query = f"""
                DELETE FROM {cst.TRAINERS_GPUS_TABLE}
                WHERE {cst.TRAINER_IP} = $1
                  AND NOT ({cst.GPU_ID} = ANY($2::int[]))
            """
            await connection.execute(delete_query, trainer_ip, [gpu.gpu_id for gpu in gpu_infos])

            insert_query = f"""
                INSERT INTO {cst.TRAINERS_GPUS_TABLE}
                ({cst.TRAINER_IP}, {cst.GPU_ID}, {cst.GPU_TYPE}, {cst.VRAM_GB}, {cst.USED_UNTIL},
                 {cst.PRODUCT_NAME}, {cst.INTERCONNECT}, {cst.NVLINK}, {cst.NVLINK_PEERS})
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                ON CONFLICT ({cst.TRAINER_IP}, {cst.GPU_ID}) DO UPDATE SET
                    {cst.GPU_TYPE} = EXCLUDED.{cst.GPU_TYPE},
                    {cst.VRAM_GB} = EXCLUDED.{cst.VRAM_GB},
                    {cst.USED_UNTIL} = EXCLUDED.{cst.USED_UNTIL},
                    {cst.PRODUCT_NAME} = EXCLUDED.{cst.PRODUCT_NAME},
                    {cst.INTERCONNECT} = EXCLUDED.{cst.INTERCONNECT},
                    {cst.NVLINK} = EXCLUDED.{cst.NVLINK},
                    {cst.NVLINK_PEERS} = EXCLUDED.{cst.NVLINK_PEERS},
                    {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            """

            for gpu_info in gpu_infos:
                used_until = None
                if not gpu_info.available:
                    used_until = datetime.now(timezone.utc) + timedelta(hours=48)

                await connection.execute(
                    insert_query,
                    trainer_ip,
                    gpu_info.gpu_id,
                    gpu_info.gpu_type,
                    gpu_info.vram_gb,
                    used_until,
                    gpu_info.product_name,
                    gpu_info.interconnect.value if hasattr(gpu_info.interconnect, "value") else gpu_info.interconnect,
                    gpu_info.nvlink,
                    gpu_info.nvlink_peers,
                )

            logger.info(f"Added {len(gpu_infos)} GPUs for trainer {trainer_ip}")


async def remove_trainer(trainer_ip: str, psql_db: PSQLDB):
    """Remove a trainer and all its GPUs from the database"""
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            await gpu_costs.close_trainer_capacity(connection, trainer_ip)
            query = f"""
                DELETE FROM {cst.TRAINERS_GPUS_TABLE}
                WHERE {cst.TRAINER_IP} = $1
            """
            await connection.execute(query, trainer_ip)
        logger.info(f"Removed trainer {trainer_ip} from the database")


async def get_trainers(psql_db: PSQLDB) -> list[TrainerInfo]:
    """Get all trainers and their GPU information from the database"""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TRAINER_IP}, {cst.GPU_ID}, {cst.GPU_TYPE}, {cst.VRAM_GB}, {cst.USED_UNTIL}, {cst.UPDATED_AT},
                   {cst.PRODUCT_NAME}, {cst.INTERCONNECT}, {cst.NVLINK}, {cst.NVLINK_PEERS}
            FROM {cst.TRAINERS_GPUS_TABLE}
            ORDER BY {cst.TRAINER_IP}, {cst.GPU_ID}
        """
        results = await connection.fetch(query)

        # Group by trainer IP
        trainers = {}
        for row in results:
            trainer_ip = row[cst.TRAINER_IP]
            if trainer_ip not in trainers:
                trainers[trainer_ip] = TrainerInfo(trainer_ip=trainer_ip, gpus=[])

            # Determine availability based on used_until
            used_until = row[cst.USED_UNTIL]
            available = used_until is None or used_until < datetime.now(timezone.utc)

            interconnect_raw = row[cst.INTERCONNECT] or GPUInterconnect.UNKNOWN.value
            try:
                interconnect = GPUInterconnect(interconnect_raw)
            except ValueError:
                interconnect = GPUInterconnect.UNKNOWN

            trainers[trainer_ip].gpus.append(
                GPUInfo(
                    gpu_id=row[cst.GPU_ID],
                    gpu_type=row[cst.GPU_TYPE],
                    vram_gb=row[cst.VRAM_GB],
                    available=available,
                    used_until=used_until,
                    updated_at=row[cst.UPDATED_AT],
                    product_name=row[cst.PRODUCT_NAME],
                    interconnect=interconnect,
                    nvlink=bool(row[cst.NVLINK]),
                    nvlink_peers=list(row[cst.NVLINK_PEERS]) if row[cst.NVLINK_PEERS] is not None else None,
                )
            )

        return list(trainers.values())


async def add_tournament_task_hotkey_pairs_for_training(assignments: list[TaskTrainingAssignment], psql_db: PSQLDB):
    """
    Add task-hotkey pairs to the tournament_task_hotkey_trainings table using batch insert.
    Each task-hotkey pair defines a training task that we'll send to a trainer later.

    Args:
        assignments: List of TaskTrainingAssignment objects containing task info, repo details, and priority
        psql_db: Database connection
    """
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            if not assignments:
                logger.info("No task training assignments to insert")
                return

            query = f"""
                INSERT INTO {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE}
                ({cst.TASK_ID}, {cst.HOTKEY}, {cst.CREATED_AT}, {cst.PRIORITY},
                 {cst.TRAINING_REPO}, {cst.TRAINING_COMMIT_HASH}, {cst.GITHUB_TOKEN},
                 {cst.REQUESTED_DATASETS})
                SELECT * FROM unnest(
                    $1::uuid[], $2::text[], $3::timestamptz[], $4::integer[],
                    $5::text[], $6::text[], $7::text[], $8::jsonb[]
                )
                ON CONFLICT ({cst.TASK_ID}, {cst.HOTKEY}) DO NOTHING
            """

            task_ids = [assignment.task_id for assignment in assignments]
            hotkeys = [assignment.hotkey for assignment in assignments]
            timestamps = [assignment.created_at for assignment in assignments]
            priorities = [assignment.priority for assignment in assignments]
            training_repos = [assignment.training_repo for assignment in assignments]
            training_commit_hashes = [assignment.training_commit_hash for assignment in assignments]
            github_tokens = [assignment.github_token for assignment in assignments]
            requested_datasets = [
                json.dumps(assignment.requested_datasets) if assignment.requested_datasets else None
                for assignment in assignments
            ]

            await connection.execute(
                query, task_ids, hotkeys, timestamps, priorities, training_repos, training_commit_hashes, github_tokens,
                requested_datasets
            )

            priority_counts = {}
            for assignment in assignments:
                priority_counts[assignment.priority] = priority_counts.get(assignment.priority, 0) + 1

            logger.info(f"Added {len(assignments)} task training assignments - priorities: {priority_counts}")


_TRAINING_ROW_COLUMNS = (
    cst.TASK_ID,
    cst.HOTKEY,
    cst.TRAINING_STATUS,
    cst.N_TRAINING_ATTEMPTS,
    cst.CREATED_AT,
    cst.UPDATED_AT,
    cst.PRIORITY,
    cst.TRAINING_REPO,
    cst.TRAINING_COMMIT_HASH,
    cst.GITHUB_TOKEN,
    cst.REQUESTED_DATASETS,
    cst.TRAINER_IP,
)


# A task whose entries can still be evaluated: a decode that settles now still matters to it.
_UNFINISHED_TASK_STATUSES = [TaskStatus.TRAINING.value, TaskStatus.PREEVALUATION.value, TaskStatus.EVALUATING.value]


def _training_row_columns(alias: str | None = None) -> str:
    prefix = f"{alias}." if alias else ""
    return ", ".join(f"{prefix}{column}" for column in _TRAINING_ROW_COLUMNS)


async def _load_tasks_skipping_unparsable(task_ids: list, psql_db: PSQLDB, connection) -> list:
    """Batch-load tasks; when a stored task fails validation, load them one by one and skip that task."""
    try:
        return await task_sql.get_tasks_by_ids(task_ids, psql_db, connection)
    except ValidationError as e:
        logger.error(f"A task in a batch of {len(task_ids)} failed validation; loading them one by one: {e}")
    tasks = []
    for task_id in task_ids:
        try:
            tasks.extend(await task_sql.get_tasks_by_ids([task_id], psql_db, connection))
        except ValidationError as e:
            logger.error(f"Skipping task {task_id}: its stored row failed validation: {e}")
    return tasks


async def _trainings_from_rows(results: list, psql_db: PSQLDB, connection) -> list[TournamentTaskTraining]:
    """Training rows joined to their task models, in row order; a row whose task cannot be loaded is dropped."""
    if not results:
        return []

    unique_task_ids = list({row[cst.TASK_ID] for row in results})
    tasks = await _load_tasks_skipping_unparsable(unique_task_ids, psql_db, connection)
    tasks_dict = {task.task_id: task for task in tasks}

    tournament_tasks = []
    missing_tasks = []
    for row in results:
        task = tasks_dict.get(row[cst.TASK_ID])
        if task is None:
            missing_tasks.append(row[cst.TASK_ID])
            continue
        tournament_tasks.append(
            TournamentTaskTraining(
                task=task,
                hotkey=row[cst.HOTKEY],
                training_status=row[cst.TRAINING_STATUS],
                n_training_attempts=row[cst.N_TRAINING_ATTEMPTS],
                created_at=row[cst.CREATED_AT],
                updated_at=row[cst.UPDATED_AT],
                training_repo=row[cst.TRAINING_REPO],
                training_commit_hash=row[cst.TRAINING_COMMIT_HASH],
                github_token=row[cst.GITHUB_TOKEN],
                requested_datasets=_parse_requested_datasets(row[cst.REQUESTED_DATASETS]),
                priority=row[cst.PRIORITY],
                trainer_ip=row[cst.TRAINER_IP],
            )
        )

    if missing_tasks:
        logger.warning(f"Tasks not found in batch load: {missing_tasks}")

    return tournament_tasks


async def get_tournament_training_tasks(psql_db: PSQLDB, status: TrainingStatus) -> list[TournamentTaskTraining]:
    """
    Fetch tournament tasks with specific training status ordered by priority and creation time.
    Priority 1 tasks (regular tournament tasks) are processed before Priority 2 tasks (benchmark tasks).
    A task whose stored row fails validation is logged and skipped.

    Args:
        psql_db: Database connection
        status: Training status to filter by

    Returns:
        List of TournamentTaskTraining objects ordered by priority (1 first) then creation time (newest first)

    A pending row whose task is already SUCCESS is left out: it can never train or be scored (its task was closed before
    anyone started it, by a boss round that stopped early), so it must not count towards any pending queue.
    """
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {_training_row_columns()}
            FROM {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE}
            WHERE {cst.TRAINING_STATUS} = $1
            ORDER BY {cst.PRIORITY} ASC, {cst.CREATED_AT} DESC, {cst.TASK_ID}
        """
        results = await connection.fetch(query, status)
        trainings = await _trainings_from_rows(results, psql_db, connection)
    if status != TrainingStatus.PENDING:
        return trainings
    return [training for training in trainings if training.task.status != TaskStatus.SUCCESS]


async def get_training_rows_for_task(task_id: str, status: TrainingStatus, psql_db: PSQLDB) -> list[TournamentTaskTraining]:
    """One task's training rows in the given status. Only that task is loaded."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {_training_row_columns()}
            FROM {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE}
            WHERE {cst.TASK_ID} = $1 AND {cst.TRAINING_STATUS} = $2
            ORDER BY {cst.HOTKEY}
        """
        results = await connection.fetch(query, task_id, status)
        return await _trainings_from_rows(results, psql_db, connection)


async def get_unsettled_freeform_decode_trainings(psql_db: PSQLDB) -> list[TournamentTaskTraining]:
    """Successful freeform training rows of unfinished tasks whose decode outcome is not persisted yet.

    Mirrors QuantDecodeRow.settled: a task_nodes row with a decoder_sha256 or a quant_failure is settled.
    """
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {_training_row_columns("tr")}
            FROM {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE} tr
            JOIN {cst.TASKS_TABLE} t ON t.{cst.TASK_ID} = tr.{cst.TASK_ID}
            WHERE tr.{cst.TRAINING_STATUS} = $1
              AND t.{cst.TASK_TYPE} = $2
              AND t.{cst.STATUS} = ANY($3)
              AND NOT EXISTS (
                  SELECT 1
                  FROM {cst.TASK_NODES_TABLE} tn
                  WHERE tn.{cst.TASK_ID} = tr.{cst.TASK_ID}
                    AND tn.{cst.HOTKEY} = tr.{cst.HOTKEY}
                    AND tn.{cst.NETUID} = $4
                    AND (tn.{cst.DECODER_SHA256} IS NOT NULL OR tn.{cst.QUANT_FAILURE} IS NOT NULL)
              )
            ORDER BY tr.{cst.TASK_ID}, tr.{cst.HOTKEY}
        """
        results = await connection.fetch(
            query, TrainingStatus.SUCCESS, TaskType.QUANTFREEFORMTASK.value, _UNFINISHED_TASK_STATUSES, NETUID
        )
        return await _trainings_from_rows(results, psql_db, connection)


async def update_tournament_task_training_status(
    task_id: str,
    hotkey: str,
    status: TrainingStatus,
    psql_db: PSQLDB,
    trainer_ip: str | None = None,
    count_attempt: bool | None = None,
    only_from: TrainingStatus | None = None,
    unless_task_closed: bool = False,
) -> bool:
    """Update the training status of a specific task-hotkey pair.

    With ``only_from``, the row is updated only while its status is still that one: a caller that read the row earlier
    never overwrites a change made since (a boss-round task cancelled while it trained, boss_round_cancel). With
    ``unless_task_closed``, it is not updated once its task is SUCCESS (closed or cancelled meanwhile). Returns whether the
    row was updated.

    n_training_attempts increases only when count_attempt is true. The default counts a move to
    TRAINING, which is the dstack path. The trainer orchestrator passes False while a run is still
    in progress and True when that run finishes for a reason other than a GPU fault.
    """
    async with await psql_db.connection() as connection:
        if count_attempt is None:
            count_attempt = status == TrainingStatus.TRAINING
        increment_clause = f", {cst.N_TRAINING_ATTEMPTS} = {cst.N_TRAINING_ATTEMPTS} + 1" if count_attempt else ""
        params = [task_id, hotkey, status]
        trainer_ip_clause = ""
        if trainer_ip:
            params.append(trainer_ip)
            trainer_ip_clause = f", {cst.TRAINER_IP} = ${len(params)}"
        only_from_clause = ""
        if only_from is not None:
            params.append(only_from.value)
            only_from_clause = f" AND {cst.TRAINING_STATUS} = ${len(params)}"

        query = f"""
            UPDATE {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE}
            SET {cst.TRAINING_STATUS} = $3{increment_clause}{trainer_ip_clause}, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TASK_ID} = $1 AND {cst.HOTKEY} = $2{only_from_clause}
        """
        async with connection.transaction():
            if unless_task_closed:
                # A share lock on the task waits for a cancel closing it (task_sql.close_cancelled_task) and then reads
                # its committed status, so a run is never marked on a task closed meanwhile.
                open_task = await connection.fetchval(
                    f"""
                    SELECT 1 FROM {cst.TASKS_TABLE}
                    WHERE {cst.TASK_ID} = $1 AND {cst.STATUS} <> $2
                    FOR SHARE
                    """,
                    UUID(str(task_id)),
                    TaskStatus.SUCCESS.value,
                )
                if open_task is None:
                    logger.info(f"Task-hotkey pair ({task_id}, {hotkey}) not marked as {status}: its task is closed")
                    return False
            result = await connection.execute(query, *params)
        updated = result.split()[-1] != "0"
        if updated:
            logger.info(f"Marked task-hotkey pair ({task_id}, {hotkey}) as {status}")
        else:
            logger.info(f"Task-hotkey pair ({task_id}, {hotkey}) not marked as {status}: it changed meanwhile")
        return updated


async def update_dstack_runname(task_id: str, hotkey: str, runname: str, psql_db: PSQLDB):
    """Update the dstack runname for a specific task-hotkey pair"""
    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE}
            SET {cst.DSTACK_RUNNAME} = $3, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TASK_ID} = $1 AND {cst.HOTKEY} = $2
        """
        await connection.execute(query, task_id, hotkey, runname)
        logger.info(f"Updated dstack runname for task {task_id}, hotkey {hotkey} to {runname}")


async def get_dstack_runname(task_id: str, hotkey: str, psql_db: PSQLDB) -> str | None:
    """Get the dstack runname for a specific task-hotkey pair"""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.DSTACK_RUNNAME}
            FROM {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE}
            WHERE {cst.TASK_ID} = $1 AND {cst.HOTKEY} = $2
        """
        result = await connection.fetchval(query, task_id, hotkey)
        return result


async def get_training_status_for_task_and_hotkeys(task_id: str, hotkeys: list[str], psql_db: PSQLDB) -> dict[str, str]:
    """Get the training status for a task and list of hotkeys"""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.HOTKEY}, {cst.TRAINING_STATUS}
            FROM {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE}
            WHERE {cst.TASK_ID} = $1 AND {cst.HOTKEY} = ANY($2)
        """
        results = await connection.fetch(query, task_id, hotkeys)
        return {row[cst.HOTKEY]: row[cst.TRAINING_STATUS] for row in results}


async def get_training_status_for_task(task_id: str, psql_db: PSQLDB) -> dict[str, str]:
    """Get the training status for all hotkeys in a given task_id"""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.HOTKEY}, {cst.TRAINING_STATUS}
            FROM {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE}
            WHERE {cst.TASK_ID} = $1
        """
        results = await connection.fetch(query, task_id)
        return {row[cst.HOTKEY]: row[cst.TRAINING_STATUS] for row in results}


async def get_training_row_ages_for_task(task_id: str, psql_db: PSQLDB) -> list[TrainingRowAge]:
    """Every training row of a task: its status, its trainer and how many seconds ago it last changed (database clock)."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.HOTKEY}, {cst.TRAINING_STATUS}, {cst.TRAINER_IP},
                   EXTRACT(EPOCH FROM (CURRENT_TIMESTAMP - {cst.UPDATED_AT}))::float8 AS seconds_since_update
            FROM {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE}
            WHERE {cst.TASK_ID} = $1
        """
        results = await connection.fetch(query, task_id)
        return [
            TrainingRowAge(
                hotkey=row[cst.HOTKEY],
                status=TrainingStatus(row[cst.TRAINING_STATUS]),
                seconds_since_update=float(row["seconds_since_update"] or 0.0),
                trainer_ip=row[cst.TRAINER_IP],
            )
            for row in results
        ]


async def get_tournament_training_repo_and_commit(
    hotkey: str, tournament_id: str, psql_db: PSQLDB
) -> TrainingRepoInfo:
    """Get training repo info for a hotkey in a tournament. Uses backup_repo if present."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TRAINING_REPO}, {cst.TRAINING_COMMIT_HASH}, {cst.GITHUB_TOKEN},
                   {cst.BACKUP_REPO}, {cst.REQUESTED_DATASETS}
            FROM {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            WHERE {cst.HOTKEY} = $1 AND {cst.TOURNAMENT_ID} = $2
            ORDER BY {cst.CREATED_AT} DESC
            LIMIT 1
        """
        result = await connection.fetchrow(query, hotkey, tournament_id)
        if result:
            datasets = _parse_requested_datasets(result[cst.REQUESTED_DATASETS])
            if result[cst.BACKUP_REPO]:
                logger.info(f"Using backup repo for hotkey {hotkey} in tournament {tournament_id}: {result[cst.BACKUP_REPO]}")
                return TrainingRepoInfo(
                    training_repo=result[cst.BACKUP_REPO],
                    training_commit_hash=None,
                    github_token=None,
                    requested_datasets=datasets,
                )
            else:
                repo = result[cst.TRAINING_REPO]
                logger.info(f"Using training repo for hotkey {hotkey} in tournament {tournament_id}: {repo}")
                return TrainingRepoInfo(
                    training_repo=repo,
                    training_commit_hash=result[cst.TRAINING_COMMIT_HASH],
                    github_token=result[cst.GITHUB_TOKEN],
                    requested_datasets=datasets,
                )
        logger.warning(f"No training repository found for hotkey {hotkey} in tournament {tournament_id}")
        return TrainingRepoInfo.empty()


async def get_tournament_training_stats(psql_db: PSQLDB) -> dict:
    """Get statistics about tournament training status"""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT
                {cst.TRAINING_STATUS},
                COUNT(*) as count,
                AVG({cst.N_TRAINING_ATTEMPTS}) as avg_attempts,
                MAX({cst.N_TRAINING_ATTEMPTS}) as max_attempts
            FROM {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE}
            GROUP BY {cst.TRAINING_STATUS}
        """
        results = await connection.fetch(query)

        stats = {"total_pairs": 0, "pending": 0, "success": 0, "failure": 0, "avg_attempts": 0, "max_attempts": 0}

        for row in results:
            status = row[cst.TRAINING_STATUS]
            count = row["count"]
            avg_attempts = row["avg_attempts"] or 0
            max_attempts = row["max_attempts"] or 0

            stats["total_pairs"] += count
            stats[status] = count
            stats["avg_attempts"] = max(stats["avg_attempts"], avg_attempts)
            stats["max_attempts"] = max(stats["max_attempts"], max_attempts)

        return stats


async def update_gpu_availability(trainer_ip: str, gpu_ids: list[int], hours_to_complete: float, psql_db: PSQLDB):
    """Update GPU availability by setting used_until based on hours_to_complete"""
    async with await psql_db.connection() as connection:
        if hours_to_complete == 0:
            # Reset GPU availability by setting used_until to NULL
            query = f"""
                UPDATE {cst.TRAINERS_GPUS_TABLE}
                SET {cst.USED_UNTIL} = NULL, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
                WHERE {cst.TRAINER_IP} = $1 AND {cst.GPU_ID} = ANY($2)
            """
            await connection.execute(query, trainer_ip, gpu_ids)
        else:
            # Set GPU as used for specified hours (fractional hours supported)
            query = f"""
                UPDATE {cst.TRAINERS_GPUS_TABLE}
                SET {cst.USED_UNTIL} = CURRENT_TIMESTAMP + ($3::double precision * INTERVAL '1 hour'),
                    {cst.UPDATED_AT} = CURRENT_TIMESTAMP
                WHERE {cst.TRAINER_IP} = $1 AND {cst.GPU_ID} = ANY($2)
            """
            await connection.execute(query, trainer_ip, gpu_ids, float(hours_to_complete))
        action = "reset" if hours_to_complete == 0 else f"used for {hours_to_complete} hours"
        logger.info(f"Updated GPU availability for trainer {trainer_ip}, GPUs {gpu_ids} - {action}")


async def get_tasks_with_all_training_completed(psql_db: PSQLDB) -> list[str]:
    """
    Get task IDs where all training tasks (task_id, hotkey) pairs have completed.
    Only returns tasks from the last month and includes benchmark tasks.
    """
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT DISTINCT t1.{cst.TASK_ID}
            FROM {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE} t1
            JOIN {cst.TASKS_TABLE} {cst.TASKS_TABLE} ON t1.{cst.TASK_ID} = {cst.TASKS_TABLE}.{cst.TASK_ID}
            WHERE {cst.TASKS_TABLE}.{cst.STATUS} = 'training'
            AND {cst.TASKS_TABLE}.{cst.CREATED_AT} >= NOW() - INTERVAL '1 month'
            AND NOT EXISTS (
                SELECT 1
                FROM {cst.TOURNAMENT_TASK_HOTKEY_TRAININGS_TABLE} t2
                WHERE t2.{cst.TASK_ID} = t1.{cst.TASK_ID}
                AND t2.{cst.TRAINING_STATUS} NOT IN ('success', 'failure')
            )
        """
        results = await connection.fetch(query)
        return [row[cst.TASK_ID] for row in results]


async def eliminate_tournament_participants(tournament_id: str, round_id: str, hotkeys: list[str], psql_db: PSQLDB):
    """Mark tournament participants as eliminated in the specified round."""
    if not hotkeys:
        return

    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            SET {cst.ELIMINATED_IN_ROUND_ID} = $2
            WHERE {cst.TOURNAMENT_ID} = $1 AND {cst.HOTKEY} = ANY($3)
            AND {cst.ELIMINATED_IN_ROUND_ID} IS NULL
        """
        await connection.execute(query, tournament_id, round_id, hotkeys)
        logger.info(f"Eliminated {len(hotkeys)} participants from tournament {tournament_id} in round {round_id}")


async def reactivate_tournament_participants(tournament_id: str, hotkeys: list[str], psql_db: PSQLDB):
    """Clear elimination so a backfilled R2 replacement can enter the next round."""
    if not hotkeys:
        return

    async with await psql_db.connection() as connection:
        query = f"""
            UPDATE {cst.TOURNAMENT_PARTICIPANTS_TABLE}
            SET {cst.ELIMINATED_IN_ROUND_ID} = NULL
            WHERE {cst.TOURNAMENT_ID} = $1 AND {cst.HOTKEY} = ANY($2)
            AND {cst.ELIMINATED_IN_ROUND_ID} IS NOT NULL
        """
        result = await connection.execute(query, tournament_id, hotkeys)
        logger.info(f"Reactivated replacements in tournament {tournament_id}: {hotkeys} ({result})")


async def get_active_tournament_participants(psql_db: PSQLDB) -> list[str]:
    """Get hotkeys of all active tournament participants for participation weights."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT DISTINCT tp.{cst.HOTKEY}
            FROM {cst.TOURNAMENT_PARTICIPANTS_TABLE} tp
            JOIN {cst.TOURNAMENTS_TABLE} t ON tp.{cst.TOURNAMENT_ID} = t.{cst.TOURNAMENT_ID}
            WHERE t.{cst.TOURNAMENT_STATUS} = 'active'
            AND tp.{cst.ELIMINATED_IN_ROUND_ID} IS NULL
        """
        results = await connection.fetch(query)
        hotkeys = [row[cst.HOTKEY] for row in results]
        logger.info(f"Found {len(hotkeys)} active tournament participants for participation weights")
        return hotkeys


async def get_tournament_full_results(tournament_id: str, psql_db: PSQLDB) -> TournamentResults:
    rounds = await get_tournament_rounds(tournament_id, psql_db)

    round_results = []

    for round_data in rounds:
        tasks = await get_tournament_tasks(round_data.round_id, psql_db)

        task_scores = []
        task_ids = [task.task_id for task in tasks]
        if task_ids:
            task_winners = await get_task_winners(task_ids, psql_db)

            for task in tasks:
                participant_scores = await get_all_scores_and_losses_for_task(task.task_id, psql_db)
                task_score = TournamentTaskScore(
                    task_id=str(task.task_id),
                    group_id=task.group_id,
                    pair_id=task.pair_id,
                    winner=task_winners.get(str(task.task_id)),
                    participant_scores=participant_scores,
                )
                task_scores.append(task_score)

        round_result = TournamentRoundResult(
            round_id=round_data.round_id,
            round_number=round_data.round_number,
            round_type=round_data.round_type,
            is_final_round=round_data.is_final_round,
            tasks=task_scores,
        )
        round_results.append(round_result)

    return TournamentResults(tournament_id=tournament_id, rounds=round_results)


async def get_tournament_with_created_at(tournament_id: str, psql_db: PSQLDB) -> tuple[TournamentData | None, datetime | None]:
    """Get a tournament with its created_at timestamp."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.TOURNAMENT_TYPE}, {cst.TOURNAMENT_STATUS},
                   {cst.BASE_WINNER_HOTKEY}, {cst.WINNER_HOTKEY}, {cst.CREATED_AT}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_ID} = $1
        """
        result = await connection.fetchrow(query, tournament_id)
        if result:
            tournament = TournamentData(
                tournament_id=result[cst.TOURNAMENT_ID],
                tournament_type=result[cst.TOURNAMENT_TYPE],
                status=result[cst.TOURNAMENT_STATUS],
                base_winner_hotkey=result[cst.BASE_WINNER_HOTKEY],
                winner_hotkey=result[cst.WINNER_HOTKEY],
            )
            created_at = result[cst.CREATED_AT]
            return tournament, created_at
        return None, None


async def get_active_tournament(psql_db: PSQLDB, tournament_type: TournamentType) -> TournamentData | None:
    """Get the active tournament for a given type (if any)."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.TOURNAMENT_TYPE}, {cst.TOURNAMENT_STATUS},
                   {cst.BASE_WINNER_HOTKEY}, {cst.WINNER_HOTKEY}, {cst.CODE_REVIEW}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_TYPE} = $1 AND {cst.TOURNAMENT_STATUS} = 'active'
            ORDER BY {cst.CREATED_AT} DESC
            LIMIT 1
        """
        result = await connection.fetchrow(query, tournament_type.value)
        if result:
            return TournamentData(
                tournament_id=result[cst.TOURNAMENT_ID],
                tournament_type=result[cst.TOURNAMENT_TYPE],
                status=result[cst.TOURNAMENT_STATUS],
                base_winner_hotkey=result[cst.BASE_WINNER_HOTKEY],
                winner_hotkey=result[cst.WINNER_HOTKEY],
                code_review=result[cst.CODE_REVIEW],
            )
        return None


async def get_latest_tournament_with_created_at(
    psql_db: PSQLDB, tournament_type: TournamentType
) -> tuple[TournamentData | None, datetime | None]:
    """Get the latest tournament (active or completed) with its created_at timestamp."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.TOURNAMENT_TYPE}, {cst.TOURNAMENT_STATUS},
                   {cst.BASE_WINNER_HOTKEY}, {cst.WINNER_HOTKEY}, {cst.CREATED_AT}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_TYPE} = $1
              AND {cst.TOURNAMENT_STATUS} != 'cancelled'
            ORDER BY {cst.CREATED_AT} DESC
            LIMIT 1
        """
        result = await connection.fetchrow(query, tournament_type.value)
        if result:
            tournament = TournamentData(
                tournament_id=result[cst.TOURNAMENT_ID],
                tournament_type=result[cst.TOURNAMENT_TYPE],
                status=result[cst.TOURNAMENT_STATUS],
                base_winner_hotkey=result[cst.BASE_WINNER_HOTKEY],
                winner_hotkey=result[cst.WINNER_HOTKEY],
            )
            created_at = result[cst.CREATED_AT]
            return tournament, created_at
        return None, None


async def count_champion_consecutive_wins(psql_db: PSQLDB, tournament_type: TournamentType, champion_hotkey: str) -> int:
    """Count consecutive tournament wins for the current champion (their current winning streak)."""
    async with await psql_db.connection() as connection:
        # Get all completed tournaments ordered by date descending
        # Include base_winner_hotkey to handle EMISSION_BURN_HOTKEY wins correctly
        query = f"""
            SELECT {cst.WINNER_HOTKEY}, {cst.BASE_WINNER_HOTKEY}, {cst.CREATED_AT}
            FROM {cst.TOURNAMENTS_TABLE}
            WHERE {cst.TOURNAMENT_TYPE} = $1
              AND {cst.TOURNAMENT_STATUS} = 'completed'
            ORDER BY {cst.CREATED_AT} DESC
        """
        results = await connection.fetch(query, tournament_type.value)

        if not results:
            return 0

        consecutive_wins = 0
        for row in results:
            winner = row[cst.WINNER_HOTKEY]
            base_winner = row[cst.BASE_WINNER_HOTKEY]

            if is_champion_winner(winner, base_winner, champion_hotkey):
                consecutive_wins += 1
            else:
                # Stop counting when we hit a tournament won by someone else
                break

        return consecutive_wins


async def get_tournament_id_by_task_id(task_id: str, psql_db: PSQLDB) -> str | None:
    """Get the tournament ID for a given task ID."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}
            FROM {cst.TOURNAMENT_TASKS_TABLE}
            WHERE {cst.TASK_ID} = $1
        """
        result = await connection.fetchrow(query, task_id)
        if result:
            return result[cst.TOURNAMENT_ID]

        benchmark_query = f"""
            SELECT {cst.TOURNAMENT_ID}
            FROM {cst.BENCHMARK_TASK_COPIES_TABLE}
            WHERE {cst.COPY_TASK_ID} = $1
        """
        benchmark_result = await connection.fetchrow(benchmark_query, task_id)
        if benchmark_result:
            return benchmark_result[cst.TOURNAMENT_ID]

        # A seed task belongs to its tournament before it is attached to any round.
        seed_result = await connection.fetchrow(
            f"""
            SELECT {cst.TOURNAMENT_ID}
            FROM {cst.TOURNAMENT_SEED_TASKS_TABLE}
            WHERE {cst.TASK_ID} = $1
            LIMIT 1
            """,
            task_id,
        )
        if seed_result:
            return seed_result[cst.TOURNAMENT_ID]

        return None


async def get_tournament_type_for_task(task_id: str, psql_db: PSQLDB) -> TournamentType | None:
    """Return the type of the tournament a task belongs to (round task, benchmark copy or seed task), or None."""
    tournament_id = await get_tournament_id_by_task_id(task_id, psql_db)
    if tournament_id is None:
        return None
    tournament = await get_tournament(tournament_id, psql_db)
    return TournamentType(tournament.tournament_type) if tournament else None


async def get_tournament_task_by_task_id(task_id: str, psql_db: PSQLDB) -> TournamentTask | None:
    """Return the tournament task row for a task id, if it is registered in a tournament."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TOURNAMENT_ID}, {cst.ROUND_ID}, {cst.TASK_ID}, {cst.GROUP_ID}, {cst.PAIR_ID}
            FROM {cst.TOURNAMENT_TASKS_TABLE}
            WHERE {cst.TASK_ID} = $1
        """
        row = await connection.fetchrow(query, task_id)
        if not row:
            return None
        return TournamentTask(
            tournament_id=row[cst.TOURNAMENT_ID],
            round_id=row[cst.ROUND_ID],
            task_id=row[cst.TASK_ID],
            group_id=row[cst.GROUP_ID],
            pair_id=row[cst.PAIR_ID],
        )


async def add_benchmark_root_task(task_id: str, task_type: TaskType, psql_db: PSQLDB):
    """Add a task as a benchmark root task (template for benchmarking)."""
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            query = f"""
                INSERT INTO {cst.BENCHMARK_ROOT_TASKS_TABLE}
                ({cst.TASK_ID}, {cst.TASK_TYPE}, {cst.CREATED_AT})
                VALUES ($1, $2, CURRENT_TIMESTAMP)
                ON CONFLICT ({cst.TASK_ID}) DO NOTHING
            """
            await connection.execute(query, task_id, task_type.value)
            logger.info(f"Added benchmark root task {task_id} with type {task_type.value}")


async def get_benchmark_root_tasks(task_type: TaskType, psql_db: PSQLDB) -> list[str]:
    """Get all benchmark root tasks of a specific type."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT {cst.TASK_ID}
            FROM {cst.BENCHMARK_ROOT_TASKS_TABLE}
            WHERE {cst.TASK_TYPE} = $1
        """
        results = await connection.fetch(query, task_type.value)
        return [row[cst.TASK_ID] for row in results]


async def add_benchmark_task_copy(
    copy_task_id: str, root_task_id: str, participant_hotkey: str, tournament_id: str, psql_db: PSQLDB
):
    """Add a benchmark task copy for a specific participant."""
    async with await psql_db.connection() as connection:
        async with connection.transaction():
            query = f"""
                INSERT INTO {cst.BENCHMARK_TASK_COPIES_TABLE}
                ({cst.COPY_TASK_ID}, {cst.ROOT_TASK_ID}, {cst.PARTICIPANT_HOTKEY}, {cst.TOURNAMENT_ID}, {cst.CREATED_AT})
                VALUES ($1, $2, $3, $4, CURRENT_TIMESTAMP)
                ON CONFLICT ({cst.ROOT_TASK_ID}, {cst.PARTICIPANT_HOTKEY}, {cst.TOURNAMENT_ID}) DO NOTHING
            """
            await connection.execute(query, copy_task_id, root_task_id, participant_hotkey, tournament_id)
            logger.info(
                f"Added benchmark task copy {copy_task_id} for participant {participant_hotkey} from tournament {tournament_id}"
            )


async def get_all_benchmark_results(psql_db: PSQLDB) -> list[dict]:
    """
    Get all benchmark results across all root tasks.

    Args:
        psql_db: Database connection

    Returns:
        List of all benchmark results grouped by root task
    """
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT
                brt.{cst.TASK_ID} as root_task_id,
                btc.{cst.COPY_TASK_ID},
                btc.{cst.PARTICIPANT_HOTKEY},
                btc.{cst.TOURNAMENT_ID},
                btc.{cst.CREATED_AT},
                t.{cst.MODEL_ID},
                t.{cst.DS},
                t.{cst.TASK_TYPE},
                tn.{cst.TASK_NODE_QUALITY_SCORE} as quality_score,
                tn.{cst.TEST_LOSS},
                tn.{cst.SYNTH_LOSS},
                s.{cst.REPO},
                t.{cst.COMPLETED_AT}
            FROM {cst.BENCHMARK_ROOT_TASKS_TABLE} brt
            JOIN {cst.BENCHMARK_TASK_COPIES_TABLE} btc ON brt.{cst.TASK_ID} = btc.{cst.ROOT_TASK_ID}
            JOIN {cst.TASKS_TABLE} t ON btc.{cst.COPY_TASK_ID} = t.{cst.TASK_ID}
            LEFT JOIN {cst.TASK_NODES_TABLE} tn ON btc.{cst.COPY_TASK_ID} = tn.{cst.TASK_ID}
                AND btc.{cst.PARTICIPANT_HOTKEY} = tn.{cst.HOTKEY}
            LEFT JOIN {cst.SUBMISSIONS_TABLE} s ON btc.{cst.COPY_TASK_ID} = s.{cst.TASK_ID}
                AND btc.{cst.PARTICIPANT_HOTKEY} = s.{cst.HOTKEY}
            WHERE tn.{cst.TASK_NODE_QUALITY_SCORE} IS NOT NULL
            ORDER BY brt.{cst.TASK_ID}, tn.{cst.TASK_NODE_QUALITY_SCORE} DESC
        """
        rows = await connection.fetch(query)

        # Group results by root task
        results_by_root = {}
        for row in rows:
            root_task_id = str(row["root_task_id"])
            if root_task_id not in results_by_root:
                results_by_root[root_task_id] = []

            results_by_root[root_task_id].append(
                {
                    "copy_task_id": str(row[cst.COPY_TASK_ID]),
                    "participant_hotkey": row[cst.PARTICIPANT_HOTKEY],
                    "tournament_id": row[cst.TOURNAMENT_ID],
                    "quality_score": normalise_float(row["quality_score"]),
                    "test_loss": normalise_float(row[cst.TEST_LOSS]),
                    "synth_loss": normalise_float(row[cst.SYNTH_LOSS]),
                    "repo": row[cst.REPO],
                    "completed_at": row[cst.COMPLETED_AT],
                    "created_at": row[cst.CREATED_AT],
                    "model_id": row[cst.MODEL_ID],
                    "dataset": row[cst.DS],
                    "task_type": row[cst.TASK_TYPE],
                }
            )

        logger.info(f"Retrieved benchmark results for {len(results_by_root)} root tasks")
        return results_by_root


async def get_weekly_task_participation_data(psql_db: PSQLDB) -> list[HotkeyTaskParticipation]:
    """
    Get weekly task participation proportions by type.
    Returns list of HotkeyTaskParticipation objects.
    """
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT
                tn.{cst.HOTKEY},
                t.{cst.TASK_TYPE},
                COUNT(*) as task_count
            FROM {cst.TASK_NODES_TABLE} tn
            JOIN {cst.TASKS_TABLE} t ON tn.{cst.TASK_ID} = t.{cst.TASK_ID}
            WHERE t.{cst.CREATED_AT} > NOW() - INTERVAL '7 days'
            AND tn.{cst.TASK_NODE_QUALITY_SCORE} IS NOT NULL
            GROUP BY tn.{cst.HOTKEY}, t.{cst.TASK_TYPE}
        """
        results = await connection.fetch(query)

        # Aggregate task counts by hotkey and category
        hotkey_counts = {}
        for row in results:
            hotkey = row[cst.HOTKEY]
            task_type = row[cst.TASK_TYPE]
            count = row["task_count"]

            if hotkey not in hotkey_counts:
                hotkey_counts[hotkey] = {"text": 0, "image": 0}

            # Categorize task types (TEXT = DPO, GRPO, INSTRUCT; IMAGE = IMAGE)
            if task_type in [
                TaskType.DPOTASK.value,
                TaskType.GRPOTASK.value,
                TaskType.INSTRUCTTEXTTASK.value,
                TaskType.CHATTASK.value,
            ]:
                hotkey_counts[hotkey]["text"] += count
            elif task_type == TaskType.IMAGETASK.value:
                hotkey_counts[hotkey]["image"] += count

        # Convert to proper objects with proportions
        result = []
        for hotkey, counts in hotkey_counts.items():
            total_tasks = counts["text"] + counts["image"]
            if total_tasks > 0:
                result.append(
                    HotkeyTaskParticipation(
                        hotkey=hotkey,
                        text_task_proportion=counts["text"] / total_tasks,
                        image_task_proportion=counts["image"] / total_tasks,
                        total_tasks=total_tasks,
                    )
                )

        logger.info(f"Found weekly task participation for {len(result)} hotkeys over 7 days")
        return result


async def ensure_pvp_pairs_exist(
    task_id: str,
    pairs: list[PvPPairResult],
    environment_names: list[str],
    psql_db: PSQLDB,
) -> None:
    """Create pending rows for all required pair+env combos if they don't exist."""
    async with await psql_db.connection() as connection:
        for pair in pairs:
            hk_a, hk_b = sorted([pair.hotkey_a, pair.hotkey_b])
            for env in environment_names:
                await connection.execute(f"""
                    INSERT INTO {cst.PVP_PAIR_RESULTS_TABLE}
                        ({cst.TASK_ID}, {cst.PVP_HOTKEY_A}, {cst.PVP_HOTKEY_B},
                         {cst.PVP_ENVIRONMENT_NAME}, {cst.STATUS})
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT ({cst.TASK_ID}, {cst.PVP_HOTKEY_A}, {cst.PVP_HOTKEY_B},
                                 {cst.PVP_ENVIRONMENT_NAME}) DO NOTHING
                """, task_id, hk_a, hk_b, env, cst.PVP_STATUS_PENDING)


async def save_pvp_pair_result(
    task_id: str,
    result: PvPPairResult,
    environment_name: str,
    env_result: PvPEnvironmentResult,
    psql_db: PSQLDB,
) -> None:
    """Mark a pair+env as complete with results. Stores in sorted hotkey order."""
    hk_a, hk_b = sorted([result.hotkey_a, result.hotkey_b])
    swapped = hk_a != result.hotkey_a
    a_wins = env_result.model_b_wins if swapped else env_result.model_a_wins
    b_wins = env_result.model_a_wins if swapped else env_result.model_b_wins
    async with await psql_db.connection() as connection:
        db_result = await connection.execute(f"""
            INSERT INTO {cst.PVP_PAIR_RESULTS_TABLE}
                ({cst.TASK_ID}, {cst.PVP_HOTKEY_A}, {cst.PVP_HOTKEY_B},
                 {cst.PVP_ENVIRONMENT_NAME}, {cst.PVP_MODEL_A_WINS}, {cst.PVP_MODEL_B_WINS},
                 {cst.PVP_DRAWS}, {cst.PVP_TOTAL_GAMES}, {cst.STATUS}, {cst.UPDATED_AT})
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, CURRENT_TIMESTAMP)
            ON CONFLICT ({cst.TASK_ID}, {cst.PVP_HOTKEY_A}, {cst.PVP_HOTKEY_B}, {cst.PVP_ENVIRONMENT_NAME})
            DO UPDATE SET
                {cst.PVP_MODEL_A_WINS} = EXCLUDED.{cst.PVP_MODEL_A_WINS},
                {cst.PVP_MODEL_B_WINS} = EXCLUDED.{cst.PVP_MODEL_B_WINS},
                {cst.PVP_DRAWS} = EXCLUDED.{cst.PVP_DRAWS},
                {cst.PVP_TOTAL_GAMES} = EXCLUDED.{cst.PVP_TOTAL_GAMES},
                {cst.STATUS} = EXCLUDED.{cst.STATUS},
                {cst.UPDATED_AT} = CURRENT_TIMESTAMP
        """, task_id, hk_a, hk_b, environment_name,
            a_wins, b_wins, env_result.draws,
            env_result.total_games, cst.PVP_STATUS_COMPLETE)
        updated_rows = _row_count(db_result)
        if updated_rows != 1:
            logger.warning(
                "PvP pair result upsert touched %s rows task_id=%s pair=%s:%s environment=%s",
                updated_rows,
                task_id,
                hk_a,
                hk_b,
                environment_name,
            )


async def set_pvp_pair_deployment_id(
    task_id: str,
    hotkey_a: str,
    hotkey_b: str,
    deployment_id: str | None,
    verified: bool,
    psql_db: PSQLDB,
) -> None:
    """Store the Basilica deployment ID for all env rows belonging to a PvP pair."""
    hk_a, hk_b = sorted([hotkey_a, hotkey_b])
    async with await psql_db.connection() as connection:
        db_result = await connection.execute(f"""
            UPDATE {cst.PVP_PAIR_RESULTS_TABLE}
            SET {cst.PVP_DEPLOYMENT_ID} = $4,
                {cst.PVP_DEPLOYMENT_VERIFIED} = $5,
                {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TASK_ID} = $1
                AND {cst.PVP_HOTKEY_A} = $2
                AND {cst.PVP_HOTKEY_B} = $3
        """, task_id, hk_a, hk_b, deployment_id, verified)
        updated_rows = _row_count(db_result)
        if updated_rows == 0:
            message = (
                f"PvP pair deployment id update touched 0 rows "
                f"task_id={task_id} pair={hk_a}:{hk_b} deployment_id={deployment_id}"
            )
            logger.error(
                "PvP pair deployment id update touched 0 rows task_id=%s pair=%s:%s deployment_id=%s",
                task_id,
                hk_a,
                hk_b,
                deployment_id,
            )
            raise RuntimeError(message)


async def get_active_pvp_deployment_ids(psql_db: PSQLDB) -> set[str]:
    """Deployment IDs of PvP pairs that are not yet complete. These live Basilica deployments
    back in-flight PvP evals and must not be reaped by the eval-deployment reconciler."""
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(
            f"""
            SELECT DISTINCT {cst.PVP_DEPLOYMENT_ID} AS deployment_id
            FROM {cst.PVP_PAIR_RESULTS_TABLE}
            WHERE {cst.STATUS} != $1
              AND {cst.PVP_DEPLOYMENT_ID} IS NOT NULL
            """,
            cst.PVP_STATUS_COMPLETE.value,
        )
    return {row["deployment_id"] for row in rows if row["deployment_id"]}


async def get_active_pvp_pair_reservations(psql_db: PSQLDB) -> list[dict]:
    """One row per incomplete PvP pair with active GPU reservation or deployment marker.

    Returns {task_id, hotkey_a, hotkey_b, deployment_id, updated_at}. A pair has one row per
    environment, so we aggregate to pair grain.
    """
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(
            f"""
            SELECT {cst.TASK_ID} AS task_id,
                   {cst.PVP_HOTKEY_A} AS hotkey_a,
                   {cst.PVP_HOTKEY_B} AS hotkey_b,
                   MAX({cst.PVP_DEPLOYMENT_ID}) AS deployment_id,
                   bool_or({cst.PVP_DEPLOYMENT_VERIFIED}) AS deployment_verified,
                   MAX({cst.UPDATED_AT}) AS updated_at
            FROM {cst.PVP_PAIR_RESULTS_TABLE}
            WHERE {cst.STATUS} != $1
              AND ({cst.GPU_COUNT} IS NOT NULL OR {cst.PVP_DEPLOYMENT_ID} IS NOT NULL)
            GROUP BY {cst.TASK_ID}, {cst.PVP_HOTKEY_A}, {cst.PVP_HOTKEY_B}
            """,
            cst.PVP_STATUS_COMPLETE.value,
        )
    return [dict(row) for row in rows]


async def release_stale_pvp_pair_reservations(grace_seconds: int, psql_db: PSQLDB) -> int:
    """Release PvP pair reservations that hold GPUs but never got a deployment_id stamped (deploy
    crashed before the readiness callback) and have aged past grace — the pair-table analogue of the
    evaluations stale-reservation sweep. A successful deploy stamps deployment_id within seconds, so
    a genuinely-booting pair (grace > ready timeout) is never falsely released. Returns rows freed."""
    async with await psql_db.connection() as connection:
        result = await connection.execute(
            f"""
            UPDATE {cst.PVP_PAIR_RESULTS_TABLE}
            SET {cst.GPU_COUNT} = NULL, {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.STATUS} != $1
              AND {cst.GPU_COUNT} IS NOT NULL
              AND {cst.PVP_DEPLOYMENT_ID} IS NULL
              AND {cst.UPDATED_AT} < NOW() - ($2 || ' seconds')::interval
            """,
            cst.PVP_STATUS_COMPLETE.value,
            str(grace_seconds),
        )
        return _row_count(result)


async def get_pvp_pair_deployment_id(
    task_id: str,
    hotkey_a: str,
    hotkey_b: str,
    psql_db: PSQLDB,
) -> str | None:
    """Return the shared Basilica deployment name stored for a PvP pair."""
    hk_a, hk_b = sorted([hotkey_a, hotkey_b])
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(f"""
            SELECT DISTINCT {cst.PVP_DEPLOYMENT_ID}
            FROM {cst.PVP_PAIR_RESULTS_TABLE}
            WHERE {cst.TASK_ID} = $1
                AND {cst.PVP_HOTKEY_A} = $2
                AND {cst.PVP_HOTKEY_B} = $3
                AND {cst.PVP_DEPLOYMENT_ID} IS NOT NULL
        """, task_id, hk_a, hk_b)
    deployment_ids = [row[cst.PVP_DEPLOYMENT_ID] for row in rows if row[cst.PVP_DEPLOYMENT_ID]]
    if len(deployment_ids) == 1:
        return deployment_ids[0]
    if len(deployment_ids) > 1:
        logger.warning(
            "PvP pair has multiple deployment ids task_id=%s pair=%s:%s deployment_ids=%s",
            task_id,
            hk_a,
            hk_b,
            deployment_ids,
        )
    return None


async def increment_pvp_pair_attempts(
    task_id: str, hotkey_a: str, hotkey_b: str, psql_db: PSQLDB,
) -> None:
    """Increment attempt count for all envs of a pair that aren't complete."""
    hk_a, hk_b = sorted([hotkey_a, hotkey_b])
    async with await psql_db.connection() as connection:
        await connection.execute(f"""
            UPDATE {cst.PVP_PAIR_RESULTS_TABLE}
            SET {cst.PVP_N_ATTEMPTS} = {cst.PVP_N_ATTEMPTS} + 1,
                {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TASK_ID} = $1 AND {cst.PVP_HOTKEY_A} = $2
                AND {cst.PVP_HOTKEY_B} = $3 AND {cst.STATUS} != $4
        """, task_id, hk_a, hk_b, cst.PVP_STATUS_COMPLETE)


async def get_pvp_pair_results(task_id: str, psql_db: PSQLDB) -> list[PvPPairDbRow]:
    """Get all PvP pair result rows for a task."""
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(f"""
            SELECT {cst.PVP_HOTKEY_A}, {cst.PVP_HOTKEY_B}, {cst.PVP_ENVIRONMENT_NAME},
                   {cst.PVP_MODEL_A_WINS}, {cst.PVP_MODEL_B_WINS}, {cst.PVP_DRAWS},
                   {cst.PVP_TOTAL_GAMES}, {cst.STATUS}, {cst.PVP_N_ATTEMPTS}, {cst.PVP_DEPLOYMENT_ID}
            FROM {cst.PVP_PAIR_RESULTS_TABLE}
            WHERE {cst.TASK_ID} = $1
        """, task_id)
        return [PvPPairDbRow(task_id=task_id, **dict(r)) for r in rows]


async def delete_pvp_pair_results(task_id: str, psql_db: PSQLDB) -> None:
    """Delete all PvP pair results for a task (for full re-eval)."""
    async with await psql_db.connection() as connection:
        await connection.execute(
            f"DELETE FROM {cst.PVP_PAIR_RESULTS_TABLE} WHERE {cst.TASK_ID} = $1", task_id
        )


# --- PvP Individual Scores ---


async def ensure_individual_scores_exist(
    task_id: str,
    hotkeys: list[str],
    environment_names: list[str],
    psql_db: PSQLDB,
) -> None:
    """Create pending rows for all required hotkey+env combos if they don't exist."""
    if not hotkeys or not environment_names:
        return
    rows = [(task_id, hk, env, cst.PVP_STATUS_PENDING) for hk in hotkeys for env in environment_names]
    async with await psql_db.connection() as connection:
        await connection.executemany(f"""
            INSERT INTO {cst.PVP_INDIVIDUAL_SCORES_TABLE}
                ({cst.TASK_ID}, {cst.HOTKEY}, {cst.PVP_ENVIRONMENT_NAME}, {cst.STATUS})
            VALUES ($1, $2, $3, $4)
            ON CONFLICT ({cst.TASK_ID}, {cst.HOTKEY}, {cst.PVP_ENVIRONMENT_NAME}) DO NOTHING
        """, rows)


async def save_individual_score(
    task_id: str,
    hotkey: str,
    environment_name: str,
    score: float,
    psql_db: PSQLDB,
) -> None:
    """Mark a hotkey+env individual score as complete."""
    async with await psql_db.connection() as connection:
        await connection.execute(f"""
            UPDATE {cst.PVP_INDIVIDUAL_SCORES_TABLE}
            SET {cst.PVP_INDIVIDUAL_SCORE} = $4, {cst.STATUS} = $5,
                {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TASK_ID} = $1 AND {cst.HOTKEY} = $2
                AND {cst.PVP_ENVIRONMENT_NAME} = $3
        """, task_id, hotkey, environment_name, score, cst.PVP_STATUS_COMPLETE)


async def set_individual_score_deployment_id(
    task_id: str,
    hotkey: str,
    environment_name: str,
    deployment_id: str | None,
    psql_db: PSQLDB,
) -> None:
    """Store the last verified Basilica deployment name for an individual env score row."""
    async with await psql_db.connection() as connection:
        db_result = await connection.execute(f"""
            UPDATE {cst.PVP_INDIVIDUAL_SCORES_TABLE}
            SET {cst.PVP_DEPLOYMENT_ID} = $4,
                {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TASK_ID} = $1 AND {cst.HOTKEY} = $2
                AND {cst.PVP_ENVIRONMENT_NAME} = $3
        """, task_id, hotkey, environment_name, deployment_id)
        updated_rows = _row_count(db_result)
        if updated_rows != 1:
            message = (
                f"Individual deployment id update touched {updated_rows} rows "
                f"task_id={task_id} hotkey={hotkey} environment={environment_name} "
                f"deployment_id={deployment_id}"
            )
            logger.error(
                "Individual deployment id update touched %s rows task_id=%s hotkey=%s environment=%s deployment_id=%s",
                updated_rows,
                task_id,
                hotkey,
                environment_name,
                deployment_id,
            )
            raise RuntimeError(message)


async def get_individual_deployment_ids(
    task_id: str,
    hotkeys: list[str],
    environment_names: list[str],
    psql_db: PSQLDB,
) -> dict[str, str]:
    """Return hotkey -> deployment name for individual env score rows."""
    if not hotkeys or not environment_names:
        return {}
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(f"""
            SELECT {cst.HOTKEY}, {cst.PVP_DEPLOYMENT_ID}
            FROM {cst.PVP_INDIVIDUAL_SCORES_TABLE}
            WHERE {cst.TASK_ID} = $1
                AND {cst.HOTKEY} = ANY($2)
                AND {cst.PVP_ENVIRONMENT_NAME} = ANY($3)
                AND {cst.PVP_DEPLOYMENT_ID} IS NOT NULL
        """, task_id, hotkeys, environment_names)
    return {
        row[cst.HOTKEY]: row[cst.PVP_DEPLOYMENT_ID]
        for row in rows
        if row[cst.PVP_DEPLOYMENT_ID]
    }


async def get_active_individual_deployment_ids(psql_db: PSQLDB) -> set[str]:
    """Deployment IDs backing incomplete individual environment evaluations."""
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(
            f"""
            SELECT DISTINCT {cst.PVP_DEPLOYMENT_ID} AS deployment_id
            FROM {cst.PVP_INDIVIDUAL_SCORES_TABLE}
            WHERE {cst.STATUS} != $1
              AND {cst.PVP_DEPLOYMENT_ID} IS NOT NULL
            """,
            cst.PVP_STATUS_COMPLETE.value,
        )
    return {row["deployment_id"] for row in rows if row["deployment_id"]}


async def get_pvp_deployment_ids_for_hotkeys(
    task_id: str,
    hotkeys: list[str],
    psql_db: PSQLDB,
) -> list[str]:
    """Return deployment names owned by PvP pair and individual env result rows."""
    if not hotkeys:
        return []
    async with await psql_db.connection() as connection:
        pair_rows = await connection.fetch(f"""
            SELECT DISTINCT {cst.PVP_DEPLOYMENT_ID}
            FROM {cst.PVP_PAIR_RESULTS_TABLE}
            WHERE {cst.TASK_ID} = $1
                AND ({cst.PVP_HOTKEY_A} = ANY($2) OR {cst.PVP_HOTKEY_B} = ANY($2))
                AND {cst.PVP_DEPLOYMENT_ID} IS NOT NULL
        """, task_id, hotkeys)
        individual_rows = await connection.fetch(f"""
            SELECT DISTINCT {cst.PVP_DEPLOYMENT_ID}
            FROM {cst.PVP_INDIVIDUAL_SCORES_TABLE}
            WHERE {cst.TASK_ID} = $1
                AND {cst.HOTKEY} = ANY($2)
                AND {cst.PVP_DEPLOYMENT_ID} IS NOT NULL
        """, task_id, hotkeys)
    deployment_ids = {
        row[cst.PVP_DEPLOYMENT_ID]
        for row in [*pair_rows, *individual_rows]
        if row[cst.PVP_DEPLOYMENT_ID]
    }
    return sorted(deployment_ids)


async def increment_individual_score_attempts(
    task_id: str,
    hotkey: str,
    environment_name: str,
    psql_db: PSQLDB,
) -> None:
    """Increment attempt count for a hotkey+env that isn't complete."""
    async with await psql_db.connection() as connection:
        await connection.execute(f"""
            UPDATE {cst.PVP_INDIVIDUAL_SCORES_TABLE}
            SET {cst.PVP_N_ATTEMPTS} = {cst.PVP_N_ATTEMPTS} + 1,
                {cst.UPDATED_AT} = CURRENT_TIMESTAMP
            WHERE {cst.TASK_ID} = $1 AND {cst.HOTKEY} = $2
                AND {cst.PVP_ENVIRONMENT_NAME} = $3 AND {cst.STATUS} != $4
        """, task_id, hotkey, environment_name, cst.PVP_STATUS_COMPLETE)


async def get_individual_scores(task_id: str, psql_db: PSQLDB) -> list[PvPIndividualScoreDbRow]:
    """Get all individual score rows for a task."""
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(f"""
            SELECT {cst.HOTKEY}, {cst.PVP_ENVIRONMENT_NAME},
                   {cst.PVP_INDIVIDUAL_SCORE}, {cst.STATUS}, {cst.PVP_N_ATTEMPTS},
                   {cst.PVP_DEPLOYMENT_ID}
            FROM {cst.PVP_INDIVIDUAL_SCORES_TABLE}
            WHERE {cst.TASK_ID} = $1
        """, task_id)
        return [PvPIndividualScoreDbRow(task_id=task_id, **dict(r)) for r in rows]


async def get_sibling_env_baseline_stats(
    task_id: str, model_id: str, psql_db: PSQLDB,
) -> dict | None:
    """Find a sibling env task in the same round with matching model_id,
    matching environment_names, no augmentation, and completed baseline_stats.

    Only called for round-1 style tasks (no per-miner starting models).
    Returns raw baseline_stats JSON dict if found, else None.
    """
    async with await psql_db.connection() as connection:
        row = await connection.fetchrow(f"""
            SELECT t.{cst.BASELINE_STATS}
            FROM {cst.TOURNAMENT_TASKS_TABLE} tt_self
            JOIN {cst.TOURNAMENT_TASKS_TABLE} tt_sibling
                ON tt_sibling.{cst.ROUND_ID} = tt_self.{cst.ROUND_ID}
                AND tt_sibling.{cst.TASK_ID} != tt_self.{cst.TASK_ID}
            JOIN {cst.TASKS_TABLE} t
                ON t.{cst.TASK_ID} = tt_sibling.{cst.TASK_ID}
            JOIN {cst.ENV_TASKS_TABLE} et_self
                ON et_self.{cst.TASK_ID} = tt_self.{cst.TASK_ID}
            JOIN {cst.ENV_TASKS_TABLE} et_sibling
                ON et_sibling.{cst.TASK_ID} = tt_sibling.{cst.TASK_ID}
            WHERE tt_self.{cst.TASK_ID} = $1
                AND t.{cst.MODEL_ID} = $2
                AND t.{cst.AUGMENTATION_CONFIG} IS NULL
                AND t.{cst.BASELINE_STATS} IS NOT NULL
                AND et_sibling.{cst.ENVIRONMENT_NAMES} = et_self.{cst.ENVIRONMENT_NAMES}
            LIMIT 1
        """, task_id, model_id)
        if row and row[cst.BASELINE_STATS]:
            return row[cst.BASELINE_STATS]
        return None


async def get_matching_sibling_task_ids(
    task_id: str, model_id: str, psql_db: PSQLDB,
) -> list[str]:
    """Get task_ids of sibling tasks in the same round with matching model_id
    and no augmentation config (i.e. siblings that would produce identical model prep)."""
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(f"""
            SELECT tt_sibling.{cst.TASK_ID}::text AS task_id
            FROM {cst.TOURNAMENT_TASKS_TABLE} tt_self
            JOIN {cst.TOURNAMENT_TASKS_TABLE} tt_sibling
                ON tt_sibling.{cst.ROUND_ID} = tt_self.{cst.ROUND_ID}
                AND tt_sibling.{cst.TASK_ID} != tt_self.{cst.TASK_ID}
            JOIN {cst.TASKS_TABLE} t
                ON t.{cst.TASK_ID} = tt_sibling.{cst.TASK_ID}
            WHERE tt_self.{cst.TASK_ID} = $1
                AND t.{cst.MODEL_ID} = $2
                AND t.{cst.AUGMENTATION_CONFIG} IS NULL
        """, task_id, model_id)
        return [row["task_id"] for row in rows]


_QUANT_TASK_TYPE_VALUES = sorted(task_type.value for task_type in QUANT_TASK_TYPES)

# A task's training_data is a presigned URL whose signature differs between copies of the same dataset: compare the part
# before the query string. Siblings are quant tasks of the same tournament: tasks outside a tournament have none.
_QUANT_PREP_SIBLING_FROM = f"""
    FROM {cst.TOURNAMENT_TASKS_TABLE} tt_self
    JOIN {cst.TASKS_TABLE} t_self ON t_self.{cst.TASK_ID} = tt_self.{cst.TASK_ID}
    JOIN {cst.TOURNAMENT_TASKS_TABLE} tt
        ON tt.{cst.TOURNAMENT_ID} = tt_self.{cst.TOURNAMENT_ID}
        AND tt.{cst.TASK_ID} != tt_self.{cst.TASK_ID}
    JOIN {cst.TASKS_TABLE} t ON t.{cst.TASK_ID} = tt.{cst.TASK_ID}
    WHERE tt_self.{cst.TASK_ID} = $1
        AND t.{cst.TASK_TYPE}::text = ANY($2::text[])
        AND t.{cst.MODEL_ID} = t_self.{cst.MODEL_ID}
        AND split_part(t.{cst.TRAINING_DATA}, '?', 1) = split_part(t_self.{cst.TRAINING_DATA}, '?', 1)
        AND split_part(t_self.{cst.TRAINING_DATA}, '?', 1) != ''
        AND t.{cst.AUGMENTATION_CONFIG} IS NULL
"""


async def get_quant_sibling_baseline_stats(task_id: str, psql_db: PSQLDB) -> dict | None:
    """Newest baseline_stats of another quant task in the same tournament with the same model and training data (query
    string ignored) and no augmentation.

    A freeform and a fixed task on one model and dataset share one prep. Returns the raw baseline_stats dict, else None.
    """
    async with await psql_db.connection() as connection:
        row = await connection.fetchrow(f"""
            SELECT t.{cst.BASELINE_STATS}
            {_QUANT_PREP_SIBLING_FROM}
                AND t.{cst.BASELINE_STATS} IS NOT NULL
            ORDER BY t.{cst.CREATED_AT} DESC
            LIMIT 1
        """, task_id, _QUANT_TASK_TYPE_VALUES)
        if row and row[cst.BASELINE_STATS]:
            stats = row[cst.BASELINE_STATS]
            return json.loads(stats) if isinstance(stats, str) else stats
        return None


async def get_quant_prep_sibling_task_ids(task_id: str, psql_db: PSQLDB) -> list[str]:
    """Ids of other quant tasks in the same tournament with the same model and training data (query string ignored) and no
    augmentation, in any status."""
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(f"""
            SELECT t.{cst.TASK_ID}::text AS task_id
            {_QUANT_PREP_SIBLING_FROM}
        """, task_id, _QUANT_TASK_TYPE_VALUES)
        return [row["task_id"] for row in rows]
