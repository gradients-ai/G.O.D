from uuid import UUID

from core.models.task_models import TaskType
from core.models.tournament_models import TournamentType
from validator.db import constants as cst
from validator.db.database import PSQLDB
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament.models import ATTACHED_SEED_ROLES
from validator.tournament.models import BossRoundTaskPair
from validator.tournament.models import RoundType
from validator.tournament.models import TaskScore


async def is_final_round_task(task_id: UUID, psql_db: PSQLDB) -> bool:
    """True when the task belongs to a tournament boss round."""
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT EXISTS (
                SELECT 1
                FROM {cst.TOURNAMENT_TASKS_TABLE} tt
                JOIN {cst.TOURNAMENT_ROUNDS_TABLE} tr ON tr.{cst.ROUND_ID} = tt.{cst.ROUND_ID}
                WHERE tt.{cst.TASK_ID}::text = $1::text AND tr.{cst.IS_FINAL_ROUND} = true
            )
        """
        return bool(await connection.fetchval(query, str(task_id)))


async def is_paired_comparison_task(task_id: UUID, psql_db: PSQLDB) -> bool:
    """True when the task is decided head to head against the boss or between two players: a boss-round or knockout task,
    a seed task the boss trains for a round (ATTACHED_SEED_ROLES: every text seed, the quant tournament's rounds 1-3 seeds
    and its boss-round compression seeds), a GRPO task of a tournament round (round 3 of a text tournament creates it
    and the boss trains it there with the round's miners), or any task of a text tournament round the boss is assigned to
    (round 3's classification task or its fallback, which the boss trains with the round's miners and later meets the
    challenger on).

    Gates the request for, and the persistence of, per-example loss vectors. A seed counts before its round attaches it:
    the text boss's upfront entry is evaluated at seed time, and its stored vector and eval-set fingerprint are what the
    crown rule compares each challenger's against. Every player on a seed task or on a round task the boss trains gets a
    vector, since any of them may meet the boss. Any other group-round task ranks N miners and stores none.
    """
    async with await psql_db.connection() as connection:
        query = f"""
            SELECT EXISTS (
                SELECT 1
                FROM {cst.TOURNAMENT_TASKS_TABLE} tt
                JOIN {cst.TOURNAMENT_ROUNDS_TABLE} tr ON tr.{cst.ROUND_ID} = tt.{cst.ROUND_ID}
                WHERE tt.{cst.TASK_ID}::text = $1::text
                  AND (tr.{cst.IS_FINAL_ROUND} = true OR tr.{cst.ROUND_TYPE} = $2)
            ) OR EXISTS (
                SELECT 1
                FROM {cst.TOURNAMENT_SEED_TASKS_TABLE} s
                WHERE s.{cst.TASK_ID}::text = $1::text AND s.{cst.SEED_ROLE} = ANY($3::text[])
            ) OR EXISTS (
                SELECT 1
                FROM {cst.TOURNAMENT_TASKS_TABLE} tt
                JOIN {cst.TASKS_TABLE} t ON t.{cst.TASK_ID} = tt.{cst.TASK_ID}
                WHERE tt.{cst.TASK_ID}::text = $1::text AND t.{cst.TASK_TYPE} = $4
            ) OR EXISTS (
                SELECT 1
                FROM {cst.TOURNAMENT_TASKS_TABLE} tt
                JOIN {cst.TOURNAMENT_ROUNDS_TABLE} tr ON tr.{cst.ROUND_ID} = tt.{cst.ROUND_ID}
                JOIN {cst.TOURNAMENTS_TABLE} tn ON tn.{cst.TOURNAMENT_ID} = tr.{cst.TOURNAMENT_ID}
                JOIN {cst.TASK_NODES_TABLE} n ON n.{cst.TASK_ID}::text = tt.{cst.TASK_ID}::text
                WHERE tt.{cst.TASK_ID}::text = $1::text AND tn.{cst.TOURNAMENT_TYPE} = $5 AND n.{cst.HOTKEY} = $6
            )
        """
        seed_roles = sorted(role.value for role in ATTACHED_SEED_ROLES)
        return bool(
            await connection.fetchval(
                query,
                str(task_id),
                RoundType.KNOCKOUT.value,
                seed_roles,
                TaskType.GRPOTASK.value,
                TournamentType.TEXT.value,
                EMISSION_BURN_HOTKEY,
            )
        )


async def get_boss_round_winner_task_pairs(tournament_id: str, psql_db: PSQLDB) -> list[BossRoundTaskPair]:
    async with await psql_db.connection() as connection:
        query = """
            SELECT t.task_id, t.task_type, tourn.winner_hotkey, brst.general_task_id
            FROM tasks t
            JOIN tournament_tasks tt ON tt.task_id = t.task_id
            JOIN tournament_rounds tr ON tr.round_id = tt.round_id
            JOIN tournaments tourn ON tourn.tournament_id = tr.tournament_id
            JOIN boss_round_synced_tasks brst ON brst.tournament_task_id = t.task_id
            WHERE tr.tournament_id = $1 AND tr.is_final_round = true
        """
        results = await connection.fetch(query, tournament_id)
        return [
            BossRoundTaskPair(
                tournament_task_id=str(row["task_id"]),
                synthetic_task_id=str(row["general_task_id"]),
                winner_hotkey=row["winner_hotkey"],
                task_type=row["task_type"],
            )
            for row in results
        ]


async def get_task_scores_batch(task_ids: list[str], psql_db: PSQLDB) -> dict[str, list[TaskScore]]:
    """Fetch task scores for multiple tasks in a single query to avoid N+1 problem."""
    if not task_ids:
        return {}

    async with await psql_db.connection() as connection:
        # Convert task_ids to UUIDs for query
        query = f"""
            SELECT task_id, hotkey, test_loss, synth_loss, quality_score
            FROM {cst.TASK_NODES_TABLE}
            WHERE task_id = ANY($1::uuid[])
        """
        results = await connection.fetch(query, task_ids)

        # Group results by task_id
        task_scores = {}
        for row in results:
            task_id = str(row["task_id"])
            if task_id not in task_scores:
                task_scores[task_id] = []

            # Filter out NaN values
            test_loss = row["test_loss"]

            if test_loss is not None and not (isinstance(test_loss, float) and test_loss != test_loss):
                task_scores[task_id].append(
                    TaskScore(hotkey=row["hotkey"], test_loss=test_loss, synth_loss=test_loss, quality_score=row["quality_score"])
                )

        return task_scores
