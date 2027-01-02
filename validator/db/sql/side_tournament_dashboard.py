"""Read-only aggregates of the Cascade tournament for the public details endpoint (validator/side_tournament/dashboard.py).

Each query returns only what the dashboard shows: per round the number of questions of its test split and each entrant's
sum and count of per-question scores on it. Per-question vectors never leave the database."""

from asyncpg.connection import Connection

import validator.db.constants as cst
from validator.db.database import PSQLDB
from validator.side_tournament.stages import CASCADE_ROUND_NUMBERS


def _round_keys_filter(column: str) -> str:
    """A round (1, 2, 4); never the scan (0) or a gate set (>= 1000)."""
    rounds = ", ".join(str(n) for n in CASCADE_ROUND_NUMBERS)
    return f"{column} IN ({rounds})"


async def get_side_round_scores(tournament_id: str, psql_db: PSQLDB) -> list[dict]:
    """(round_number, hotkey, total, n): the sum and count of an entrant's per-question scores on a round's test split.
    The mean (total / n) is its test mean (the round score adds the stored term total, dashboard.cascade_details)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT round_number, hotkey, SUM(s) AS total, COUNT(s) AS n
            FROM {cst.SIDE_EVALS_TABLE}, UNNEST(example_scores) AS s
            WHERE tournament_id = $1 AND {_round_keys_filter("round_number")}
            GROUP BY 1, hotkey
            """,
            tournament_id,
        )
        return [dict(row) for row in rows]


async def get_side_round_question_counts(tournament_id: str, psql_db: PSQLDB) -> dict[int, int]:
    """round_number -> the number of questions in its test split's eval set."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT round_number, SUM(CARDINALITY(question_ids)) AS n
            FROM {cst.SIDE_EVAL_SETS_TABLE}
            WHERE tournament_id = $1 AND {_round_keys_filter("round_number")}
            GROUP BY 1
            """,
            tournament_id,
        )
        return {int(row["round_number"]): int(row["n"]) for row in rows}
