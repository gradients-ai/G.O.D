"""Read-only aggregates of the Cascade tournament for the public details endpoint (validator/side_tournament/dashboard.py).

Each query returns only what the dashboard shows: per round (and its top-ups) the number of questions and each entrant's mean
score. Per-question vectors never leave the database."""

from asyncpg.connection import Connection

import validator.db.constants as cst
from validator.db.database import PSQLDB
from validator.side_tournament.stages import CASCADE_ROUND_NUMBERS
from validator.side_tournament.stages import EXTENSION_KEY_BASE


def _round_keys_filter(column: str) -> str:
    """A round (1, 2, 4) or one of its top-ups (round * 100 + 1..99); never the scan (0) or a gate set (>= 1000)."""
    rounds = ", ".join(str(n) for n in CASCADE_ROUND_NUMBERS)
    return f"({column} IN ({rounds}) OR ({column} / {EXTENSION_KEY_BASE} IN ({rounds}) AND {column} % {EXTENSION_KEY_BASE} > 0))"


async def get_side_round_scores(tournament_id: str, psql_db: PSQLDB) -> list[dict]:
    """(round_number, hotkey, total, n): the sum and count of an entrant's per-question scores on a round, its top-ups
    folded into the round. The mean (total / n) is the round's ranking mean on every question it was scored on."""
    key = f"CASE WHEN round_number >= {EXTENSION_KEY_BASE} THEN round_number / {EXTENSION_KEY_BASE} ELSE round_number END"
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT {key} AS round_number, hotkey, SUM(s) AS total, COUNT(s) AS n
            FROM {cst.SIDE_EVALS_TABLE}, UNNEST(example_scores) AS s
            WHERE tournament_id = $1 AND {_round_keys_filter("round_number")}
            GROUP BY 1, hotkey
            """,
            tournament_id,
        )
        return [dict(row) for row in rows]


async def get_side_round_question_counts(tournament_id: str, psql_db: PSQLDB) -> dict[int, int]:
    """round_number -> the number of questions in its eval set, its top-ups included."""
    key = f"CASE WHEN round_number >= {EXTENSION_KEY_BASE} THEN round_number / {EXTENSION_KEY_BASE} ELSE round_number END"
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT {key} AS round_number, SUM(CARDINALITY(question_ids)) AS n
            FROM {cst.SIDE_EVAL_SETS_TABLE}
            WHERE tournament_id = $1 AND {_round_keys_filter("round_number")}
            GROUP BY 1
            """,
            tournament_id,
        )
        return {int(row["round_number"]): int(row["n"]) for row in rows}
