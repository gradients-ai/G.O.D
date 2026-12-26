"""SQL for quant_general_draws: the corpus documents each general compression task drew."""

from uuid import UUID

from asyncpg.connection import Connection

import validator.db.constants as cst
from validator.db.database import PSQLDB


async def get_used_document_hashes(psql_db: PSQLDB, exclude_task_id: UUID | None = None) -> set[str]:
    """Every document hash an earlier draw took. A task's own row is left out, so a prep retry may draw its documents again."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT DISTINCT unnest({cst.QUANT_GENERAL_DRAW_DOCUMENT_HASHES}) AS document_hash
            FROM {cst.QUANT_GENERAL_DRAWS_TABLE}
            WHERE $1::uuid IS NULL OR {cst.TASK_ID} <> $1
            """,
            exclude_task_id,
        )
    return {row["document_hash"] for row in rows}


async def record_general_draw(task_id: UUID, ds: str, document_hashes: list[str], psql_db: PSQLDB) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            INSERT INTO {cst.QUANT_GENERAL_DRAWS_TABLE}
                ({cst.TASK_ID}, {cst.QUANT_GENERAL_DRAW_DS}, {cst.QUANT_GENERAL_DRAW_DOCUMENT_HASHES})
            VALUES ($1, $2, $3)
            ON CONFLICT ({cst.TASK_ID}) DO UPDATE SET
                {cst.QUANT_GENERAL_DRAW_DS} = EXCLUDED.{cst.QUANT_GENERAL_DRAW_DS},
                {cst.QUANT_GENERAL_DRAW_DOCUMENT_HASHES} = EXCLUDED.{cst.QUANT_GENERAL_DRAW_DOCUMENT_HASHES}
            """,
            task_id,
            ds,
            document_hashes,
        )
