import json

from asyncpg.connection import Connection

import validator.db.constants as cst
from validator.db.database import PSQLDB


POOL_SPLITS = ("r1", "r2", "r3", "final", "spare")


async def insert_side_submission(
    tournament_id: str,
    hotkey: str,
    repo: str,
    commit_hash: str,
    answers_sha256: str,
    psql_db: PSQLDB,
    answers_url: str | None = None,
) -> bool:
    """Record an entrant's committed hash. False when the entrant already committed (the first commit stands)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        result = await connection.execute(
            f"""
            INSERT INTO {cst.SIDE_SUBMISSIONS_TABLE} (tournament_id, hotkey, repo, commit_hash, answers_sha256, answers_url)
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (tournament_id, hotkey) DO NOTHING
            """,
            tournament_id,
            hotkey,
            repo,
            commit_hash,
            answers_sha256,
            answers_url,
        )
        return result.endswith(" 1")


async def update_side_submission_url(tournament_id: str, hotkey: str, answers_url: str, psql_db: PSQLDB) -> None:
    """The url is not bound by the committed hash; let the entrant move the file until it is revealed."""
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            UPDATE {cst.SIDE_SUBMISSIONS_TABLE} SET answers_url = $3
            WHERE tournament_id = $1 AND hotkey = $2 AND revealed_at IS NULL AND rejected_at IS NULL
            """,
            tournament_id,
            hotkey,
            answers_url,
        )


async def mark_side_submission_rejected(tournament_id: str, hotkey: str, reason: str, psql_db: PSQLDB) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            UPDATE {cst.SIDE_SUBMISSIONS_TABLE} SET rejected_reason = $3, rejected_at = NOW()
            WHERE tournament_id = $1 AND hotkey = $2
            """,
            tournament_id,
            hotkey,
            reason[:500],
        )


async def mark_side_submission_revealed(
    tournament_id: str,
    hotkey: str,
    answers_object_key: str,
    rows_submitted: int,
    rows_dropped_pool: int,
    rows_dropped_scan: int,
    rows_dropped_clean: int,
    psql_db: PSQLDB,
) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            UPDATE {cst.SIDE_SUBMISSIONS_TABLE}
            SET answers_object_key = $3, revealed_at = NOW(), rows_submitted = $4,
                rows_dropped_pool = $5, rows_dropped_scan = $6, rows_dropped_clean = $7
            WHERE tournament_id = $1 AND hotkey = $2
            """,
            tournament_id,
            hotkey,
            answers_object_key,
            rows_submitted,
            rows_dropped_pool,
            rows_dropped_scan,
            rows_dropped_clean,
        )


async def get_side_submissions(tournament_id: str, psql_db: PSQLDB) -> list[dict]:
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"SELECT * FROM {cst.SIDE_SUBMISSIONS_TABLE} WHERE tournament_id = $1 ORDER BY committed_at, hotkey",
            tournament_id,
        )
        return [dict(row) for row in rows]


async def get_side_submission(tournament_id: str, hotkey: str, psql_db: PSQLDB) -> dict | None:
    async with await psql_db.connection() as connection:
        connection: Connection
        row = await connection.fetchrow(
            f"SELECT * FROM {cst.SIDE_SUBMISSIONS_TABLE} WHERE tournament_id = $1 AND hotkey = $2",
            tournament_id,
            hotkey,
        )
        return dict(row) if row else None


async def insert_side_pool(tournament_id: str, seed: str, build_id: int, rows: list[tuple[str, str]], psql_db: PSQLDB) -> None:
    """Store the drawn pool; rows are (question_id, split). Existing questions are kept."""
    for _, split in rows:
        if split not in POOL_SPLITS:
            raise ValueError(f"Unknown pool split {split!r}")
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.executemany(
            f"""
            INSERT INTO {cst.SIDE_POOL_TABLE} (tournament_id, question_id, seed, build_id, split)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (tournament_id, question_id) DO NOTHING
            """,
            [(tournament_id, question_id, seed, build_id, split) for question_id, split in rows],
        )


async def get_side_pool(tournament_id: str, psql_db: PSQLDB, split: str | None = None) -> list[dict]:
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT * FROM {cst.SIDE_POOL_TABLE}
            WHERE tournament_id = $1 AND ($2::TEXT IS NULL OR split = $2)
            ORDER BY question_id
            """,
            tournament_id,
            split,
        )
        return [dict(row) for row in rows]


async def get_side_round_pool_for_task(task_id: str, psql_db: PSQLDB) -> tuple[int, list[dict]] | None:
    """(round number, every pool row of its tournament) for a task registered on a side tournament round; None when the
    task is on no tournament round yet. The rows are dicts with question_id, split and build_id, ordered by question id."""
    async with await psql_db.connection() as connection:
        connection: Connection
        round_row = await connection.fetchrow(
            f"""
            SELECT tt.{cst.TOURNAMENT_ID}, tr.{cst.ROUND_NUMBER}
            FROM {cst.TOURNAMENT_TASKS_TABLE} tt
            JOIN {cst.TOURNAMENT_ROUNDS_TABLE} tr ON tr.{cst.ROUND_ID} = tt.{cst.ROUND_ID}
            WHERE tt.{cst.TASK_ID}::TEXT = $1
            """,
            str(task_id),
        )
        if round_row is None:
            return None
        rows = await connection.fetch(
            f"""
            SELECT question_id, split, build_id FROM {cst.SIDE_POOL_TABLE}
            WHERE tournament_id = $1
            ORDER BY question_id
            """,
            round_row[cst.TOURNAMENT_ID],
        )
        return round_row[cst.ROUND_NUMBER], [dict(row) for row in rows]


async def insert_side_eval(
    tournament_id: str,
    round_number: int,
    hotkey: str,
    score: float,
    example_scores: list[float],
    psql_db: PSQLDB,
    shard: int = 0,
) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            INSERT INTO {cst.SIDE_EVALS_TABLE} (tournament_id, round_number, hotkey, shard, score, example_scores)
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (tournament_id, round_number, hotkey, shard)
            DO UPDATE SET score = EXCLUDED.score, example_scores = EXCLUDED.example_scores
            """,
            tournament_id,
            round_number,
            hotkey,
            shard,
            score,
            example_scores,
        )


async def get_side_evals(tournament_id: str, round_number: int, psql_db: PSQLDB) -> list[dict]:
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT * FROM {cst.SIDE_EVALS_TABLE}
            WHERE tournament_id = $1 AND round_number = $2
            ORDER BY hotkey, shard
            """,
            tournament_id,
            round_number,
        )
        return [dict(row) for row in rows]


async def insert_side_benchmark(
    tournament_id: str,
    hotkey: str,
    benchmark: str,
    score: float,
    psql_db: PSQLDB,
    run_index: int = 0,
    item_scores: list[float] | None = None,
    details: dict | None = None,
) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            INSERT INTO {cst.SIDE_BENCHMARKS_TABLE}
                (tournament_id, hotkey, benchmark, run_index, score, item_scores, details)
            VALUES ($1, $2, $3, $4, $5, $6, $7::JSONB)
            ON CONFLICT (tournament_id, hotkey, benchmark, run_index)
            DO UPDATE SET score = EXCLUDED.score, item_scores = EXCLUDED.item_scores, details = EXCLUDED.details
            """,
            tournament_id,
            hotkey,
            benchmark,
            run_index,
            score,
            item_scores,
            json.dumps(details) if details is not None else None,
        )


async def get_side_benchmarks(tournament_id: str, psql_db: PSQLDB, benchmark: str | None = None) -> list[dict]:
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT * FROM {cst.SIDE_BENCHMARKS_TABLE}
            WHERE tournament_id = $1 AND ($2::TEXT IS NULL OR benchmark = $2)
            ORDER BY benchmark, hotkey, run_index
            """,
            tournament_id,
            benchmark,
        )
        return [dict(row) for row in rows]


async def update_side_submission_code_review(
    tournament_id: str, hotkey: str, status: str, reason: str | None, psql_db: PSQLDB
) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        result = await connection.execute(
            f"""
            UPDATE {cst.SIDE_SUBMISSIONS_TABLE}
            SET code_review = $3, code_review_reason = $4
            WHERE tournament_id = $1 AND hotkey = $2
            """,
            tournament_id,
            hotkey,
            status,
            reason,
        )
    if result != "UPDATE 1":
        raise RuntimeError(f"Failed to persist code_review={status} for side submission {hotkey} in {tournament_id}")
