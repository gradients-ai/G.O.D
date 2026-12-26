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
    question_ids: list[str] | None = None,
    eval_set_fingerprint: str | None = None,
    test_set_sha256: str | None = None,
    run_fingerprint: str | None = None,
) -> None:
    await insert_side_evals(
        [
            dict(
                tournament_id=tournament_id,
                round_number=round_number,
                hotkey=hotkey,
                shard=shard,
                score=score,
                example_scores=example_scores,
                question_ids=question_ids,
                eval_set_fingerprint=eval_set_fingerprint,
                test_set_sha256=test_set_sha256,
                run_fingerprint=run_fingerprint,
            )
        ],
        psql_db,
    )


SIDE_EVAL_COLUMNS = (
    "tournament_id",
    "round_number",
    "hotkey",
    "shard",
    "score",
    "example_scores",
    "question_ids",
    "eval_set_fingerprint",
    "test_set_sha256",
    "run_fingerprint",
)


async def insert_side_evals(rows: list[dict], psql_db: PSQLDB) -> None:
    """Upsert side_evals rows (dicts with SIDE_EVAL_COLUMNS; the optional ones may be missing) in one transaction, so
    the shards of one model's eval are stored together or not at all."""
    if not rows:
        return
    optional = ("question_ids", "eval_set_fingerprint", "test_set_sha256", "run_fingerprint")
    values = [tuple(row.get(column) if column in optional else row[column] for column in SIDE_EVAL_COLUMNS) for row in rows]
    async with await psql_db.connection() as connection:
        connection: Connection
        async with connection.transaction():
            await connection.executemany(
                f"""
                INSERT INTO {cst.SIDE_EVALS_TABLE} ({", ".join(SIDE_EVAL_COLUMNS)})
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                ON CONFLICT (tournament_id, round_number, hotkey, shard)
                DO UPDATE SET score = EXCLUDED.score, example_scores = EXCLUDED.example_scores,
                    question_ids = EXCLUDED.question_ids, eval_set_fingerprint = EXCLUDED.eval_set_fingerprint,
                    test_set_sha256 = EXCLUDED.test_set_sha256, run_fingerprint = EXCLUDED.run_fingerprint,
                    created_at = NOW()
                """,
                values,
            )


async def record_side_round_eval_set(task_id: str, question_ids: list[str], test_set_sha256: str, psql_db: PSQLDB) -> bool:
    """Store a side round task's test question ids, in test file order, as shard 0 of its round's eval set. The tournament
    and round are the task's tournament round. False when the task is on no tournament round (nothing stored)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        result = await connection.execute(
            f"""
            INSERT INTO {cst.SIDE_EVAL_SETS_TABLE} (tournament_id, round_number, shard, task_id, question_ids, test_set_sha256)
            SELECT tt.{cst.TOURNAMENT_ID}, tr.{cst.ROUND_NUMBER}, 0, tt.{cst.TASK_ID}, $2, $3
            FROM {cst.TOURNAMENT_TASKS_TABLE} tt
            JOIN {cst.TOURNAMENT_ROUNDS_TABLE} tr ON tr.{cst.ROUND_ID} = tt.{cst.ROUND_ID}
            WHERE tt.{cst.TASK_ID}::TEXT = $1
            ON CONFLICT (tournament_id, round_number, shard)
            DO UPDATE SET task_id = EXCLUDED.task_id, question_ids = EXCLUDED.question_ids,
                test_set_sha256 = EXCLUDED.test_set_sha256, created_at = NOW()
            """,
            str(task_id),
            question_ids,
            test_set_sha256,
        )
        return not result.endswith(" 0")


async def replace_side_eval_sets(
    tournament_id: str,
    round_number: int,
    shards: list[list[str]],
    test_set_sha256: str,
    psql_db: PSQLDB,
    task_id: str | None = None,
) -> None:
    """Store a sharded eval set (shard i holds shards[i], in order), replacing any earlier plan of the round."""
    async with await psql_db.connection() as connection:
        connection: Connection
        async with connection.transaction():
            await connection.execute(
                f"DELETE FROM {cst.SIDE_EVAL_SETS_TABLE} WHERE tournament_id = $1 AND round_number = $2",
                tournament_id,
                round_number,
            )
            await connection.executemany(
                f"""
                INSERT INTO {cst.SIDE_EVAL_SETS_TABLE}
                    (tournament_id, round_number, shard, task_id, question_ids, test_set_sha256)
                VALUES ($1, $2, $3, $4::UUID, $5, $6)
                """,
                [
                    (tournament_id, round_number, shard, task_id, question_ids, test_set_sha256)
                    for shard, question_ids in enumerate(shards)
                ],
            )


async def get_side_eval_sets(tournament_id: str, round_number: int, psql_db: PSQLDB) -> list[dict]:
    """The round's eval set, one dict per shard (shard, task_id, question_ids, test_set_sha256), by shard."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT * FROM {cst.SIDE_EVAL_SETS_TABLE}
            WHERE tournament_id = $1 AND round_number = $2
            ORDER BY shard
            """,
            tournament_id,
            round_number,
        )
        return [dict(row) for row in rows]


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


# Sharded eval ledger (side_eval_shards): one row per (entrant, shard) holds the shard job's GPU reservation, its
# deployment id (re-attached after a restart) and, when it finished, its result. The reservation counts against the
# same EVAL_MAX_GPUS cap as task evals (tasks._ACTIVE_EVAL_GPUS_SUBQUERY has a branch for this table).
async def get_side_eval_shard(tournament_id: str, round_number: int, hotkey: str, shard: int, psql_db: PSQLDB) -> dict | None:
    async with await psql_db.connection() as connection:
        connection: Connection
        row = await connection.fetchrow(
            f"""
            SELECT * FROM {cst.SIDE_EVAL_SHARDS_TABLE}
            WHERE tournament_id = $1 AND round_number = $2 AND hotkey = $3 AND shard = $4
            """,
            tournament_id,
            round_number,
            hotkey,
            shard,
        )
        return dict(row) if row else None


async def reserve_side_eval_shard(
    tournament_id: str,
    round_number: int,
    hotkey: str,
    shard: int,
    gpu_count: int,
    revision: str,
    set_hash: str,
    dataset_url: str | None,
    psql_db: PSQLDB,
    force: bool = False,
) -> bool:
    """Take the shard's GPU reservation and mark it running (a new job: deployment id cleared, any older result dropped).
    False when it does not fit under the cap. force skips the cap check, for a job that is already live (re-attach)."""
    import validator.lifecycle.constants as lifecycle_cst
    from core.constants.network import NETUID
    from validator.db.sql.tasks import _ACTIVE_EVAL_GPUS_SUBQUERY

    async with await psql_db.connection() as connection:
        connection: Connection
        async with connection.transaction():
            await connection.execute("SELECT pg_advisory_xact_lock($1)", NETUID)
            if not force:
                active = await connection.fetchval(
                    _ACTIVE_EVAL_GPUS_SUBQUERY, NETUID, ["pending", "evaluating"], cst.PVP_STATUS_COMPLETE.value
                )
                if int(active or 0) + gpu_count > lifecycle_cst.EVAL_MAX_GPUS:
                    return False
            await connection.execute(
                f"""
                INSERT INTO {cst.SIDE_EVAL_SHARDS_TABLE}
                    (tournament_id, round_number, hotkey, shard, status, gpu_count, revision, set_hash, dataset_url)
                VALUES ($1, $2, $3, $4, 'running', $5, $6, $7, $8)
                ON CONFLICT (tournament_id, round_number, hotkey, shard) DO UPDATE
                SET status = 'running', gpu_count = $5, deployment_id = NULL, result = NULL,
                    revision = $6, set_hash = $7, dataset_url = $8, updated_at = NOW()
                """,
                tournament_id,
                round_number,
                hotkey,
                shard,
                gpu_count,
                revision,
                set_hash,
                dataset_url,
            )
            return True


async def hold_side_eval_shard(
    tournament_id: str, round_number: int, hotkey: str, shard: int, gpu_count: int, psql_db: PSQLDB
) -> None:
    """Re-take the reservation of a running shard that is being re-attached, keeping its deployment id (no cap check:
    the job is already live)."""
    from core.constants.network import NETUID

    async with await psql_db.connection() as connection:
        connection: Connection
        async with connection.transaction():
            await connection.execute("SELECT pg_advisory_xact_lock($1)", NETUID)
            await connection.execute(
                f"""
                UPDATE {cst.SIDE_EVAL_SHARDS_TABLE} SET gpu_count = $5, updated_at = NOW()
                WHERE tournament_id = $1 AND round_number = $2 AND hotkey = $3 AND shard = $4 AND status = 'running'
                """,
                tournament_id,
                round_number,
                hotkey,
                shard,
                gpu_count,
            )


async def set_side_eval_shard_deployment(
    tournament_id: str, round_number: int, hotkey: str, shard: int, deployment_id: str | None, psql_db: PSQLDB
) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            UPDATE {cst.SIDE_EVAL_SHARDS_TABLE} SET deployment_id = $5, updated_at = NOW()
            WHERE tournament_id = $1 AND round_number = $2 AND hotkey = $3 AND shard = $4
            """,
            tournament_id,
            round_number,
            hotkey,
            shard,
            deployment_id,
        )


async def release_side_eval_shard(
    tournament_id: str, round_number: int, hotkey: str, shard: int, psql_db: PSQLDB, result: dict | None = None
) -> None:
    """Release the shard's reservation. With a result the shard is done (never re-run for the same revision and plan);
    without one the row is dropped, so the next run starts the job afresh."""
    async with await psql_db.connection() as connection:
        connection: Connection
        if result is None:
            await connection.execute(
                f"""
                DELETE FROM {cst.SIDE_EVAL_SHARDS_TABLE}
                WHERE tournament_id = $1 AND round_number = $2 AND hotkey = $3 AND shard = $4
                """,
                tournament_id,
                round_number,
                hotkey,
                shard,
            )
            return
        await connection.execute(
            f"""
            UPDATE {cst.SIDE_EVAL_SHARDS_TABLE}
            SET status = 'done', gpu_count = NULL, deployment_id = NULL, result = $5::jsonb, updated_at = NOW()
            WHERE tournament_id = $1 AND round_number = $2 AND hotkey = $3 AND shard = $4
            """,
            tournament_id,
            round_number,
            hotkey,
            shard,
            json.dumps(result),
        )


# --- Final and verdict (validator/side_tournament/final.py) -------------------------------------------------------------
SIDE_FINAL_CANDIDATES_TABLE = "side_final_candidates"
SIDE_FINAL_VERDICTS_TABLE = "side_final_verdicts"
SIDE_PAYOUTS_TABLE = "side_payouts"


async def insert_side_final_candidates(tournament_id: str, rows: list[dict], psql_db: PSQLDB) -> None:
    """One row per finalist (hotkey, repo, lower_bound, beats_boss); a row already there is kept as it is."""
    async with await psql_db.connection() as connection:
        connection: Connection
        async with connection.transaction():
            for row in rows:
                await connection.execute(
                    f"""
                    INSERT INTO {SIDE_FINAL_CANDIDATES_TABLE} (tournament_id, hotkey, repo, lower_bound, beats_boss)
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT (tournament_id, hotkey) DO NOTHING
                    """,
                    tournament_id,
                    row["hotkey"],
                    row["repo"],
                    row["lower_bound"],
                    row["beats_boss"],
                )


async def get_side_final_candidates(tournament_id: str, psql_db: PSQLDB) -> list[dict]:
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"SELECT * FROM {SIDE_FINAL_CANDIDATES_TABLE} WHERE tournament_id = $1 ORDER BY lower_bound DESC, hotkey",
            tournament_id,
        )
        return [dict(row) for row in rows]


async def update_side_final_gates(tournament_id: str, hotkey: str, passed: bool, gates: dict, psql_db: PSQLDB) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            UPDATE {SIDE_FINAL_CANDIDATES_TABLE} SET gates_passed = $3, gates = $4::JSONB
            WHERE tournament_id = $1 AND hotkey = $2
            """,
            tournament_id,
            hotkey,
            passed,
            json.dumps(gates),
        )


async def get_side_final_verdict(tournament_id: str, psql_db: PSQLDB) -> dict | None:
    async with await psql_db.connection() as connection:
        connection: Connection
        row = await connection.fetchrow(f"SELECT * FROM {SIDE_FINAL_VERDICTS_TABLE} WHERE tournament_id = $1", tournament_id)
        return dict(row) if row else None


async def record_side_final_verdict(
    tournament_id: str,
    winner_hotkey: str | None,
    verdict_text: str,
    payouts: list[tuple[int, str, float]],
    champion_hotkey: str,
    champion_tournament_id: str,
    week_one: bool,
    psql_db: PSQLDB,
) -> bool:
    """Store the verdict, the champion it leaves (the next edition's boss) and its payout rows (place, hotkey, amount), in one
    transaction. False when a verdict is already recorded (nothing is written then)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        async with connection.transaction():
            result = await connection.execute(
                f"""
                INSERT INTO {SIDE_FINAL_VERDICTS_TABLE}
                    (tournament_id, winner_hotkey, boss_holds, verdict_text, week_one, champion_hotkey, champion_tournament_id)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (tournament_id) DO NOTHING
                """,
                tournament_id,
                winner_hotkey,
                winner_hotkey is None,
                verdict_text,
                week_one,
                champion_hotkey,
                champion_tournament_id,
            )
            if result != "INSERT 0 1":
                return False
            for place, hotkey, amount in payouts:
                await connection.execute(
                    f"""
                    INSERT INTO {SIDE_PAYOUTS_TABLE} (tournament_id, place, hotkey, amount) VALUES ($1, $2, $3, $4)
                    ON CONFLICT (tournament_id, place) DO NOTHING
                    """,
                    tournament_id,
                    place,
                    hotkey,
                    amount,
                )
            return True


async def get_previous_side_champion(tournament_id: str, psql_db: PSQLDB) -> dict | None:
    """The champion left by the latest verdict of an affine answers tournament created before this one (champion_hotkey,
    champion_tournament_id, tournament_id of that verdict); None when there is none (week 1: no boss yet)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        row = await connection.fetchrow(
            f"""
            SELECT v.tournament_id, v.champion_hotkey, v.champion_tournament_id
            FROM {SIDE_FINAL_VERDICTS_TABLE} v
            JOIN {cst.TOURNAMENTS_TABLE} t ON t.{cst.TOURNAMENT_ID} = v.tournament_id
            WHERE v.tournament_id <> $1 AND v.champion_hotkey IS NOT NULL
              AND t.{cst.CREATED_AT} < (SELECT {cst.CREATED_AT} FROM {cst.TOURNAMENTS_TABLE} WHERE {cst.TOURNAMENT_ID} = $1)
            ORDER BY t.{cst.CREATED_AT} DESC
            LIMIT 1
            """,
            tournament_id,
        )
        return dict(row) if row else None


async def get_side_payouts(tournament_id: str, psql_db: PSQLDB) -> list[dict]:
    """The payout rows of a verdict, 1st then 2nd. Nothing reads them into weights yet (see final.SIDE_PRIZE_SHARE)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"SELECT * FROM {SIDE_PAYOUTS_TABLE} WHERE tournament_id = $1 ORDER BY place", tournament_id
        )
        return [dict(row) for row in rows]


# --- Side tournament driver (validator/side_tournament/driver.py) -------------------------------------------------------


async def mark_side_submission_cleaned(
    tournament_id: str, hotkey: str, rows_dropped_pool: int, rows_dropped_clean: int, psql_db: PSQLDB
) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            UPDATE {cst.SIDE_SUBMISSIONS_TABLE}
            SET cleaned_at = NOW(), rows_dropped_pool = $3, rows_dropped_clean = $4
            WHERE tournament_id = $1 AND hotkey = $2
            """,
            tournament_id,
            hotkey,
            rows_dropped_pool,
            rows_dropped_clean,
        )


async def mark_side_submission_scanned(tournament_id: str, hotkey: str, rows_dropped_scan: int, psql_db: PSQLDB) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            UPDATE {cst.SIDE_SUBMISSIONS_TABLE}
            SET scanned_at = NOW(), rows_dropped_scan = $3
            WHERE tournament_id = $1 AND hotkey = $2
            """,
            tournament_id,
            hotkey,
            rows_dropped_scan,
        )


async def record_side_copy_check(tournament_id: str, results: dict[str, dict], holds: dict[str, str], psql_db: PSQLDB) -> None:
    """Store the copy check's result for every checked miner (hotkey -> JSON-able dict) and mark it run, in one transaction.
    holds (hotkey -> reason) sets code_review = needs_review with that reason, only where the code review passed the miner
    ('clean'): a hold or an operator's decision of the review is never overwritten."""
    async with await psql_db.connection() as connection:
        connection: Connection
        async with connection.transaction():
            for hotkey, result in results.items():
                await connection.execute(
                    f"""
                    UPDATE {cst.SIDE_SUBMISSIONS_TABLE} SET copy_checked_at = NOW(), copy_check = $3::JSONB
                    WHERE tournament_id = $1 AND hotkey = $2
                    """,
                    tournament_id,
                    hotkey,
                    json.dumps(result),
                )
            for hotkey, reason in holds.items():
                await connection.execute(
                    f"""
                    UPDATE {cst.SIDE_SUBMISSIONS_TABLE} SET code_review = 'needs_review', code_review_reason = $3
                    WHERE tournament_id = $1 AND hotkey = $2 AND code_review = 'clean'
                    """,
                    tournament_id,
                    hotkey,
                    reason,
                )


async def get_side_pool_drawn_at(tournament_id: str, psql_db: PSQLDB):
    """When the pool was drawn (None when it has not been)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        return await connection.fetchval(
            f"SELECT MIN(created_at) FROM {cst.SIDE_POOL_TABLE} WHERE tournament_id = $1", tournament_id
        )


async def get_side_round_evaluated_at(tournament_id: str, round_number: int, psql_db: PSQLDB):
    """When the round's evals were first stored (None when they have not been): the start of the stage after it."""
    async with await psql_db.connection() as connection:
        connection: Connection
        return await connection.fetchval(
            f"SELECT MIN(created_at) FROM {cst.SIDE_EVALS_TABLE} WHERE tournament_id = $1 AND round_number = $2",
            tournament_id,
            round_number,
        )


async def is_side_final_task(task_id: str, final_round_number: int, psql_db: PSQLDB) -> bool:
    """Whether the task is the final's (the given round of an affine answers tournament). The lifecycle does not evaluate
    it: validator/side_tournament/final.py evaluates the final itself, sharded."""
    async with await psql_db.connection() as connection:
        connection: Connection
        return bool(
            await connection.fetchval(
                f"""
                SELECT EXISTS (
                    SELECT 1
                    FROM {cst.TOURNAMENT_TASKS_TABLE} tt
                    JOIN {cst.TOURNAMENT_ROUNDS_TABLE} tr ON tr.{cst.ROUND_ID} = tt.{cst.ROUND_ID}
                    JOIN {cst.TOURNAMENTS_TABLE} t ON t.{cst.TOURNAMENT_ID} = tt.{cst.TOURNAMENT_ID}
                    WHERE tt.{cst.TASK_ID}::TEXT = $1
                      AND tr.{cst.ROUND_NUMBER} = $2
                      AND t.{cst.TOURNAMENT_TYPE} = 'affine_answers'
                )
                """,
                str(task_id),
                final_round_number,
            )
        )
