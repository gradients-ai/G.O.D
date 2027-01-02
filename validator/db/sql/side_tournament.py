import json

from asyncpg.connection import Connection

import validator.db.constants as cst
from validator.db.database import PSQLDB
from validator.evaluation.errors import EvaluationRetryableError
from validator.side_tournament.stages import DEFAULT_STAGE
from validator.side_tournament.stages import POOL_SPLITS
from validator.side_tournament.stages import SIDE_FINAL_ROUND_NUMBER
from validator.side_tournament.stages import as_stage
from validator.side_tournament.stages import round_split_name


def _stage(stage) -> str:
    """A stage name for the stage columns; raises stages.UnknownStageError (a ValueError) for anything else."""
    return as_stage(stage).value


async def insert_side_submission(
    tournament_id: str,
    hotkey: str,
    repo: str,
    commit_hash: str,
    answers_sha256: str | None,
    psql_db: PSQLDB,
    answers_url: str | None = None,
    stage_answers: dict[str, dict] | None = None,
    coldkey: str | None = None,
    ip: str | None = None,
) -> bool:
    """Record an entrant's committed hash. False when the entrant already committed (the first commit stands).

    coldkey and ip: the entrant's node as the metagraph has it at commit, stored with the entry for enrolment's dedup.

    Single-stage entry: answers_sha256 (and answers_url) on side_submissions. Cascade entry: stage_answers maps each stage
    to {"answers_sha256", "answers_url", optional "commit_hash": the stage's own commit of the repo} and is stored in
    side_submission_answers, in the same transaction as the entry (answers_sha256 may then be None). The per-stage rows
    are written only with a new entry: the first commit stands."""
    if stage_answers is not None:
        return await _insert_cascade_submission(
            tournament_id, hotkey, repo, commit_hash, answers_sha256, stage_answers, psql_db, coldkey=coldkey, ip=ip
        )
    async with await psql_db.connection() as connection:
        connection: Connection
        result = await connection.execute(
            f"""
            INSERT INTO {cst.SIDE_SUBMISSIONS_TABLE}
                (tournament_id, hotkey, repo, commit_hash, answers_sha256, answers_url, coldkey, ip)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ON CONFLICT (tournament_id, hotkey) DO NOTHING
            """,
            tournament_id,
            hotkey,
            repo,
            commit_hash,
            answers_sha256,
            answers_url,
            coldkey,
            ip,
        )
        return result.endswith(" 1")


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


async def insert_side_pool(
    tournament_id: str,
    seed: str,
    build_id: int | None,
    rows: list[tuple[str, str]],
    psql_db: PSQLDB,
    stage: str = DEFAULT_STAGE.value,
    source_ref: str | None = None,
    pool_excluded_sha256: str | None = None,
    candidates_sha256: str | None = None,
) -> None:
    """Store a drawn pool; rows are (question_id, split). Existing questions of the stage are kept.

    stage: the pool's stage (default 'maths': the single-stage pool). build_id is the Affine build a maths pool was drawn
    from (None for IF and code); source_ref names the frozen stage file set an IF or code pool was drawn from;
    pool_excluded_sha256 is pool.excluded_ids_sha256 of the ids the draw left out, candidates_sha256
    pool.candidate_ids_sha256 of the questions it drew from."""
    stage = _stage(stage)
    for _, split in rows:
        if split not in POOL_SPLITS:
            raise ValueError(f"Unknown pool split {split!r}")
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.executemany(
            f"""
            INSERT INTO {cst.SIDE_POOL_TABLE}
                (tournament_id, question_id, seed, build_id, split, stage, source_ref, pool_excluded_sha256,
                 candidates_sha256)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            ON CONFLICT (tournament_id, stage, question_id) DO NOTHING
            """,
            [
                (tournament_id, question_id, seed, build_id, split, stage, source_ref, pool_excluded_sha256, candidates_sha256)
                for question_id, split in rows
            ],
        )


async def get_side_pool_seeds(tournament_id: str, psql_db: PSQLDB) -> list[dict]:
    """Per stage of the tournament's pool: its seed, build_id, source_ref, pool_excluded_sha256, candidates_sha256 and
    the number of questions per split, by stage name. Secret until the tournament is completed (the public endpoint checks)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT stage, seed, build_id, source_ref, pool_excluded_sha256, candidates_sha256, split, COUNT(*) AS n
            FROM {cst.SIDE_POOL_TABLE}
            WHERE tournament_id = $1
            GROUP BY stage, seed, build_id, source_ref, pool_excluded_sha256, candidates_sha256, split
            ORDER BY stage, split
            """,
            tournament_id,
        )
    out: dict[str, dict] = {}
    for row in rows:
        item = out.setdefault(
            row["stage"],
            dict(stage=row["stage"], seed=row["seed"], build_id=row["build_id"], source_ref=row["source_ref"],
                 pool_excluded_sha256=row["pool_excluded_sha256"], candidates_sha256=row["candidates_sha256"],
                 split_sizes={}),
        )  # fmt: skip
        item["split_sizes"][row["split"]] = int(row["n"])
    return list(out.values())


async def get_side_pool(tournament_id: str, psql_db: PSQLDB, split: str | None = None, stage: str | None = None) -> list[dict]:
    """The tournament's pool rows, by question id; split and stage filter them (stage None: every stage's rows, which in
    a cascade mixes question sets: pass the stage)."""
    stage = _stage(stage) if stage is not None else None
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT * FROM {cst.SIDE_POOL_TABLE}
            WHERE tournament_id = $1 AND ($2::TEXT IS NULL OR split = $2) AND ($3::TEXT IS NULL OR stage = $3)
            ORDER BY question_id, stage
            """,
            tournament_id,
            split,
            stage,
        )
        return [dict(row) for row in rows]


async def get_side_round_number_for_task(task_id: str, psql_db: PSQLDB) -> int | None:
    """The round number of the tournament round a task is registered on; None when it is on none."""
    async with await psql_db.connection() as connection:
        connection: Connection
        return await connection.fetchval(
            f"""
            SELECT tr.{cst.ROUND_NUMBER}
            FROM {cst.TOURNAMENT_TASKS_TABLE} tt
            JOIN {cst.TOURNAMENT_ROUNDS_TABLE} tr ON tr.{cst.ROUND_ID} = tt.{cst.ROUND_ID}
            WHERE tt.{cst.TASK_ID}::TEXT = $1
            """,
            str(task_id),
        )


async def get_side_round_pool_for_task(task_id: str, psql_db: PSQLDB) -> tuple[int, list[dict]] | None:
    """(round number, the pool rows of the stage whose pool holds the round's split) for a task registered on a side
    tournament round; None when the task is on no tournament round yet. Single-stage tournaments have one stage (maths),
    so that is every pool row. The rows are dicts with question_id, split, build_id, stage, source_ref and seed (the
    maths and code stages' rule draw reads it, stage_rules.py), ordered by
    question id; another stage's rows are never returned (no rows when no stage holds the round's split)."""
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
            SELECT question_id, split, build_id, stage, source_ref, seed FROM {cst.SIDE_POOL_TABLE}
            WHERE tournament_id = $1
              AND stage IN (SELECT stage FROM {cst.SIDE_POOL_TABLE} WHERE tournament_id = $1 AND split = $2)
            ORDER BY question_id, stage
            """,
            round_row[cst.TOURNAMENT_ID],
            round_split_name(round_row[cst.ROUND_NUMBER]),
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


async def get_first_side_eval_keys(
    hotkey: str,
    test_set_sha256: str,
    round_numbers: list[int],
    psql_db: PSQLDB,
    exclude_tournament_id: str | None = None,
    limit: int = 5,
) -> list[tuple[str, int]]:
    """(tournament_id, round_number) of the stored evals of hotkey on a set with this hash under one of round_numbers, in
    any tournament but exclude_tournament_id: the earliest first (by the first shard's created_at), at most limit."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT tournament_id, round_number FROM {cst.SIDE_EVALS_TABLE}
            WHERE hotkey = $1 AND test_set_sha256 = $2 AND round_number = ANY($3::INT[])
              AND ($4::TEXT IS NULL OR tournament_id <> $4)
            GROUP BY tournament_id, round_number
            ORDER BY MIN(created_at), tournament_id, round_number
            LIMIT $5
            """,
            hotkey,
            test_set_sha256,
            list(round_numbers),
            exclude_tournament_id,
            limit,
        )
        return [(row["tournament_id"], row["round_number"]) for row in rows]


async def insert_side_benchmark(
    tournament_id: str,
    hotkey: str,
    benchmark: str,
    score: float,
    psql_db: PSQLDB,
    run_index: int = 0,
    item_scores: list[float | None] | None = None,
    details: dict | None = None,
    round_number: int = SIDE_FINAL_ROUND_NUMBER,
    replace: bool = True,
) -> None:
    """One benchmark run of a model in a round (the final by default). item_scores may hold None (an item not scored).
    replace False: a stored row of the same key is kept (the insert does nothing)."""
    on_conflict = (
        "DO UPDATE SET score = EXCLUDED.score, item_scores = EXCLUDED.item_scores, details = EXCLUDED.details"
        if replace
        else "DO NOTHING"
    )
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            INSERT INTO {cst.SIDE_BENCHMARKS_TABLE}
                (tournament_id, round_number, hotkey, benchmark, run_index, score, item_scores, details)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8::JSONB)
            ON CONFLICT (tournament_id, round_number, hotkey, benchmark, run_index)
            {on_conflict}
            """,
            tournament_id,
            round_number,
            hotkey,
            benchmark,
            run_index,
            score,
            item_scores,
            json.dumps(details) if details is not None else None,
        )


async def get_side_benchmarks(
    tournament_id: str, psql_db: PSQLDB, benchmark: str | None = None, round_number: int | None = None
) -> list[dict]:
    """A tournament's benchmark runs, of every round unless round_number is given. details is decoded."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT * FROM {cst.SIDE_BENCHMARKS_TABLE}
            WHERE tournament_id = $1 AND ($2::TEXT IS NULL OR benchmark = $2) AND ($3::SMALLINT IS NULL OR round_number = $3)
            ORDER BY benchmark, round_number, hotkey, run_index
            """,
            tournament_id,
            benchmark,
            round_number,
        )
        out = []
        for row in rows:
            item = dict(row)
            if isinstance(item.get("details"), str):
                item["details"] = json.loads(item["details"])
            out.append(item)
        return out


async def delete_side_benchmarks(
    tournament_id: str, benchmark: str, psql_db: PSQLDB, round_number: int | None = None, hotkey: str | None = None
) -> int:
    """Delete a tournament's rows of one benchmark (of one round and one model when given); the number deleted."""
    async with await psql_db.connection() as connection:
        connection: Connection
        status = await connection.execute(
            f"""
            DELETE FROM {cst.SIDE_BENCHMARKS_TABLE}
            WHERE tournament_id = $1 AND benchmark = $2 AND ($3::SMALLINT IS NULL OR round_number = $3)
                AND ($4::TEXT IS NULL OR hotkey = $4)
            """,
            tournament_id,
            benchmark,
            round_number,
            hotkey,
        )
        return int(status.split()[-1]) if status else 0


async def claim_side_benchmark_lease(
    tournament_id: str, round_number: int, hotkey: str, benchmark: str, token: str, stale_s: float, psql_db: PSQLDB
) -> bool:
    """Take the lease row (side_benchmarks, benchmark = the lease's name) for token: True when it was free, already
    token's, or its holder stopped renewing it stale_s ago (a validator restart). One statement, so two claimants never
    both get it."""
    async with await psql_db.connection() as connection:
        connection: Connection
        row = await connection.fetchrow(
            f"""
            INSERT INTO {cst.SIDE_BENCHMARKS_TABLE} (tournament_id, round_number, hotkey, benchmark, run_index, score, details)
            VALUES ($1, $2, $3, $4, 0, 0.0, jsonb_build_object('token', $5::TEXT, 'renewed_at', NOW()))
            ON CONFLICT (tournament_id, round_number, hotkey, benchmark, run_index) DO UPDATE
            SET details = EXCLUDED.details
            WHERE {cst.SIDE_BENCHMARKS_TABLE}.details->>'token' = $5::TEXT
               OR {cst.SIDE_BENCHMARKS_TABLE}.details->>'token' IS NULL
               OR ({cst.SIDE_BENCHMARKS_TABLE}.details->>'renewed_at')::TIMESTAMPTZ < NOW() - make_interval(secs => $6)
            RETURNING 1
            """,
            tournament_id,
            round_number,
            hotkey,
            benchmark,
            token,
            float(stale_s),
        )
        return row is not None


async def renew_side_benchmark_lease(
    tournament_id: str, round_number: int, hotkey: str, benchmark: str, token: str, psql_db: PSQLDB
) -> bool:
    """Renew token's lease; False when it is no longer token's."""
    async with await psql_db.connection() as connection:
        connection: Connection
        status = await connection.execute(
            f"""
            UPDATE {cst.SIDE_BENCHMARKS_TABLE}
            SET details = jsonb_build_object('token', $5::TEXT, 'renewed_at', NOW())
            WHERE tournament_id = $1 AND round_number = $2 AND hotkey = $3 AND benchmark = $4 AND run_index = 0
              AND details->>'token' = $5::TEXT
            """,
            tournament_id,
            round_number,
            hotkey,
            benchmark,
            token,
        )
        return status == "UPDATE 1"


async def release_side_benchmark_lease(
    tournament_id: str, round_number: int, hotkey: str, benchmark: str, token: str, psql_db: PSQLDB
) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            DELETE FROM {cst.SIDE_BENCHMARKS_TABLE}
            WHERE tournament_id = $1 AND round_number = $2 AND hotkey = $3 AND benchmark = $4 AND run_index = 0
              AND details->>'token' = $5::TEXT
            """,
            tournament_id,
            round_number,
            hotkey,
            benchmark,
            token,
        )


# One row per Cascade Lium pod name (validator/side_tournament/lium.py, DbRentals): the rental's record, kept across
# validator restarts.
SIDE_LIUM_RENTALS_TABLE = "side_lium_rentals"


async def get_side_lium_rental(pod_name: str, psql_db: PSQLDB) -> dict | None:
    async with await psql_db.connection() as connection:
        connection: Connection
        value = await connection.fetchval(f"SELECT record FROM {SIDE_LIUM_RENTALS_TABLE} WHERE pod_name = $1", pod_name)
    if value is None:
        return None
    return json.loads(value) if isinstance(value, str) else dict(value)


async def put_side_lium_rental(pod_name: str, record: dict, psql_db: PSQLDB) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            INSERT INTO {SIDE_LIUM_RENTALS_TABLE} (pod_name, record) VALUES ($1, $2::JSONB)
            ON CONFLICT (pod_name) DO UPDATE SET record = EXCLUDED.record, updated_at = NOW()
            """,
            pod_name,
            json.dumps(record),
        )


async def clear_side_lium_failed_executors(psql_db: PSQLDB) -> int:
    """Empty failed_executors on every rental record that has any (an operator retry); held_executors are kept. Returns
    the number of records changed."""
    async with await psql_db.connection() as connection:
        connection: Connection
        result = await connection.execute(
            f"""
            UPDATE {SIDE_LIUM_RENTALS_TABLE}
            SET record = jsonb_set(record, '{{failed_executors}}', '[]'::JSONB), updated_at = NOW()
            WHERE jsonb_typeof(record->'failed_executors') = 'array' AND jsonb_array_length(record->'failed_executors') > 0
            """
        )
    return int(result.split()[-1]) if result else 0


# The persistent attempt state of the gate evals and benchmark runs (validator/side_tournament/gates.py, attempt rows):
# side_benchmarks rows of this benchmark name, hotkey = the model label (or gates.ANY_LABEL), run_index = the gate eval key.
SIDE_GATE_ATTEMPTS_BENCHMARK = "gate_attempts"


async def get_side_gate_attempts(tournament_id: str, psql_db: PSQLDB, round_number: int | None = None) -> list[dict]:
    """The tournament's attempt rows: {round_number, key, label, details}, of every round unless round_number is given."""
    rows = await get_side_benchmarks(tournament_id, psql_db, benchmark=SIDE_GATE_ATTEMPTS_BENCHMARK, round_number=round_number)
    return [
        {
            "round_number": row["round_number"],
            "key": row["run_index"],
            "label": row["hotkey"],
            "details": row.get("details") or {},
        }
        for row in rows
    ]


async def set_side_gate_attempt(
    tournament_id: str, round_number: int, key: int, label: str, details: dict, psql_db: PSQLDB
) -> None:
    """Write one attempt row (replacing it)."""
    await insert_side_benchmark(
        tournament_id,
        label,
        SIDE_GATE_ATTEMPTS_BENCHMARK,
        float(details.get("failures") or 0),
        psql_db,
        run_index=key,
        details=details,
        round_number=round_number,
    )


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
                    (tournament_id, round_number, hotkey, shard, status, gpu_count, revision, set_hash, dataset_url, started_at)
                VALUES ($1, $2, $3, $4, 'running', $5, $6, $7, $8, NOW())
                ON CONFLICT (tournament_id, round_number, hotkey, shard) DO UPDATE
                SET status = 'running', gpu_count = $5, deployment_id = NULL, result = NULL,
                    revision = $6, set_hash = $7, dataset_url = $8, updated_at = NOW(),
                    started_at = NOW(), long_run_alerts = 0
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


async def get_running_side_eval_shards(tournament_id: str, psql_db: PSQLDB) -> list[dict]:
    """The tournament's shard jobs still running (status running: launched, no result yet), any round."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT round_number, hotkey, shard, deployment_id, updated_at FROM {cst.SIDE_EVAL_SHARDS_TABLE}
            WHERE tournament_id = $1 AND status = 'running'
            ORDER BY round_number, hotkey, shard
            """,
            tournament_id,
        )
        return [dict(row) for row in rows]


async def get_live_side_eval_shard_deployments(psql_db: PSQLDB) -> list[dict]:
    """Every running shard job of a pending or active tournament that has a deployment id (the eval reconciler: these
    deployments are backed and never reaped). A running row of a completed or cancelled tournament is not in it: no step
    will pick it up again, so its deployment is an orphan."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT s.tournament_id, s.round_number, s.hotkey, s.shard, s.deployment_id,
                   COALESCE(s.started_at, s.updated_at) AS started_at, s.long_run_alerts
            FROM {cst.SIDE_EVAL_SHARDS_TABLE} s
            JOIN {cst.TOURNAMENTS_TABLE} t ON t.{cst.TOURNAMENT_ID} = s.tournament_id
            WHERE s.status = 'running' AND s.deployment_id IS NOT NULL AND t.{cst.TOURNAMENT_STATUS} IN ('pending', 'active')
            """
        )
        return [dict(row) for row in rows]


async def drop_stale_side_eval_shard(
    tournament_id: str, round_number: int, hotkey: str, shard: int, deployment_id: str | None, psql_db: PSQLDB
) -> bool:
    """Drop one running shard row an operator found with no live deployment (final.release_stale_shard_rows), only if it
    is still running on that deployment id (a row re-launched meanwhile is kept). True when dropped."""
    async with await psql_db.connection() as connection:
        connection: Connection
        status = await connection.execute(
            f"""
            DELETE FROM {cst.SIDE_EVAL_SHARDS_TABLE}
            WHERE tournament_id = $1 AND round_number = $2 AND hotkey = $3 AND shard = $4 AND status = 'running'
              AND deployment_id IS NOT DISTINCT FROM $5
            """,
            tournament_id,
            round_number,
            hotkey,
            shard,
            deployment_id,
        )
        return bool(status) and status.split()[-1] == "1"


async def delete_finished_side_eval_shards(tournament_id: str, hotkey: str, psql_db: PSQLDB) -> int:
    """Drop every shard row of one ledger hotkey (any round number) that is not running, so the next run of those shards
    runs again instead of reusing a stored result (lium.reset_crown_status: a refused Runpod slice). The count dropped."""
    async with await psql_db.connection() as connection:
        connection: Connection
        status = await connection.execute(
            f"""
            DELETE FROM {cst.SIDE_EVAL_SHARDS_TABLE}
            WHERE tournament_id = $1 AND hotkey = $2 AND status <> 'running'
            """,
            tournament_id,
            hotkey,
        )
        return int(status.split()[-1]) if status else 0


async def release_side_eval_shards_of_ended_tournaments(psql_db: PSQLDB) -> int:
    """Drop the running shard rows of completed or cancelled tournaments (no step re-attaches to them): their GPU
    reservations stop counting against the eval cap. The number dropped."""
    async with await psql_db.connection() as connection:
        connection: Connection
        status = await connection.execute(
            f"""
            DELETE FROM {cst.SIDE_EVAL_SHARDS_TABLE} s
            USING {cst.TOURNAMENTS_TABLE} t
            WHERE t.{cst.TOURNAMENT_ID} = s.tournament_id AND s.status = 'running'
              AND t.{cst.TOURNAMENT_STATUS} IN ('completed', 'cancelled')
            """
        )
        return int(status.split()[-1]) if status else 0


async def set_side_eval_shard_long_run_alerts(
    tournament_id: str, round_number: int, hotkey: str, shard: int, deployment_id: str, alerts: int, psql_db: PSQLDB
) -> None:
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            UPDATE {cst.SIDE_EVAL_SHARDS_TABLE} SET long_run_alerts = $6
            WHERE tournament_id = $1 AND round_number = $2 AND hotkey = $3 AND shard = $4 AND deployment_id = $5
            """,
            tournament_id,
            round_number,
            hotkey,
            shard,
            deployment_id,
            alerts,
        )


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


class SideEvalShardRowGone(EvaluationRetryableError):
    """The shard's row is gone (an operator dropped it as stale, or its tournament ended): the job must not create a
    deployment no row backs (the reconciler would reap it). Retryable: the Runpod attempt loop stops at once, and the
    final's next step reserves a new row and runs the shard again."""

    # _db_call_with_retry (validator/evaluation/basilica.py) re-raises this at once: retrying cannot bring the row back.
    no_db_retry = True


async def set_side_eval_shard_deployment(
    tournament_id: str, round_number: int, hotkey: str, shard: int, deployment_id: str | None, psql_db: PSQLDB
) -> None:
    """Stamp the shard row's deployment id, before the deployment is created. Raises SideEvalShardRowGone when no row
    matches, so a job whose row was dropped fails before it rents anything."""
    async with await psql_db.connection() as connection:
        connection: Connection
        status = await connection.execute(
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
    if not status or status.split()[-1] == "0":
        raise SideEvalShardRowGone(
            f"Shard row {tournament_id} round {round_number} {hotkey} shard {shard} is gone: "
            f"deployment {deployment_id} not created"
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
    """One row per finalist (hotkey, repo, lower_bound, beats_boss; the last two None when no boss trained in the final);
    a row already there is kept as it is."""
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
                    row.get("lower_bound"),
                    row.get("beats_boss"),
                )


async def get_side_final_candidates(tournament_id: str, psql_db: PSQLDB) -> list[dict]:
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"SELECT * FROM {SIDE_FINAL_CANDIDATES_TABLE} WHERE tournament_id = $1 ORDER BY lower_bound DESC NULLS LAST, hotkey",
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
    """The champion left by the latest verdict of a Cascade tournament created before this one (champion_hotkey,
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
    """The payout rows of a verdict, 1st then 2nd. Weight setting pays them from the Cascade pool
    (validator.scoring.weights.get_cascade_tournament_data)."""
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


async def get_side_pool_drawn_at(tournament_id: str, psql_db: PSQLDB, stage: str | None = None):
    """When the pool (stage None: the first of any stage's pools; else that stage's) was drawn (None when it has not been)."""
    stage = _stage(stage) if stage is not None else None
    async with await psql_db.connection() as connection:
        connection: Connection
        return await connection.fetchval(
            f"""
            SELECT MIN(created_at) FROM {cst.SIDE_POOL_TABLE}
            WHERE tournament_id = $1 AND ($2::TEXT IS NULL OR stage = $2)
            """,
            tournament_id,
            stage,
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
    """Whether the task is the final's (the given round of a Cascade tournament). The lifecycle does not evaluate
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
                      AND t.{cst.TOURNAMENT_TYPE} = 'cascade'
                )
                """,
                str(task_id),
                final_round_number,
            )
        )


# --- Cascade: one answers file per entrant and stage (side_submission_answers) ------------------------------------------
# A cascade entry is one side_submissions row (repo, commit, code review, entry-level rejection) plus one row here per
# stage. Each stage's file goes through its own reveal, clean, scan and copy check; a rejected stage file (rejected_at
# here) does not reject the entry (side_submissions.rejected_at does). Answers are never graded: rows_scored and
# mean_row_score (older columns) stay NULL.


async def _insert_cascade_submission(
    tournament_id: str,
    hotkey: str,
    repo: str,
    commit_hash: str,
    answers_sha256: str | None,
    stage_answers: dict[str, dict],
    psql_db: PSQLDB,
    coldkey: str | None = None,
    ip: str | None = None,
) -> bool:
    rows = []
    for stage, answers in stage_answers.items():
        if not answers.get("answers_sha256"):
            raise ValueError(f"Stage {stage!r} of {hotkey} has no answers_sha256")
        rows.append(
            (
                tournament_id,
                hotkey,
                _stage(stage),
                answers["answers_sha256"],
                answers.get("answers_url"),
                answers.get("commit_hash"),
            )
        )
    if not rows:
        raise ValueError(f"A cascade submission of {hotkey} needs at least one stage's answers")
    async with await psql_db.connection() as connection:
        connection: Connection
        async with connection.transaction():
            result = await connection.execute(
                f"""
                INSERT INTO {cst.SIDE_SUBMISSIONS_TABLE} (tournament_id, hotkey, repo, commit_hash, answers_sha256, coldkey, ip)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (tournament_id, hotkey) DO NOTHING
                """,
                tournament_id,
                hotkey,
                repo,
                commit_hash,
                answers_sha256,
                coldkey,
                ip,
            )
            if not result.endswith(" 1"):
                return False
            await connection.executemany(
                f"""
                INSERT INTO {cst.SIDE_SUBMISSION_ANSWERS_TABLE}
                    (tournament_id, hotkey, stage, answers_sha256, answers_url, commit_hash)
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                rows,
            )
            return True


async def get_side_submission_answers(
    tournament_id: str, psql_db: PSQLDB, stage: str | None = None, hotkey: str | None = None
) -> list[dict]:
    """The per-stage answers rows of a cascade tournament (filtered by stage and hotkey), by hotkey then stage."""
    stage = _stage(stage) if stage is not None else None
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"""
            SELECT * FROM {cst.SIDE_SUBMISSION_ANSWERS_TABLE}
            WHERE tournament_id = $1 AND ($2::TEXT IS NULL OR stage = $2) AND ($3::TEXT IS NULL OR hotkey = $3)
            ORDER BY hotkey, stage
            """,
            tournament_id,
            stage,
            hotkey,
        )
        return [_json_columns(row, ("copy_check",)) for row in rows]


def _json_columns(row, columns: tuple[str, ...]) -> dict | None:
    """A record as a dict with its JSONB columns decoded (asyncpg returns them as strings without a codec)."""
    if row is None:
        return None
    out = dict(row)
    for column in columns:
        if isinstance(out.get(column), str):
            out[column] = json.loads(out[column])
    return out


async def _update_side_answers(
    tournament_id: str, hotkey: str, stage: str, assignments: str, values: tuple, psql_db: PSQLDB, where: str = ""
) -> bool:
    """UPDATE one (entrant, stage) row; assignments refer to values as $4, $5, ... True when a row was updated."""
    async with await psql_db.connection() as connection:
        connection: Connection
        result = await connection.execute(
            f"""
            UPDATE {cst.SIDE_SUBMISSION_ANSWERS_TABLE} SET {assignments}
            WHERE tournament_id = $1 AND hotkey = $2 AND stage = $3 {where}
            """,
            tournament_id,
            hotkey,
            _stage(stage),
            *values,
        )
        return result == "UPDATE 1"


async def record_side_repo_answers(
    tournament_id: str, hotkey: str, records: dict[str, dict], psql_db: PSQLDB, benchmark_scan: dict | None = None
) -> None:
    """Store what the reveal read from a cascade entrant's repo, in one transaction: one side_submission_answers row per
    stage that has files (records: stage -> {"answers_sha256", then "answers_object_key" and "rows_submitted" when
    revealed, or "rejected_reason"}), and side_submissions.revealed_at (the entry's repo was read; a stage with no row
    has no answers) with the benchmark scan of its repo files (contamination.scan_repo). A stage row that exists already
    is kept."""
    async with await psql_db.connection() as connection:
        connection: Connection
        async with connection.transaction():
            for stage, record in records.items():
                rejected = record.get("rejected_reason")
                await connection.execute(
                    f"""
                    INSERT INTO {cst.SIDE_SUBMISSION_ANSWERS_TABLE}
                        (tournament_id, hotkey, stage, answers_sha256, answers_object_key, revealed_at, rows_submitted,
                         rejected_reason, rejected_at)
                    VALUES ($1, $2, $3, $4, $5, CASE WHEN $5::TEXT IS NULL THEN NULL ELSE NOW() END, $6, $7,
                            CASE WHEN $7::TEXT IS NULL THEN NULL ELSE NOW() END)
                    ON CONFLICT (tournament_id, hotkey, stage) DO NOTHING
                    """,
                    tournament_id,
                    hotkey,
                    _stage(stage),
                    record.get("answers_sha256") or "",
                    None if rejected else record.get("answers_object_key"),
                    None if rejected else record.get("rows_submitted"),
                    rejected[:500] if rejected else None,
                )
            await connection.execute(
                f"""
                UPDATE {cst.SIDE_SUBMISSIONS_TABLE} SET revealed_at = NOW(), benchmark_scan = $3::JSONB
                WHERE tournament_id = $1 AND hotkey = $2
                """,
                tournament_id,
                hotkey,
                None if benchmark_scan is None else json.dumps(benchmark_scan),
            )


async def mark_side_answers_rejected(tournament_id: str, hotkey: str, stage: str, reason: str, psql_db: PSQLDB) -> bool:
    """Reject one stage's answers file (the entry itself stays in)."""
    return await _update_side_answers(
        tournament_id, hotkey, stage, "rejected_reason = $4, rejected_at = NOW()", (reason[:500],), psql_db
    )


async def mark_side_answers_revealed(
    tournament_id: str, hotkey: str, stage: str, answers_object_key: str, rows_submitted: int, psql_db: PSQLDB
) -> bool:
    return await _update_side_answers(
        tournament_id,
        hotkey,
        stage,
        "answers_object_key = $4, revealed_at = NOW(), rows_submitted = $5",
        (answers_object_key, rows_submitted),
        psql_db,
    )


async def mark_side_answers_cleaned(
    tournament_id: str,
    hotkey: str,
    stage: str,
    rows_dropped_pool: int,
    rows_dropped_clean: int,
    psql_db: PSQLDB,
) -> bool:
    """The stage's cleaned file is stored: pool-id rows and rows clean rejects are dropped; nothing is graded."""
    return await _update_side_answers(
        tournament_id,
        hotkey,
        stage,
        "cleaned_at = NOW(), rows_dropped_pool = $4, rows_dropped_clean = $5",
        (rows_dropped_pool, rows_dropped_clean),
        psql_db,
    )


async def mark_side_answers_scanned(
    tournament_id: str, hotkey: str, stage: str, rows_dropped_scan: int, psql_db: PSQLDB, benchmark_scan: dict | None = None
) -> bool:
    """The stage file is scanned: rows_dropped_scan rows dropped by the pool and benchmark scans; benchmark_scan the
    benchmark scan's record (contamination.RowsReport.record)."""
    return await _update_side_answers(
        tournament_id,
        hotkey,
        stage,
        "scanned_at = NOW(), rows_dropped_scan = $4, benchmark_scan = $5::JSONB",
        (rows_dropped_scan, None if benchmark_scan is None else json.dumps(benchmark_scan)),
        psql_db,
    )


async def hold_clean_side_submission(tournament_id: str, hotkey: str, reason: str, psql_db: PSQLDB) -> bool:
    """Hold an entry (code_review = needs_review with the reason) only where it has no review status yet (the cascade's
    code review runs after round 1) or its review passed it ('clean'): copy_stage.HOLDABLE. A hold or an operator's
    decision is never overwritten. True when it was held now."""
    async with await psql_db.connection() as connection:
        connection: Connection
        result = await connection.execute(
            f"""
            UPDATE {cst.SIDE_SUBMISSIONS_TABLE} SET code_review = 'needs_review', code_review_reason = $3
            WHERE tournament_id = $1 AND hotkey = $2 AND (code_review IS NULL OR code_review = 'clean')
            """,
            tournament_id,
            hotkey,
            reason,
        )
        return result == "UPDATE 1"


async def record_side_answers_copy_check(
    tournament_id: str, stage: str, results: dict[str, dict], holds: dict[str, str], psql_db: PSQLDB
) -> None:
    """Store a stage's copy check result per checked miner (hotkey -> JSON-able dict) and mark it run, in one transaction.
    holds (hotkey -> reason) puts the entry on code_review = needs_review, only where it has no status yet (the cascade's
    copy check runs before the code review) or the review passed it ('clean'): copy_stage.HOLDABLE."""
    stage = _stage(stage)
    async with await psql_db.connection() as connection:
        connection: Connection
        async with connection.transaction():
            for hotkey, result in results.items():
                await connection.execute(
                    f"""
                    UPDATE {cst.SIDE_SUBMISSION_ANSWERS_TABLE} SET copy_checked_at = NOW(), copy_check = $4::JSONB
                    WHERE tournament_id = $1 AND hotkey = $2 AND stage = $3
                    """,
                    tournament_id,
                    hotkey,
                    stage,
                    json.dumps(result),
                )
            for hotkey, reason in holds.items():
                await connection.execute(
                    f"""
                    UPDATE {cst.SIDE_SUBMISSIONS_TABLE} SET code_review = 'needs_review', code_review_reason = $3
                    WHERE tournament_id = $1 AND hotkey = $2 AND (code_review IS NULL OR code_review = 'clean')
                    """,
                    tournament_id,
                    hotkey,
                    f"{stage}: {reason}",
                )


# --- Cascade: the code review per stage (C10) ------------------------------------------------------------------------
# A stage file's commit (commit_hash, NULL: the entry's) is reviewed once per miner and commit; code_review_commit is the
# commit the stage row's code_review is for.


async def update_side_answers_code_review(
    tournament_id: str, hotkey: str, stage: str, status: str, reason: str | None, commit_hash: str | None, psql_db: PSQLDB
) -> None:
    if not await _update_side_answers(
        tournament_id,
        hotkey,
        stage,
        "code_review = $4, code_review_reason = $5, code_review_commit = $6",
        (status, reason, commit_hash),
        psql_db,
    ):
        raise RuntimeError(f"Failed to persist the {stage} code_review={status} of {hotkey} in {tournament_id}")


# --- Cascade: round results and the relay (side_round_results) ----------------------------------------------------------
# One row per cascade round. start_side_round stores the start model every player of the round starts from (the first
# stored start stands); publish_side_round_result stores the outcome once. The next round starts from the winner's
# repo@revision, or from this round's start model when it was carried forward (next_start_model).
_ROUND_RESULT_JSON = ("gates", "candidates_tried", "boss_head_to_heads")


async def start_side_round(
    tournament_id: str,
    round_number: int,
    stage: str,
    start_model_repo: str,
    psql_db: PSQLDB,
    start_model_revision: str | None = None,
) -> dict:
    """Store the round's start model unless one is stored; returns the stored row (the first start stands)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            INSERT INTO {cst.SIDE_ROUND_RESULTS_TABLE}
                (tournament_id, round_number, stage, start_model_repo, start_model_revision)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (tournament_id, round_number) DO NOTHING
            """,
            tournament_id,
            round_number,
            _stage(stage),
            start_model_repo,
            start_model_revision,
        )
        row = await connection.fetchrow(
            f"SELECT * FROM {cst.SIDE_ROUND_RESULTS_TABLE} WHERE tournament_id = $1 AND round_number = $2",
            tournament_id,
            round_number,
        )
        return _json_columns(row, _ROUND_RESULT_JSON)


async def get_side_round_result(tournament_id: str, round_number: int, psql_db: PSQLDB) -> dict | None:
    async with await psql_db.connection() as connection:
        connection: Connection
        row = await connection.fetchrow(
            f"SELECT * FROM {cst.SIDE_ROUND_RESULTS_TABLE} WHERE tournament_id = $1 AND round_number = $2",
            tournament_id,
            round_number,
        )
        return _json_columns(row, _ROUND_RESULT_JSON)


async def get_side_round_results(tournament_id: str, psql_db: PSQLDB) -> list[dict]:
    """Every round result of the tournament, by round number."""
    async with await psql_db.connection() as connection:
        connection: Connection
        rows = await connection.fetch(
            f"SELECT * FROM {cst.SIDE_ROUND_RESULTS_TABLE} WHERE tournament_id = $1 ORDER BY round_number",
            tournament_id,
        )
        return [_json_columns(row, _ROUND_RESULT_JSON) for row in rows]


def _round_outcome(winner_hotkey: str | None, winner_repo: str | None, winner_is_boss: bool) -> bool:
    """carried_forward for a round outcome; raises ValueError for one side_round_results' CHECK would refuse."""
    if (winner_hotkey is None) != (winner_repo is None):
        raise ValueError("A round winner needs both its hotkey and its repo; carried forward needs neither")
    carried_forward = winner_repo is None
    if carried_forward and winner_is_boss:
        raise ValueError("A carried-forward round has no winner, so not the boss")
    return carried_forward


async def publish_side_round_result(
    tournament_id: str,
    round_number: int,
    psql_db: PSQLDB,
    winner_hotkey: str | None,
    winner_repo: str | None,
    winner_revision: str | None = None,
    winner_is_boss: bool = False,
    advanced_hotkeys: list[str] | None = None,
    gates: dict | None = None,
    gates_passed: bool | None = None,
    candidates_tried: list | None = None,
    boss_head_to_heads: dict | None = None,
) -> bool:
    """Publish the round's outcome, once: a winner (hotkey and repo; the boss may win) or, with both None, carried forward
    (nobody passed the gates). False when the round has no start row or is already published (nothing is written).
    boss_head_to_heads: hotkey -> that challenger's head-to-head against the boss on the round (migration 233000)."""
    carried_forward = _round_outcome(winner_hotkey, winner_repo, winner_is_boss)
    async with await psql_db.connection() as connection:
        connection: Connection
        result = await connection.execute(
            f"""
            UPDATE {cst.SIDE_ROUND_RESULTS_TABLE}
            SET winner_hotkey = $3, winner_repo = $4, winner_revision = $5, winner_is_boss = $6, carried_forward = $7,
                advanced_hotkeys = $8, gates = $9::JSONB, gates_passed = $10, candidates_tried = $11::JSONB,
                boss_head_to_heads = $12::JSONB, published_at = NOW(), updated_at = NOW()
            WHERE tournament_id = $1 AND round_number = $2 AND published_at IS NULL
            """,
            tournament_id,
            round_number,
            winner_hotkey,
            winner_repo,
            winner_revision,
            winner_is_boss,
            carried_forward,
            advanced_hotkeys,
            json.dumps(gates) if gates is not None else None,
            gates_passed,
            json.dumps(candidates_tried) if candidates_tried is not None else None,
            json.dumps(boss_head_to_heads) if boss_head_to_heads is not None else None,
        )
        return result == "UPDATE 1"


def next_start_model(result: dict) -> tuple[str, str | None]:
    """(repo, revision) the round after a published result starts from: the winner's, or the carried-forward start."""
    if result.get("published_at") is None:
        raise ValueError(f"Round {result.get('round_number')} of {result.get('tournament_id')} is not published yet")
    if result["carried_forward"]:
        return result["start_model_repo"], result.get("start_model_revision")
    return result["winner_repo"], result.get("winner_revision")
