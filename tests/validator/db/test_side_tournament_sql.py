"""The side tournament SQL module imports and its migration is a well-formed up/down pair."""

import inspect
from pathlib import Path

from validator.db.sql import side_tournament


MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261224120000_side_tournament.sql"
SHARDS_MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261224160000_side_eval_shards.sql"
TABLES = ("side_submissions", "side_pool", "side_evals", "side_benchmarks")


def test_the_module_exposes_its_helpers():
    names = {name for name, member in inspect.getmembers(side_tournament, inspect.iscoroutinefunction)}
    assert {
        "insert_side_submission",
        "get_side_submissions",
        "insert_side_pool",
        "get_side_pool",
        "insert_side_eval",
        "insert_side_evals",
        "get_side_evals",
        "record_side_round_eval_set",
        "replace_side_eval_sets",
        "get_side_eval_sets",
        "insert_side_benchmark",
        "get_side_benchmarks",
    } <= names


def test_the_migration_creates_and_drops_each_table():
    text = MIGRATION.read_text()
    up, down = text.split("-- migrate:down")
    assert up.startswith("-- migrate:up")
    for table in TABLES:
        assert f"CREATE TABLE IF NOT EXISTS {table}" in up
        assert f"DROP TABLE IF EXISTS {table};" in down


def test_the_shards_migration_adds_and_drops_its_table_and_columns():
    up, down = SHARDS_MIGRATION.read_text().split("-- migrate:down")
    assert up.startswith("-- migrate:up")
    assert "CREATE TABLE IF NOT EXISTS side_eval_sets" in up
    assert "DROP TABLE IF EXISTS side_eval_sets;" in down
    for column in ("question_ids", "eval_set_fingerprint", "test_set_sha256", "run_fingerprint"):
        assert f"ADD COLUMN IF NOT EXISTS {column}" in up
        assert f"DROP COLUMN IF EXISTS {column}" in down


# Round trip on a throwaway local Postgres (skipped when its binaries are missing).
import shutil  # noqa: E402
from uuid import uuid4  # noqa: E402

import asyncpg  # noqa: E402
import pytest  # noqa: E402

from tests.validator.db.test_emission_contender_counts import _Cluster  # noqa: E402
from tests.validator.db.test_emission_contender_counts import _Db  # noqa: E402


def _section(name: str, migration: Path = MIGRATION) -> str:
    sections = migration.read_text().split("-- migrate:")
    return next(section[len(name) :] for section in sections if section.startswith(name))


@pytest.fixture(scope="module")
def cluster():
    if not all(shutil.which(binary) for binary in ("initdb", "pg_ctl")):
        pytest.skip("no local postgres binaries")
    cluster = _Cluster()
    yield cluster
    cluster.stop()


@pytest.fixture
async def connection(cluster):
    connection = await cluster.connect()
    await connection.execute(
        "DROP TABLE IF EXISTS side_eval_sets, side_benchmarks, side_evals, side_pool, side_submissions, "
        "tournament_tasks, tournament_rounds, tournaments"
    )
    await connection.execute("CREATE TABLE tournaments (tournament_id text PRIMARY KEY)")
    await connection.execute("CREATE TABLE tournament_rounds (round_id text PRIMARY KEY, tournament_id text, round_number int)")
    await connection.execute("CREATE TABLE tournament_tasks (tournament_id text, round_id text, task_id uuid)")
    await connection.execute("INSERT INTO tournaments VALUES ('side_1')")
    await connection.execute(_section("up"))
    await connection.execute(_section("up", SHARDS_MIGRATION))
    yield connection
    await connection.close()


async def test_helpers_round_trip(connection: asyncpg.Connection):
    db = _Db(connection)

    assert await side_tournament.insert_side_submission("side_1", "hk", "repo", "c" * 40, "ab" * 32, db) is True
    assert await side_tournament.insert_side_submission("side_1", "hk", "repo2", "d" * 40, "cd" * 32, db) is False
    await side_tournament.mark_side_submission_revealed("side_1", "hk", "side/side_1/hk/raw.json", 10, 1, 2, 3, db)
    submission = await side_tournament.get_side_submission("side_1", "hk", db)
    assert submission["answers_sha256"] == "ab" * 32
    assert submission["rows_dropped_clean"] == 3 and submission["revealed_at"] is not None

    await side_tournament.insert_side_pool("side_1", "seed", 8, [("q1", "r1"), ("q2", "final")], db)
    assert [row["question_id"] for row in await side_tournament.get_side_pool("side_1", db, split="final")] == ["q2"]
    with pytest.raises(ValueError):
        await side_tournament.insert_side_pool("side_1", "seed", 8, [("q3", "bad")], db)

    await side_tournament.insert_side_eval("side_1", 1, "hk", 0.5, [1.0, 0.0], db)
    await side_tournament.insert_side_eval("side_1", 1, "hk", 0.6, [1.0, 0.2], db)
    evals = await side_tournament.get_side_evals("side_1", 1, db)
    assert [(row["score"], row["example_scores"]) for row in evals] == [(0.6, [1.0, 0.2])]

    await side_tournament.insert_side_eval(
        "side_1", 2, "hk", 0.5, [1.0, 0.0], db, question_ids=["q2", "q1"], eval_set_fingerprint="fp", test_set_sha256="h"
    )
    assert (await side_tournament.get_side_evals("side_1", 2, db))[0]["question_ids"] == ["q2", "q1"]

    task_id = "6f1c1f9e-0d6c-4d8e-9d3e-1f2a3b4c5d6e"
    await connection.execute("INSERT INTO tournament_rounds VALUES ('side_1_round_001', 'side_1', 1)")
    await connection.execute("INSERT INTO tournament_tasks VALUES ('side_1', 'side_1_round_001', $1)", task_id)
    assert await side_tournament.record_side_round_eval_set(task_id, ["q2", "q1"], "h1", db) is True
    assert await side_tournament.record_side_round_eval_set(task_id, ["q1", "q2"], "h2", db) is True
    assert await side_tournament.record_side_round_eval_set(str(uuid4()), ["q1"], "h3", db) is False
    sets = await side_tournament.get_side_eval_sets("side_1", 1, db)
    assert [(row["shard"], row["question_ids"], row["test_set_sha256"], str(row["task_id"])) for row in sets] == [
        (0, ["q1", "q2"], "h2", task_id)
    ]

    await side_tournament.replace_side_eval_sets("side_1", 4, [["a", "b"], ["c"]], "hf", db)
    await side_tournament.replace_side_eval_sets("side_1", 4, [["a"], ["b"], ["c"]], "hf2", db)
    assert [row["question_ids"] for row in await side_tournament.get_side_eval_sets("side_1", 4, db)] == [["a"], ["b"], ["c"]]

    await side_tournament.insert_side_benchmark("side_1", "hk", "ifeval", 0.7, db, details={"n": 3})
    assert len(await side_tournament.get_side_benchmarks("side_1", db, benchmark="ifeval")) == 1


async def test_the_migration_is_reversible(connection: asyncpg.Connection):
    await connection.execute(_section("down", SHARDS_MIGRATION))
    assert await connection.fetchval("SELECT to_regclass('side_eval_sets')") is None
    await connection.execute(_section("down"))

    for table in TABLES:
        assert await connection.fetchval("SELECT to_regclass($1)", table) is None
