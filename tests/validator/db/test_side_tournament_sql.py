"""The side tournament SQL module imports and its migration is a well-formed up/down pair."""

import inspect
from pathlib import Path

from validator.db.sql import side_tournament


MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261224120000_side_tournament.sql"
TABLES = ("side_submissions", "side_pool", "side_evals", "side_benchmarks")


def test_the_module_exposes_its_helpers():
    names = {name for name, member in inspect.getmembers(side_tournament, inspect.iscoroutinefunction)}
    assert {
        "insert_side_submission",
        "get_side_submissions",
        "insert_side_pool",
        "get_side_pool",
        "insert_side_eval",
        "get_side_evals",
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


# Round trip on a throwaway local Postgres (skipped when its binaries are missing).
import shutil  # noqa: E402

import asyncpg  # noqa: E402
import pytest  # noqa: E402

from tests.validator.db.test_emission_contender_counts import _Cluster  # noqa: E402
from tests.validator.db.test_emission_contender_counts import _Db  # noqa: E402


def _section(name: str) -> str:
    sections = MIGRATION.read_text().split("-- migrate:")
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
    await connection.execute("DROP TABLE IF EXISTS side_benchmarks, side_evals, side_pool, side_submissions, tournaments")
    await connection.execute("CREATE TABLE tournaments (tournament_id text PRIMARY KEY)")
    await connection.execute("INSERT INTO tournaments VALUES ('side_1')")
    await connection.execute(_section("up"))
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

    await side_tournament.insert_side_benchmark("side_1", "hk", "ifeval", 0.7, db, details={"n": 3})
    assert len(await side_tournament.get_side_benchmarks("side_1", db, benchmark="ifeval")) == 1


async def test_the_migration_is_reversible(connection: asyncpg.Connection):
    await connection.execute(_section("down"))

    for table in TABLES:
        assert await connection.fetchval("SELECT to_regclass($1)", table) is None
