"""The tournament_boss_head_to_heads table: its migration and the SQL that stores and reads it, on a throwaway local
Postgres."""

import shutil
from pathlib import Path
from uuid import uuid4

import asyncpg
import pytest

from tests.validator.db.test_recent_completed_tournament_ids import _Cluster
from tests.validator.db.test_recent_completed_tournament_ids import _Db
from validator.db.sql.tournaments import get_boss_head_to_heads
from validator.db.sql.tournaments import store_boss_head_to_heads
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import HeadToHeadOutcome


MIGRATIONS = Path(__file__).parents[3] / "validator/db/migrations"
MIGRATION = MIGRATIONS / "20261129120000_tournament_boss_head_to_heads.sql"
AFFINE_MIGRATION = MIGRATIONS / "20261222120000_boss_head_to_head_affine_prize.sql"
TID = "tourn_a"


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
    await connection.execute("DROP TABLE IF EXISTS tournament_boss_head_to_heads, tournaments")
    await connection.execute("CREATE TABLE tournaments (tournament_id text PRIMARY KEY)")
    await connection.execute("INSERT INTO tournaments VALUES ($1), ('tourn_b')", TID)
    await connection.execute(_section("up"))
    await connection.execute(_section("up", AFFINE_MIGRATION))
    yield connection
    await connection.close()


def _record(hotkey: str, position: int | None, round_number: int, outcome: HeadToHeadOutcome, task_id: str | None = None):
    return BossHeadToHeadRecord(
        hotkey=hotkey, final_position=position, task_id=task_id or str(uuid4()), round_number=round_number, outcome=outcome
    )


async def test_rows_round_trip_in_place_and_round_order(connection: asyncpg.Connection):
    db = _Db(connection)
    records = [
        _record("third", 3, 2, HeadToHeadOutcome.WITHIN_LARGER),
        _record("second", 2, 4, HeadToHeadOutcome.BEYOND),
        _record("second", 2, 1, HeadToHeadOutcome.WIN),
        _record("third", 3, 1, HeadToHeadOutcome.WITHIN_SMALLER),
    ]

    await store_boss_head_to_heads(TID, records, db)

    assert await get_boss_head_to_heads(TID, db) == [records[2], records[1], records[3], records[0]]
    assert await get_boss_head_to_heads("tourn_b", db) == []


async def test_a_stored_row_is_never_overwritten(connection: asyncpg.Connection):
    db = _Db(connection)
    first = _record("second", 2, 1, HeadToHeadOutcome.WIN)
    again = first.model_copy(update={"outcome": HeadToHeadOutcome.BEYOND, "final_position": 3})

    await store_boss_head_to_heads(TID, [first], db)
    await store_boss_head_to_heads(TID, [again], db)

    assert await get_boss_head_to_heads(TID, db) == [first]


async def test_the_same_task_is_stored_for_each_miner(connection: asyncpg.Connection):
    db = _Db(connection)
    task_id = str(uuid4())
    records = [
        _record("second", 2, 1, HeadToHeadOutcome.WIN, task_id),
        _record("third", 3, 1, HeadToHeadOutcome.BEYOND, task_id),
    ]

    await store_boss_head_to_heads(TID, records, db)

    assert await get_boss_head_to_heads(TID, db) == records


async def test_the_affine_flags_and_a_row_with_no_place_round_trip(connection: asyncpg.Connection):
    db = _Db(connection)
    records = [
        _record("second", 2, 3, HeadToHeadOutcome.WIN).model_copy(update={"is_affine_task": True}),
        _record("outsider", None, 3, HeadToHeadOutcome.WIN).model_copy(
            update={"is_affine_task": True, "affine_top_scorer": True}
        ),
        _record("second", 2, 1, HeadToHeadOutcome.BEYOND),
    ]

    await store_boss_head_to_heads(TID, records, db)

    assert await get_boss_head_to_heads(TID, db) == [records[2], records[0], records[1]]


async def test_rows_stored_before_the_affine_migration_read_as_not_affine(connection: asyncpg.Connection):
    await connection.execute(_section("down", AFFINE_MIGRATION))
    await connection.execute(
        "INSERT INTO tournament_boss_head_to_heads (tournament_id, hotkey, final_position, task_id, round_number, outcome) "
        "VALUES ($1, 'second', 2, $2, 3, 'win')",
        TID,
        uuid4(),
    )
    await connection.execute(_section("up", AFFINE_MIGRATION))

    [record] = await get_boss_head_to_heads(TID, _Db(connection))

    assert (record.is_affine_task, record.affine_top_scorer) == (False, False)


async def test_the_affine_migration_is_reversible(connection: asyncpg.Connection):
    await store_boss_head_to_heads(TID, [_record("outsider", None, 3, HeadToHeadOutcome.WIN)], _Db(connection))

    await connection.execute(_section("down", AFFINE_MIGRATION))

    columns = await connection.fetch(
        "SELECT column_name, is_nullable FROM information_schema.columns WHERE table_name = 'tournament_boss_head_to_heads'"
    )
    assert {row["column_name"] for row in columns}.isdisjoint({"is_affine_task", "affine_top_scorer"})
    assert {row["column_name"]: row["is_nullable"] for row in columns}["final_position"] == "NO"


async def test_the_migration_is_reversible(connection: asyncpg.Connection):
    await connection.execute(_section("down", AFFINE_MIGRATION))
    await connection.execute(_section("down"))

    assert await connection.fetchval("SELECT to_regclass('tournament_boss_head_to_heads')") is None
