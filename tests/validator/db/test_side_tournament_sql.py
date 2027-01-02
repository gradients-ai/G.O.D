"""The side tournament SQL module imports and its migration is a well-formed up/down pair."""

import inspect
from pathlib import Path

from validator.db.sql import side_tournament


MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261224120000_side_tournament.sql"
SHARDS_MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261224160000_side_eval_shards.sql"
CASCADE_MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261224230000_side_cascade_stages.sql"
STAGE_REVIEW_MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261224234000_side_answers_stage_review.sql"
HEAD_TO_HEADS_MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261224233000_side_round_boss_head_to_heads.sql"
BENCHMARKS_ROUND_MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261224235000_side_benchmarks_round.sql"
GATE_SPLITS_MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261224235500_side_pool_gate_splits.sql"
NO_BOSS_MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20270101090000_side_final_candidate_no_boss.sql"
# Every side tournament migration, in the order dbmate applies them.
SIDE_MIGRATIONS = sorted((Path(__file__).parents[3] / "validator/db/migrations").glob("20261224*_side_*.sql"))
# Every side migration of any date, applied to the test database.
ALL_SIDE_MIGRATIONS = sorted((Path(__file__).parents[3] / "validator/db/migrations").glob("20*_side_*.sql"))
NODE_IDENTITY_MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20270101150000_side_submissions_node_identity.sql"
TABLES = ("side_submissions", "side_pool", "side_evals", "side_benchmarks")
ALL_SIDE_TABLES = (
    "side_round_results",
    "side_submission_answers",
    "side_payouts",
    "side_final_verdicts",
    "side_final_candidates",
    "side_eval_shards",
    "side_eval_sets",
    "side_benchmarks",
    "side_evals",
    "side_pool",
    "side_submissions",
)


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


def test_the_benchmarks_round_migration_adds_round_number_to_the_key():
    up, down = BENCHMARKS_ROUND_MIGRATION.read_text().split("-- migrate:down")
    assert up.startswith("-- migrate:up")
    assert "ADD COLUMN IF NOT EXISTS round_number SMALLINT NOT NULL DEFAULT 4" in up
    assert "PRIMARY KEY (tournament_id, round_number, hotkey, benchmark, run_index)" in up
    assert "PRIMARY KEY (tournament_id, hotkey, benchmark, run_index)" in down and "DROP COLUMN IF EXISTS round_number" in down
    assert "ON CONFLICT (tournament_id, round_number, hotkey, benchmark, run_index)" in inspect.getsource(
        side_tournament.insert_side_benchmark
    )


def test_the_cascade_migration_is_a_full_pair_followed_by_the_head_to_heads_column():
    assert SIDE_MIGRATIONS.index(CASCADE_MIGRATION) > SIDE_MIGRATIONS.index(SHARDS_MIGRATION)
    assert SIDE_MIGRATIONS[-5:] == [
        CASCADE_MIGRATION,
        HEAD_TO_HEADS_MIGRATION,
        STAGE_REVIEW_MIGRATION,
        BENCHMARKS_ROUND_MIGRATION,
        GATE_SPLITS_MIGRATION,
    ]
    up, down = HEAD_TO_HEADS_MIGRATION.read_text().split("-- migrate:down")
    assert up.startswith("-- migrate:up")
    assert "ALTER TABLE side_round_results ADD COLUMN IF NOT EXISTS boss_head_to_heads JSONB;" in up
    assert "ALTER TABLE side_round_results DROP COLUMN IF EXISTS boss_head_to_heads;" in down
    up, down = CASCADE_MIGRATION.read_text().split("-- migrate:down")
    assert up.startswith("-- migrate:up")
    for table in ("side_submission_answers", "side_round_results"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in up
        assert f"DROP TABLE IF EXISTS {table};" in down
    assert "ADD PRIMARY KEY (tournament_id, stage, question_id)" in up
    assert "ADD PRIMARY KEY (tournament_id, question_id)" in down
    # The stage CHECKs name exactly the registry's stages.
    from validator.side_tournament.stages import STAGE_NAMES

    check = "CHECK (stage IN (" + ", ".join(f"'{name}'" for name in STAGE_NAMES) + "))"
    assert up.count(check) == 3
    assert "next_submit_deadline" not in up  # one upfront submission: no per-stage windows


def test_a_final_candidate_may_have_no_lower_bound_against_the_boss():
    # the boss does not train in the final: a finalist's row has no lower bound and no beats_boss
    up, down = NO_BOSS_MIGRATION.read_text().split("-- migrate:down")
    assert up.startswith("-- migrate:up")
    for column in ("lower_bound", "beats_boss"):
        assert f"ALTER TABLE side_final_candidates ALTER COLUMN {column} DROP NOT NULL;" in up
        assert f"ALTER TABLE side_final_candidates ALTER COLUMN {column} SET NOT NULL;" in down
    source = inspect.getsource(side_tournament.insert_side_final_candidates)
    assert 'row.get("lower_bound")' in source and 'row.get("beats_boss")' in source
    assert "lower_bound DESC NULLS LAST" in inspect.getsource(side_tournament.get_side_final_candidates)


def test_the_cascade_helpers_are_exposed():
    names = {name for name, member in inspect.getmembers(side_tournament, inspect.iscoroutinefunction)}
    assert {
        "get_side_submission_answers",
        "record_side_repo_answers",
        "mark_side_answers_rejected",
        "mark_side_answers_revealed",
        "mark_side_answers_cleaned",
        "mark_side_answers_scanned",
        "record_side_answers_copy_check",
        "start_side_round",
        "get_side_round_result",
        "get_side_round_results",
        "publish_side_round_result",
    } <= names


def test_next_start_model_is_the_winner_or_the_carried_forward_start():
    start = {"start_model_repo": "base", "start_model_revision": "r0", "published_at": "t"}
    assert side_tournament.next_start_model({**start, "carried_forward": False, "winner_repo": "w", "winner_revision": "r1"}) == (
        "w",
        "r1",
    )
    assert side_tournament.next_start_model({**start, "carried_forward": True, "winner_repo": None}) == ("base", "r0")

    with pytest.raises(ValueError):
        side_tournament.next_start_model({**start, "published_at": None})


async def test_a_round_outcome_the_check_refuses_is_refused_before_the_database():

    for winner_hotkey, winner_repo, boss in (("hk", None, False), (None, "repo", False), (None, None, True)):
        with pytest.raises(ValueError):
            await side_tournament.publish_side_round_result("t", 1, None, winner_hotkey, winner_repo, winner_is_boss=boss)


async def test_unknown_stages_are_refused_before_the_database():

    with pytest.raises(ValueError):
        await side_tournament.insert_side_pool("t", "seed", None, [("q1", "r1")], None, stage="r1")
    with pytest.raises(ValueError):
        await side_tournament.get_side_pool("t", None, stage="sql")
    with pytest.raises(ValueError):
        await side_tournament.insert_side_submission(
            "t", "hk", "repo", "c", None, None, stage_answers={"if": {"answers_sha256": ""}}
        )
    with pytest.raises(ValueError):
        await side_tournament.insert_side_submission("t", "hk", "repo", "c", None, None, stage_answers={})


async def test_stamping_a_deployment_on_a_dropped_shard_row_raises_before_anything_is_created():
    """An operator's release-shards dropped the row while a job was between attempts: its next attempt must fail at the
    stamp (which runs before the pod is created), not create a pod no row backs."""

    class Connection:
        def __init__(self, status):
            self.status = status

        async def execute(self, *args):
            return self.status

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class Db:
        def __init__(self, status):
            self.status = status

        async def connection(self):
            return Connection(self.status)

    await side_tournament.set_side_eval_shard_deployment("t", 4, "hk", 0, "runpod-x", Db("UPDATE 1"))
    with pytest.raises(side_tournament.SideEvalShardRowGone):
        await side_tournament.set_side_eval_shard_deployment("t", 4, "hk", 0, "runpod-x", Db("UPDATE 0"))


# Round trip on a throwaway local Postgres (skipped when its binaries are missing).
import shutil  # noqa: E402
from uuid import uuid4  # noqa: E402


def test_the_stage_review_migration_is_a_full_pair_after_the_cascade_one():
    assert SIDE_MIGRATIONS.index(STAGE_REVIEW_MIGRATION) > SIDE_MIGRATIONS.index(CASCADE_MIGRATION)
    up, down = STAGE_REVIEW_MIGRATION.read_text().split("-- migrate:down")
    for column in ("commit_hash", "code_review", "code_review_reason", "code_review_commit"):
        assert f"ADD COLUMN IF NOT EXISTS {column} TEXT" in up
        assert f"DROP COLUMN IF EXISTS {column};" in down
    assert "update_side_answers_code_review" in dir(side_tournament)


def test_the_node_identity_migration_adds_the_coldkey_and_ip_of_an_entry():
    up, down = NODE_IDENTITY_MIGRATION.read_text().split("-- migrate:down")
    assert up.startswith("-- migrate:up")
    for column in ("coldkey", "ip"):
        assert f"ALTER TABLE side_submissions ADD COLUMN IF NOT EXISTS {column} TEXT;" in up
        assert f"ALTER TABLE side_submissions DROP COLUMN IF EXISTS {column};" in down
    for function in (side_tournament.insert_side_submission, side_tournament._insert_cascade_submission):
        assert "coldkey, ip)" in inspect.getsource(function)


def test_the_run_watch_migration_adds_the_shard_clock_and_the_lium_rentals():
    migration = Path(__file__).parents[3] / "validator/db/migrations/20270101160000_side_run_watch.sql"
    up, down = migration.read_text().split("-- migrate:down")
    assert up.startswith("-- migrate:up")
    assert "ALTER TABLE side_eval_shards ADD COLUMN IF NOT EXISTS started_at TIMESTAMPTZ;" in up
    assert "ALTER TABLE side_eval_shards ADD COLUMN IF NOT EXISTS long_run_alerts INTEGER NOT NULL DEFAULT 0;" in up
    assert "CREATE TABLE IF NOT EXISTS side_lium_rentals" in up and "DROP TABLE IF EXISTS side_lium_rentals;" in down
    assert "DROP COLUMN IF EXISTS started_at" in down and "DROP COLUMN IF EXISTS long_run_alerts" in down
    assert "started_at = NOW(), long_run_alerts = 0" in inspect.getsource(side_tournament.reserve_side_eval_shard)
    lease = inspect.getsource(side_tournament.claim_side_benchmark_lease)
    assert "ON CONFLICT" in lease and "RETURNING 1" in lease and "renewed_at" in lease


def test_the_rows_not_graded_migration_adds_the_count_the_clean_stores():
    migration = Path(__file__).parents[3] / "validator/db/migrations/20270102120000_side_answers_rows_not_graded.sql"
    up, down = migration.read_text().split("-- migrate:down")
    assert "ALTER TABLE side_submission_answers ADD COLUMN IF NOT EXISTS rows_not_graded INTEGER;" in up
    assert "DROP COLUMN IF EXISTS rows_not_graded" in down
    assert "rows_not_graded = $8" in inspect.getsource(side_tournament.mark_side_answers_cleaned)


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
        f"DROP TABLE IF EXISTS {', '.join(ALL_SIDE_TABLES)}, tournament_tasks, tournament_rounds, tournaments CASCADE"
    )
    await connection.execute("CREATE TABLE tournaments (tournament_id text PRIMARY KEY)")
    await connection.execute("CREATE TABLE tournament_rounds (round_id text PRIMARY KEY, tournament_id text, round_number int)")
    await connection.execute("CREATE TABLE tournament_tasks (tournament_id text, round_id text, task_id uuid)")
    await connection.execute("INSERT INTO tournaments VALUES ('side_1')")
    for migration in ALL_SIDE_MIGRATIONS:
        await connection.execute(_section("up", migration))
    yield connection
    await connection.close()


async def test_helpers_round_trip(connection: asyncpg.Connection):
    db = _Db(connection)

    assert await side_tournament.insert_side_submission("side_1", "hk", "repo", "c" * 40, "ab" * 32, db) is True
    assert await side_tournament.insert_side_submission("side_1", "hk", "repo2", "d" * 40, "cd" * 32, db) is False
    assert await side_tournament.insert_side_submission("side_1", "hk9", "repo", "c" * 40, None, db, coldkey="ck", ip="1.2.3.4")
    stored = await side_tournament.get_side_submission("side_1", "hk9", db)
    assert (stored["coldkey"], stored["ip"]) == ("ck", "1.2.3.4")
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
    await side_tournament.insert_side_benchmark("side_1", "hk", "tb2", 0.5, db, item_scores=[1.0, None], round_number=1)
    await side_tournament.insert_side_benchmark("side_1", "hk", "tb2", 0.6, db, item_scores=[0.0, 1.0])
    rows = await side_tournament.get_side_benchmarks("side_1", db, benchmark="tb2")
    assert [(row["round_number"], row["item_scores"]) for row in rows] == [(1, [1.0, None]), (4, [0.0, 1.0])]
    assert len(await side_tournament.get_side_benchmarks("side_1", db, round_number=1)) == 1


async def test_the_migration_is_reversible(connection: asyncpg.Connection):
    for migration in reversed(SIDE_MIGRATIONS):
        await connection.execute(_section("down", migration))
        if migration == SHARDS_MIGRATION:
            assert await connection.fetchval("SELECT to_regclass('side_eval_sets')") is None

    for table in ALL_SIDE_TABLES:
        assert await connection.fetchval("SELECT to_regclass($1)", table) is None


async def test_two_stages_of_one_tournament_do_not_see_each_others_pool(connection: asyncpg.Connection):
    db = _Db(connection)
    # The same question id in two stages' pools is two rows; a legacy insert is stage maths.
    await side_tournament.insert_side_pool("side_1", "seed_m", 8, [("q1", "r2"), ("q2", "spare")], db)
    await side_tournament.insert_side_pool(
        "side_1", "seed_i", None, [("q1", "r1"), ("q3", "spare")], db, stage="if", source_ref="if/v1"
    )
    await side_tournament.insert_side_pool("side_1", "seed_c", None, [("c1", "final")], db, stage="code", source_ref="code/v1")
    # A re-insert keeps the stored rows (first draw stands).
    await side_tournament.insert_side_pool("side_1", "other", None, [("q1", "spare")], db, stage="if")

    assert [(r["question_id"], r["split"], r["seed"]) for r in await side_tournament.get_side_pool("side_1", db, stage="if")] == [
        ("q1", "r1", "seed_i"),
        ("q3", "spare", "seed_i"),
    ]
    maths = await side_tournament.get_side_pool("side_1", db, stage="maths")
    assert [(r["question_id"], r["build_id"], r["source_ref"]) for r in maths] == [("q1", 8, None), ("q2", 8, None)]
    assert len(await side_tournament.get_side_pool("side_1", db)) == 5
    assert await side_tournament.get_side_pool_drawn_at("side_1", db, stage="code") is not None
    assert await side_tournament.get_side_pool_drawn_at("side_1", db, stage="maths") is not None

    for round_number, stage in ((1, "if"), (2, "maths"), (4, "code")):
        task_id = str(uuid4())
        round_id = f"side_1_round_{round_number:03d}"
        await connection.execute("INSERT INTO tournament_rounds VALUES ($1, 'side_1', $2)", round_id, round_number)
        await connection.execute("INSERT INTO tournament_tasks VALUES ('side_1', $1, $2)", round_id, task_id)
        number, rows = await side_tournament.get_side_round_pool_for_task(task_id, db)
        assert number == round_number and rows and {row["stage"] for row in rows} == {stage}
        assert await side_tournament.get_side_round_number_for_task(task_id, db) == round_number

    # Round 3 is held by no stage: no rows.
    await connection.execute("INSERT INTO tournament_rounds VALUES ('side_1_round_003', 'side_1', 3)")
    task_id = str(uuid4())
    await connection.execute("INSERT INTO tournament_tasks VALUES ('side_1', 'side_1_round_003', $1)", task_id)
    assert await side_tournament.get_side_round_pool_for_task(task_id, db) == (3, [])
    assert await side_tournament.get_side_round_number_for_task(str(uuid4()), db) is None

    with pytest.raises(asyncpg.CheckViolationError):
        await connection.execute(
            "INSERT INTO side_pool (tournament_id, question_id, seed, split, stage) VALUES ('side_1', 'x', 's', 'r1', 'r3')"
        )


async def test_the_answers_read_from_a_repo_are_stored_in_one_go(connection: asyncpg.Connection):
    db = _Db(connection)
    assert await side_tournament.insert_side_submission("side_1", "hk", "repo", "c" * 40, None, db)
    assert await side_tournament.get_side_submission_answers("side_1", db) == []  # nothing before the reveal
    records = {
        "if": {"answers_sha256": "a" * 64, "answers_object_key": "side/side_1/if/hk/raw.json", "rows_submitted": 5},
        "code": {"answers_sha256": "", "rejected_reason": "answers/code/a.json is a Git LFS pointer"},
    }
    await side_tournament.record_side_repo_answers("side_1", "hk", records, db)
    entry = await side_tournament.get_side_submission("side_1", "hk", db)
    assert entry["revealed_at"] is not None and entry["rejected_at"] is None
    rows = {r["stage"]: r for r in await side_tournament.get_side_submission_answers("side_1", db)}
    assert set(rows) == {"if", "code"}  # maths had no files: no row, no answers
    assert rows["if"]["revealed_at"] and rows["if"]["rows_submitted"] == 5 and rows["if"]["rejected_at"] is None
    assert rows["if"]["answers_object_key"] == "side/side_1/if/hk/raw.json" and rows["if"]["answers_url"] is None
    assert rows["code"]["rejected_at"] and "LFS" in rows["code"]["rejected_reason"] and rows["code"]["revealed_at"] is None
    # A second call (a retried pass) keeps the rows it finds.
    await side_tournament.record_side_repo_answers("side_1", "hk", {"if": {"answers_sha256": "b" * 64}}, db)
    (if_row,) = await side_tournament.get_side_submission_answers("side_1", db, stage="if")
    assert if_row["answers_sha256"] == "a" * 64


async def test_per_stage_answers_round_trip(connection: asyncpg.Connection):
    db = _Db(connection)
    answers = {"if": {"answers_sha256": "a" * 64, "answers_url": "https://x/if"}, "code": {"answers_sha256": "c" * 64}}
    assert await side_tournament.insert_side_submission("side_1", "hk", "repo", "c" * 40, None, db, stage_answers=answers)
    # The first commit stands: neither the entry nor its stage rows change.
    again = {"if": {"answers_sha256": "b" * 64}, "maths": {"answers_sha256": "d" * 64}}
    assert not await side_tournament.insert_side_submission("side_1", "hk", "repo2", "d" * 40, None, db, stage_answers=again)
    assert (await side_tournament.get_side_submission("side_1", "hk", db))["answers_sha256"] is None

    rows = await side_tournament.get_side_submission_answers("side_1", db)
    assert [(r["stage"], r["answers_sha256"]) for r in rows] == [("code", "c" * 64), ("if", "a" * 64)]

    assert await side_tournament.mark_side_answers_revealed("side_1", "hk", "if", "side/side_1/if/hk/raw.json", 10, db)
    assert await side_tournament.mark_side_answers_cleaned("side_1", "hk", "if", 2, 1, db, rows_scored=7, mean_row_score=0.5)
    assert await side_tournament.mark_side_answers_scanned("side_1", "hk", "if", 3, db)
    assert not await side_tournament.mark_side_answers_scanned("side_1", "hk", "maths", 3, db)  # no maths file
    await side_tournament.update_side_submission_code_review("side_1", "hk", "clean", None, db)
    await side_tournament.record_side_answers_copy_check("side_1", "if", {"hk": {"pairs": []}}, {"hk": "copies"}, db)
    assert await side_tournament.mark_side_answers_rejected("side_1", "hk", "code", "bad file", db)

    (if_row,) = await side_tournament.get_side_submission_answers("side_1", db, stage="if", hotkey="hk")
    assert (if_row["rows_submitted"], if_row["rows_dropped_pool"], if_row["rows_dropped_clean"], if_row["rows_dropped_scan"]) == (
        10,
        2,
        1,
        3,
    )
    assert (if_row["rows_scored"], if_row["mean_row_score"], if_row["copy_check"]) == (7, 0.5, {"pairs": []})
    assert if_row["cleaned_at"] and if_row["scanned_at"] and if_row["copy_checked_at"] and not if_row["rejected_at"]
    (code_row,) = await side_tournament.get_side_submission_answers("side_1", db, stage="code")
    assert code_row["answers_url"] == "https://x/code" and code_row["rejected_reason"] == "bad file"
    entry = await side_tournament.get_side_submission("side_1", "hk", db)
    assert entry["code_review"] == "needs_review" and entry["code_review_reason"] == "if: copies"
    assert entry["rejected_at"] is None  # a stage file's rejection is not the entry's

    # A legacy entry (single stage) still works next to it.
    assert await side_tournament.insert_side_submission("side_1", "hk2", "repo", "e" * 40, "f" * 64, db)
    assert await side_tournament.get_side_submission_answers("side_1", db, hotkey="hk2") == []


async def test_round_results_relay(connection: asyncpg.Connection):
    db = _Db(connection)
    row = await side_tournament.start_side_round("side_1", 1, "if", "base/model", db, start_model_revision="r0")
    assert (row["stage"], row["start_model_repo"], row["published_at"]) == ("if", "base/model", None)
    # The first start stands.
    assert (await side_tournament.start_side_round("side_1", 1, "if", "other", db))["start_model_repo"] == "base/model"
    assert not await side_tournament.publish_side_round_result("side_1", 2, db, "hk", "repo")  # no start row

    gates = {"maths": {"challenger_mean": 0.5, "boss_mean": 0.4}}
    assert await side_tournament.publish_side_round_result(
        "side_1",
        1,
        db,
        "hk",
        "hk/r1",
        "rev1",
        advanced_hotkeys=["hk", "boss"],
        gates=gates,
        gates_passed=True,
        candidates_tried=[{"hotkey": "hk", "passed": True}],
        boss_head_to_heads={"hk": {"beats_boss": True, "lower_bound": 0.01, "mean_gap": 0.1, "n_questions": 500}},
    )
    assert not await side_tournament.publish_side_round_result("side_1", 1, db, None, None)  # published once
    r1 = await side_tournament.get_side_round_result("side_1", 1, db)
    assert r1["gates"] == gates and r1["advanced_hotkeys"] == ["hk", "boss"] and r1["candidates_tried"][0]["hotkey"] == "hk"
    assert r1["boss_head_to_heads"]["hk"]["beats_boss"] is True
    assert (await side_tournament.get_side_round_results("side_1", db))[0]["boss_head_to_heads"]["hk"]["n_questions"] == 500
    assert side_tournament.next_start_model(r1) == ("hk/r1", "rev1")

    await side_tournament.start_side_round("side_1", 2, "maths", "hk/r1", db)
    assert await side_tournament.publish_side_round_result("side_1", 2, db, None, None, gates_passed=False)
    r2 = await side_tournament.get_side_round_result("side_1", 2, db)
    assert r2["carried_forward"] and side_tournament.next_start_model(r2) == ("hk/r1", None)

    await side_tournament.start_side_round("side_1", 4, "code", "hk/r1", db)
    assert await side_tournament.publish_side_round_result("side_1", 4, db, "boss_hk", "boss/final", winner_is_boss=True)
    assert [r["round_number"] for r in await side_tournament.get_side_round_results("side_1", db)] == [1, 2, 4]

    with pytest.raises(asyncpg.UniqueViolationError):  # one round per stage
        await side_tournament.start_side_round("side_1", 3, "code", "x", db)
    await connection.execute("INSERT INTO tournaments VALUES ('side_2')")
    with pytest.raises(asyncpg.CheckViolationError):  # published without an outcome
        await connection.execute(
            "INSERT INTO side_round_results (tournament_id, round_number, stage, start_model_repo, published_at) "
            "VALUES ('side_2', 1, 'if', 'x', NOW())"
        )


async def test_the_cascade_migration_down_keeps_the_single_stage_data(connection: asyncpg.Connection):
    db = _Db(connection)
    await side_tournament.insert_side_pool("side_1", "s", 8, [("q1", "r1")], db)
    await side_tournament.insert_side_pool("side_1", "s", None, [("q1", "r1")], db, stage="if")
    assert await side_tournament.insert_side_submission("side_1", "legacy", "repo", "c" * 40, "a" * 64, db)
    await side_tournament.insert_side_submission(
        "side_1", "cascade", "repo", "c" * 40, None, db, stage_answers={"if": {"answers_sha256": "b" * 64}}
    )
    await side_tournament.start_side_round("side_1", 1, "if", "base", db)

    await connection.execute(_section("down", CASCADE_MIGRATION))
    assert await connection.fetchval("SELECT to_regclass('side_round_results')") is None
    assert await connection.fetchval("SELECT to_regclass('side_submission_answers')") is None
    assert [tuple(r) for r in await connection.fetch("SELECT question_id, build_id FROM side_pool")] == [("q1", 8)]
    assert [r["hotkey"] for r in await connection.fetch("SELECT hotkey FROM side_submissions")] == ["legacy"]

    await connection.execute(_section("up", CASCADE_MIGRATION))  # up again over the kept data
    assert [(r["question_id"], r["stage"]) for r in await side_tournament.get_side_pool("side_1", db)] == [("q1", "maths")]


async def test_stage_commits_and_their_reviews_round_trip(connection: asyncpg.Connection):
    db = _Db(connection)
    answers = {"if": {"answers_sha256": "a" * 64}, "code": {"answers_sha256": "c" * 64, "commit_hash": "f" * 40}}
    assert await side_tournament.insert_side_submission("side_1", "hk", "repo", "e" * 40, None, db, stage_answers=answers)
    rows = {r["stage"]: r for r in await side_tournament.get_side_submission_answers("side_1", db)}
    assert rows["if"]["commit_hash"] is None and rows["code"]["commit_hash"] == "f" * 40
    assert rows["code"]["code_review"] is None

    await side_tournament.update_side_answers_code_review("side_1", "hk", "code", "pending", "bank", "f" * 40, db)
    (code,) = await side_tournament.get_side_submission_answers("side_1", db, stage="code")
    assert (code["code_review"], code["code_review_reason"], code["code_review_commit"]) == ("pending", "bank", "f" * 40)
    with pytest.raises(RuntimeError):
        await side_tournament.update_side_answers_code_review("side_1", "hk", "maths", "clean", None, "e" * 40, db)


async def test_an_operator_retry_clears_the_failed_nodes_of_lium_rentals_and_keeps_the_held_ones(connection: asyncpg.Connection):
    db = _Db(connection)
    await connection.execute("DELETE FROM side_lium_rentals")
    await side_tournament.put_side_lium_rental("a", {"failed_executors": ["e1"], "held_executors": ["h1"]}, db)
    await side_tournament.put_side_lium_rental("b", {"failed_executors": [], "pod_id": "p"}, db)
    await side_tournament.put_side_lium_rental("c", {"pod_id": "q"}, db)
    assert await side_tournament.clear_side_lium_failed_executors(db) == 1
    assert await side_tournament.get_side_lium_rental("a", db) == {"failed_executors": [], "held_executors": ["h1"]}
    assert await side_tournament.get_side_lium_rental("c", db) == {"pod_id": "q"}


async def test_a_stale_shard_row_is_dropped_only_while_it_still_runs_on_the_same_deployment(connection: asyncpg.Connection):
    db = _Db(connection)
    await connection.execute("DELETE FROM side_eval_shards")
    for shard, deployment_id in ((0, "runpod-old"), (1, None), (2, "runpod-new")):
        await connection.execute(
            "INSERT INTO side_eval_shards (tournament_id, round_number, hotkey, shard, status, deployment_id, revision, set_hash)"
            " VALUES ('side_1', 4, 'hk', $1, 'running', $2, 'r', 's')",
            shard,
            deployment_id,
        )
    assert await side_tournament.drop_stale_side_eval_shard("side_1", 4, "hk", 0, "runpod-other", db) is False
    assert await side_tournament.drop_stale_side_eval_shard("side_1", 4, "hk", 0, None, db) is False
    assert await side_tournament.drop_stale_side_eval_shard("side_1", 4, "hk", 0, "runpod-old", db) is True
    assert await side_tournament.drop_stale_side_eval_shard("side_1", 4, "hk", 1, "runpod-old", db) is False
    assert await side_tournament.drop_stale_side_eval_shard("side_1", 4, "hk", 1, None, db) is True
    # Listed as stale on runpod-old, re-launched meanwhile under runpod-new: kept.
    assert await side_tournament.drop_stale_side_eval_shard("side_1", 4, "hk", 2, "runpod-old", db) is False
    assert [row["shard"] for row in await connection.fetch("SELECT shard FROM side_eval_shards")] == [2]
    # A job whose row was dropped cannot stamp a new deployment on it: it fails before creating the deployment.
    with pytest.raises(side_tournament.SideEvalShardRowGone):
        await side_tournament.set_side_eval_shard_deployment("side_1", 4, "hk", 0, "runpod-attempt-2", db)
    await side_tournament.set_side_eval_shard_deployment("side_1", 4, "hk", 2, "runpod-attempt-2", db)
    assert await connection.fetchval("SELECT deployment_id FROM side_eval_shards WHERE shard = 2") == "runpod-attempt-2"
