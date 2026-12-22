#!/usr/bin/env python3
"""Store the boss head-to-heads of tournaments that completed without them.

A tournament that plays the round plan stores, when it completes, the head-to-heads against the boss of the miners in 2nd
and 3rd place (validator/tournament/boss_head_to_heads.py); each win adds a bonus to that place's share of the pool. This
tool computes and stores the same rows for a tournament that has none, from its stored results and final positions. A
place that already has rows is left as it is. The Affine task flags and the top scorer of each Affine task (the Affine task
prize) are set as at completion, but only for a tournament with no rows at all: a tournament that already has rows never
gains a prize.

Usage
-----
    # Dry run (default): print the rows that would be stored for the latest completed text, image and compression
    # tournaments. Writes nothing.
    python -m ops.tools.tournament.backfill_boss_head_to_heads

    # Dry run for specific tournament ids.
    python -m ops.tools.tournament.backfill_boss_head_to_heads tourn_add1dc83b8fd58b0_20260831

    # Store the rows.
    python -m ops.tools.tournament.backfill_boss_head_to_heads --apply

Reads DATABASE_URL from .vali.env. Does not touch the chain or upload anything.
"""

import argparse
import asyncio

from dotenv import load_dotenv
from redis.asyncio import Redis

from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.db.sql.tournaments import get_boss_head_to_heads
from validator.db.sql.tournaments import get_latest_completed_tournament
from validator.db.sql.tournaments import get_tournament
from validator.db.sql.tournaments import get_tournament_participants
from validator.tournament.boss_head_to_heads import boss_head_to_head_records
from validator.tournament.boss_head_to_heads import record_boss_head_to_heads
from validator.tournament.constants import LATEST_TOURNAMENTS_CACHE_KEY
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import TournamentType


logger = get_logger(__name__)


def _affine_label(record: BossHeadToHeadRecord) -> str:
    if not record.is_affine_task:
        return ""
    if record.wins_affine_prize:
        return "  affine task, top scorer: PRIZE"
    return "  affine task, top scorer" if record.affine_top_scorer else "  affine task"


def _print_records(records: list[BossHeadToHeadRecord]) -> None:
    for record in records:
        place = record.final_position if record.final_position is not None else "-"
        print(
            f"    place {place}  {record.hotkey}  round {record.round_number}  task {record.task_id}  "
            f"{record.outcome.value}{_affine_label(record)}"
        )
    for position in (2, 3):
        placed = [record for record in records if record.final_position == position]
        print(f"  place {position}: {sum(1 for record in placed if record.is_win)} win(s) of {len(placed)} head-to-head(s)")
    for record in records:
        if record.wins_affine_prize:
            print(f"  affine task prize: {record.hotkey} (place {record.final_position}) on task {record.task_id}")


# The validator's Redis, as validator/app/config.py connects to it.
REDIS_HOST = "localhost"


async def clear_latest_details_cache() -> None:
    """The latest-details endpoint caches its payload for an hour; drop it so stored head-to-heads show at once."""
    redis_db = Redis(host=REDIS_HOST)
    try:
        await redis_db.delete(LATEST_TOURNAMENTS_CACHE_KEY)
    finally:
        await redis_db.aclose()
    print(f"Cleared the cached latest tournament details ({LATEST_TOURNAMENTS_CACHE_KEY})")


async def backfill_tournament(tournament_id: str, apply: bool, psql_db: PSQLDB) -> bool:
    tournament = await get_tournament(tournament_id, psql_db)
    if not tournament:
        logger.error(f"[{tournament_id}] not found; skipping")
        return False

    print(f"\n=== {tournament.tournament_type.value.upper()}  {tournament_id} ===")

    participants = await get_tournament_participants(tournament_id, psql_db)
    by_position = {p.final_position: p.hotkey for p in participants if p.final_position is not None}
    winner, second_place, third_place = by_position.get(1), by_position.get(2), by_position.get(3)
    print(f"  position 1: {by_position.get(1)}")
    print(f"  position 2: {second_place}")
    print(f"  position 3: {third_place}")

    stored = await get_boss_head_to_heads(tournament_id, psql_db)
    stored_places = {(record.final_position, record.hotkey) for record in stored}
    if (2, second_place) in stored_places:
        second_place = None
    if (3, third_place) in stored_places:
        third_place = None
    if stored:
        print(f"  {len(stored)} head-to-head(s) already stored; those places are kept")
        _print_records(stored)
    if second_place is None and third_place is None:
        print("  nothing to backfill")
        return False

    if not apply:
        records = await boss_head_to_head_records(
            tournament, second_place, third_place, psql_db, winner=winner, with_affine_prize=not stored
        )
        if not records:
            print("  -> no head-to-heads to store; the places are paid their base shares")
            return False
        _print_records(records)
        print("  (dry run: pass --apply to store these rows)")
        return False

    await record_boss_head_to_heads(tournament_id, second_place, third_place, psql_db, winner=winner)
    stored = await get_boss_head_to_heads(tournament_id, psql_db)
    if not stored:
        print("  -> nothing stored; the places are paid their base shares")
        return False
    _print_records(stored)
    print(f"  APPLIED: {len(stored)} head-to-head(s) stored")
    return True


async def main() -> None:
    parser = argparse.ArgumentParser(description="Store the boss head-to-heads of completed tournaments that have none.")
    parser.add_argument(
        "tournament_ids",
        nargs="*",
        help="Specific tournament ids. Defaults to the latest completed text, image and compression tournaments.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Store the computed head-to-heads (default is a dry run).",
    )
    args = parser.parse_args()

    load_dotenv(".vali.env")

    psql_db = PSQLDB()
    await psql_db.connect()
    try:
        tournament_ids = args.tournament_ids
        if not tournament_ids:
            tournament_ids = []
            for tournament_type in (TournamentType.TEXT, TournamentType.IMAGE, TournamentType.QUANT):
                latest = await get_latest_completed_tournament(psql_db, tournament_type)
                if latest:
                    tournament_ids.append(latest.tournament_id)
                else:
                    logger.warning(f"No completed {tournament_type.value} tournament found")

        if not args.apply:
            print("DRY RUN - no database writes. Re-run with --apply to persist.")

        stored = [await backfill_tournament(tournament_id, args.apply, psql_db) for tournament_id in tournament_ids]
        if any(stored):
            await clear_latest_details_cache()
    finally:
        await psql_db.close()


if __name__ == "__main__":
    asyncio.run(main())
