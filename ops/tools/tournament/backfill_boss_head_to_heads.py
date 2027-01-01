#!/usr/bin/env python3
"""Store the boss head-to-heads of tournaments that completed without them.

A tournament that plays the round plan stores, when it completes, the head-to-heads against the boss of the miners in 2nd
and 3rd place (validator/tournament/boss_head_to_heads.py); each win adds a bonus to that place's share of the pool. This
tool computes and stores the same rows for a tournament that has none, from its stored results and final positions. A
place that already has rows is left as it is.

The Affine task prize is not decided by default: every row the tool stores has ``is_affine_task`` and ``affine_top_scorer``
False, so a win on an Affine task is paid as an ordinary win and no miner gains a prize. With ``--decide-affine-prize`` the
tool decides it as completion does (the Affine tasks flagged, the top scorer of each marked, 1st and a challenger
disqualified by the stored boss-round code review excluded), but only for a tournament with no rows at all: a tournament
that already has rows never gains a prize, and the places it fills get both flags False. Use the flag only for a tournament
whose completion stored nothing because the prize could not be decided (the validator logs "the Affine task prize cannot
be decided" and sends a Discord alert naming the command), never on a tournament that completed before the prize existed.
The flag needs explicit tournament ids: without them the tool exits with an error and changes nothing. A tournament with
no winner yet (``winner_hotkey`` not set: still completing, or a wrong id) is refused and nothing changes, since rows
stored before completion would stop completion deciding the prize; after a failed completion alert, run the command once
the tournament shows its winner. With the flag, a tournament with no rows is decided even when 2nd and 3rd are both empty,
since the prize of a top scorer outside the top three is still decidable there, and the tool says before writing that it
will decide the prize for that tournament.

Usage
-----
    # Dry run (default): print the rows that would be stored for the latest completed text, image and compression
    # tournaments. Writes nothing.
    python -m ops.tools.tournament.backfill_boss_head_to_heads

    # Dry run for specific tournament ids.
    python -m ops.tools.tournament.backfill_boss_head_to_heads tourn_add1dc83b8fd58b0_20260831

    # Store the rows.
    python -m ops.tools.tournament.backfill_boss_head_to_heads --apply

    # Store the rows of a tournament with none, deciding the Affine task prize as completion does.
    python -m ops.tools.tournament.backfill_boss_head_to_heads tourn_add1dc83b8fd58b0_20260831 --decide-affine-prize --apply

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
from validator.db.sql.tournaments import get_tournament_pairs
from validator.db.sql.tournaments import get_tournament_participant
from validator.db.sql.tournaments import get_tournament_participants
from validator.db.sql.tournaments import get_tournament_rounds
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament.boss_head_to_heads import AffinePrizeUndecided
from validator.tournament.boss_head_to_heads import boss_head_to_head_records
from validator.tournament.boss_head_to_heads import record_boss_head_to_heads
from validator.tournament.challenger_code_review import resolve_stored_boss_code_review
from validator.tournament.constants import LATEST_TOURNAMENTS_CACHE_KEY
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import TournamentData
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


async def prize_excluded(tournament: TournamentData, psql_db: PSQLDB) -> list[str] | None:
    """The miners that may not take the Affine task prize, as tournament_manager excludes them at completion: the boss-round
    challenger when the stored boss-round code review disqualifies it (resolve_stored_boss_code_review). None when the
    challenger cannot be found while the review could disqualify it."""
    final_round = next((r for r in await get_tournament_rounds(tournament.tournament_id, psql_db) if r.is_final_round), None)
    if final_round is None:
        return []  # ended after round 3: completion excludes nobody
    hotkeys = {
        hotkey for pair in await get_tournament_pairs(final_round.round_id, psql_db) for hotkey in (pair.hotkey1, pair.hotkey2)
    }
    challengers = [hotkey for hotkey in hotkeys if hotkey != EMISSION_BURN_HOTKEY]
    challenger = (
        await get_tournament_participant(tournament.tournament_id, challengers[0], psql_db) if len(challengers) == 1 else None
    )
    if challenger is None:
        return [] if tournament.code_review in (None, "clean", "rejected") else None
    decision = await resolve_stored_boss_code_review(tournament, final_round, challenger, psql_db)
    if decision.halt:
        return None
    return [challenger.hotkey] if decision.disqualified else []


async def backfill_tournament(tournament_id: str, apply: bool, psql_db: PSQLDB, decide_affine_prize: bool = False) -> bool:
    tournament = await get_tournament(tournament_id, psql_db)
    if not tournament:
        logger.error(f"[{tournament_id}] not found; skipping")
        return False

    print(f"\n=== {tournament.tournament_type.value.upper()}  {tournament_id} ===")
    if decide_affine_prize and not tournament.winner_hotkey:
        # Rows stored before completion would stop completion from deciding the prize itself.
        print("  -> REFUSED: the tournament has no winner yet, so the Affine task prize is not decided; nothing changed")
        return False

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
    decide = decide_affine_prize and not stored
    if second_place is None and third_place is None and not decide:
        print("  nothing to backfill")
        return False

    excluded: list[str] = []
    if decide_affine_prize and stored:
        print("  rows already stored: the Affine task prize is not decided, new rows get both Affine flags False")
    if decide:
        excluded = await prize_excluded(tournament, psql_db)
        if excluded is None:
            print("  -> the boss-round challenger or its code review cannot be resolved; the Affine task prize is not decided")
            return False
        print(
            f"  This WILL DECIDE the Affine task prize for {tournament_id}, as at completion; excluded from it: "
            f"{excluded or 'nobody'}"
        )
    else:
        print("  Affine task prize not decided: every stored row has both Affine flags False")

    if not apply:
        try:
            records = await boss_head_to_head_records(
                tournament, second_place, third_place, psql_db, winner=winner, with_affine_prize=decide, prize_excluded=excluded
            )
        except AffinePrizeUndecided as e:
            print(f"  -> the Affine task prize cannot be decided ({e}); nothing would be stored")
            return False
        if not records:
            print("  -> no head-to-heads to store; the places are paid their base shares")
            return False
        _print_records(records)
        print("  (dry run: pass --apply to store these rows)")
        return False

    await record_boss_head_to_heads(
        tournament_id,
        second_place,
        third_place,
        psql_db,
        winner=winner,
        prize_excluded=excluded,
        decide_affine_prize=decide,
    )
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
    parser.add_argument(
        "--decide-affine-prize",
        action="store_true",
        help=(
            "Decide the Affine task prize as completion does, for a tournament with no rows at all (default: every row "
            "stored has both Affine flags False). Needs explicit tournament ids."
        ),
    )
    args = parser.parse_args()
    if args.decide_affine_prize and not args.tournament_ids:
        parser.error("--decide-affine-prize needs explicit tournament ids; nothing was changed")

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

        stored = [
            await backfill_tournament(tournament_id, args.apply, psql_db, args.decide_affine_prize)
            for tournament_id in tournament_ids
        ]
        if any(stored):
            await clear_latest_details_cache()
    finally:
        await psql_db.close()


if __name__ == "__main__":
    asyncio.run(main())
