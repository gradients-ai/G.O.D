"""Head-to-heads against the boss of the miners in the paid places (2nd, 3rd), stored when a tournament completes.

The share of a type's pool paid to 2nd and 3rd place grows with each task that miner won head-to-head against the boss
(scoring.tournaments.place_share). A win is the crown rule's win (crown.HeadToHeadOutcome.WIN), read by the same function
the crown is decided on (round_results.challenger_head_to_heads):

- 2nd place: the task of each of rounds 1-3 and, when it played the boss round, every boss-round task that was created. A
  tournament that ended after round 3 has no boss round, and a text boss round whose big task was never created has none
  for it; only the tasks actually played have a row.
- 3rd place: the task of each of rounds 1-3.

The boss itself has no rows: when the crown was taken the old boss holds 2nd and is paid the base share, and 3rd's rows are
its head-to-heads against that old boss.

The outcomes are computed once, when the tournament completes, and stored (tournament_boss_head_to_heads); the weight setter
and the auditors read the stored rows, so a completed tournament pays the same whatever the crown code later becomes. Only a
tournament that plays the round plan has rows. A tournament with none pays every place its base share.
"""

from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.db.sql.tournaments import get_boss_head_to_heads
from validator.db.sql.tournaments import get_tournament
from validator.db.sql.tournaments import get_tournament_rounds
from validator.db.sql.tournaments import get_tournament_tasks
from validator.db.sql.tournaments import store_boss_head_to_heads
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import TournamentData
from validator.tournament.round_results import boss_round_tasks_played_by
from validator.tournament.round_results import challenger_head_to_heads
from validator.tournament.round_results import plays_round_plan


logger = get_logger(__name__)

_SECOND_PLACE = 2
_THIRD_PLACE = 3


async def _round_number_by_task(tournament_id: str, psql_db: PSQLDB) -> dict[str, int]:
    round_numbers: dict[str, int] = {}
    for round_data in await get_tournament_rounds(tournament_id, psql_db):
        for task in await get_tournament_tasks(round_data.round_id, psql_db):
            round_numbers[str(task.task_id)] = round_data.round_number
    return round_numbers


async def _place_records(
    tournament: TournamentData, hotkey: str, final_position: int, round_numbers: dict[str, int], psql_db: PSQLDB
) -> list[BossHeadToHeadRecord]:
    """The records of one paid place. Never raises: a task that cannot be decided has no record, which is a non-win, and when
    the head-to-heads cannot be read at all the place has none."""
    try:
        boss_round_tasks = (
            await boss_round_tasks_played_by(tournament.tournament_id, hotkey, psql_db)
            if final_position == _SECOND_PLACE
            else []
        )
        head_to_heads = await challenger_head_to_heads(tournament, hotkey, boss_round_tasks, psql_db)
    except Exception as e:
        logger.error(
            f"Tournament {tournament.tournament_id}: head-to-heads of place {final_position} {hotkey} could not be read "
            f"({type(e).__name__}: {e}); it is paid its base share"
        )
        return []
    if head_to_heads.faulted_task_ids:
        logger.warning(
            f"Tournament {tournament.tournament_id}: place {final_position} {hotkey} has no decided head-to-head on task(s) "
            f"{', '.join(head_to_heads.faulted_task_ids)} (evaluation fault); they count as non-wins"
        )
    records: list[BossHeadToHeadRecord] = []
    for head_to_head in head_to_heads.decided:
        round_number = round_numbers.get(head_to_head.task_id)
        if round_number is None:
            logger.error(
                f"Tournament {tournament.tournament_id}: task {head_to_head.task_id} belongs to no round; no head-to-head "
                f"is stored for it"
            )
            continue
        records.append(
            BossHeadToHeadRecord(
                hotkey=hotkey,
                final_position=final_position,
                task_id=head_to_head.task_id,
                round_number=round_number,
                outcome=head_to_head.outcome,
            )
        )
    return records


async def boss_head_to_head_records(
    tournament: TournamentData, second_place: str | None, third_place: str | None, psql_db: PSQLDB
) -> list[BossHeadToHeadRecord]:
    """The head-to-heads against the boss of the miners in 2nd and 3rd place, from stored results. An empty place and the
    boss's own placeholder are skipped. Nothing for a tournament that does not play the round plan."""
    if not await plays_round_plan(tournament, psql_db):
        logger.info(f"Tournament {tournament.tournament_id} does not play the round plan; it has no boss head-to-heads")
        return []
    placed = [
        (position, hotkey)
        for position, hotkey in ((_SECOND_PLACE, second_place), (_THIRD_PLACE, third_place))
        if hotkey is not None and hotkey != EMISSION_BURN_HOTKEY
    ]
    if not placed:
        return []
    round_numbers = await _round_number_by_task(tournament.tournament_id, psql_db)
    records: list[BossHeadToHeadRecord] = []
    for position, hotkey in placed:
        place_records = await _place_records(tournament, hotkey, position, round_numbers, psql_db)
        wins = sum(1 for record in place_records if record.is_win)
        logger.info(
            f"Tournament {tournament.tournament_id} boss head-to-heads: place {position} {hotkey} won {wins} of "
            f"{len(place_records)}"
        )
        records.extend(place_records)
    return records


async def record_boss_head_to_heads(
    tournament_id: str, second_place: str | None, third_place: str | None, psql_db: PSQLDB
) -> None:
    """Store the head-to-heads against the boss of the miners in 2nd and 3rd place, for each place that has none stored yet:
    a place's stored rows are never recomputed, and a place left without rows by an earlier failure is filled by the next
    call. Never raises: a failure is logged and nothing is stored for the places affected, so they are paid their base
    shares."""
    try:
        stored = {(record.final_position, record.hotkey) for record in await get_boss_head_to_heads(tournament_id, psql_db)}
        if (_SECOND_PLACE, second_place) in stored:
            second_place = None
        if (_THIRD_PLACE, third_place) in stored:
            third_place = None
        if second_place is None and third_place is None and stored:
            logger.info(f"Tournament {tournament_id} already has its boss head-to-heads stored; they are kept")
            return
        tournament = await get_tournament(tournament_id, psql_db)
        if tournament is None:
            logger.error(f"Tournament {tournament_id} not found; no boss head-to-heads stored")
            return
        records = await boss_head_to_head_records(tournament, second_place, third_place, psql_db)
        if records:
            await store_boss_head_to_heads(tournament_id, records, psql_db)
    except Exception as e:
        logger.error(
            f"Tournament {tournament_id}: boss head-to-heads not stored ({type(e).__name__}: {e}); places 2 and 3 are paid "
            f"their base shares"
        )
