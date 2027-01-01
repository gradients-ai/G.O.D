"""Head-to-heads against the boss of the miners in the paid places (2nd, 3rd) and of the top scorer of each Affine task,
stored when a tournament completes.

The share of a type's pool paid to 2nd and 3rd place grows with each task that miner won head-to-head against the boss
(scoring.tournaments.place_share). A win is the crown rule's win (crown.HeadToHeadOutcome.WIN), read by the same function
the crown is decided on (round_results.challenger_head_to_heads):

- 2nd place: the task of each of rounds 1-3 and, when it played the boss round, every boss-round task that was created. A
  tournament that ended after round 3 has no boss round, and a text boss round whose big task was never created has none
  for it; only the tasks actually played have a row.
- 3rd place: the task of each of rounds 1-3.

The boss itself has no rows: when the crown was taken the old boss holds 2nd and is paid the base share, and 3rd's rows are
its head-to-heads against that old boss.

Each row says whether its task is an Affine task (affine_tasks.is_affine_task). On each Affine task the miner with the best
score on it among the miners other than the boss (round_results.task_top_scorers; a tie goes to the better place) has its
row marked ``affine_top_scorer``: a win on it earns the Affine task prize. A top scorer in 2nd or 3rd is marked on its place
row; one outside the top three gets a row of its own for that task, with no place, its head-to-head read by the same
function as the round's boss comparisons (round_results.round_task_boss_comparisons). A top scorer in 1st gets nothing:
the prize would come out of its own share.

The prize is decided once, by the call that stores a tournament's first rows (the deciding call), and only when the caller
asks for it (``decide_affine_prize``; the completion path does, the backfill tool only with its opt-in flag). The invariant:

    A row has ``is_affine_task`` True only if it was written by the deciding call, which also decided the top scorer of
    every Affine task. Every row written by any other call (a place filled later, a tournament with rows already, a call
    that does not decide the prize) has both flags False and is paid as an ordinary win.

So 2nd never holds an Affine row whose top scorer was left undecided. To keep it, the deciding call stores nothing at all
when it cannot decide: when telling whether a task is an Affine task fails, or, on a tournament with an Affine task, when
the head-to-heads of a place or the top scorer of an Affine task cannot be read. It logs an error and the next call decides
everything. At completion there is no next call (tournament_manager calls once, before the placements set the re-entry
guard), so the call itself tries AFFINE_PRIZE_ATTEMPTS times (on any failure, not only an undecided prize); when all fail
it alerts Discord and the tournament's rows wait for ops/tools/tournament/backfill_boss_head_to_heads.py with its opt-in
flag, run once the tournament shows its winner.

The outcomes are computed once, when the tournament completes, and stored (tournament_boss_head_to_heads); the weight setter
and the auditors read the stored rows, so a completed tournament pays the same whatever the crown code later becomes. Only a
tournament that plays the round plan has rows. A tournament with none pays every place its base share.
"""

import asyncio
from collections.abc import Collection
from typing import NamedTuple

from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.db.sql.tasks import get_task
from validator.db.sql.tournaments import get_boss_head_to_heads
from validator.db.sql.tournaments import get_tournament
from validator.db.sql.tournaments import get_tournament_rounds
from validator.db.sql.tournaments import get_tournament_tasks
from validator.db.sql.tournaments import store_boss_head_to_heads
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament.affine_tasks import is_affine_task
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import HeadToHeadOutcome
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentTask
from validator.tournament.notifications import send_to_discord
from validator.tournament.round_results import boss_round_tasks_played_by
from validator.tournament.round_results import challenger_head_to_heads
from validator.tournament.round_results import plays_round_plan
from validator.tournament.round_results import round_task_boss_comparisons
from validator.tournament.round_results import task_top_scorers


logger = get_logger(__name__)

_FIRST_PLACE = 1
_SECOND_PLACE = 2
_THIRD_PLACE = 3
# Sorts a miner with no place after every placed one.
_UNPLACED = 4

# The deciding call is made this many times in all when the Affine task prize cannot be decided, this many seconds apart.
AFFINE_PRIZE_ATTEMPTS = 3
AFFINE_PRIZE_RETRY_SECONDS = 5
# The error text in that alert is cut to this many characters.
AFFINE_PRIZE_ALERT_ERROR_CHARS = 500


class _RoundTask(NamedTuple):
    """A task of the tournament with the round it belongs to."""

    round_data: TournamentRoundData
    task: TournamentTask


async def _round_tasks(tournament_id: str, psql_db: PSQLDB) -> dict[str, _RoundTask]:
    round_tasks: dict[str, _RoundTask] = {}
    for round_data in await get_tournament_rounds(tournament_id, psql_db):
        for task in await get_tournament_tasks(round_data.round_id, psql_db):
            round_tasks[str(task.task_id)] = _RoundTask(round_data, task)
    return round_tasks


class AffinePrizeUndecided(Exception):
    """The deciding call cannot decide the Affine task prize; nothing is stored for the tournament."""


async def _affine_task_ids(tournament_id: str, task_ids: Collection[str], psql_db: PSQLDB) -> set[str]:
    """The Affine tasks among ``task_ids``. Raises AffinePrizeUndecided when a lookup fails: the call cannot tell whether
    the tournament has an Affine task."""
    affine: set[str] = set()
    for task_id in task_ids:
        try:
            if await is_affine_task(task_id, psql_db):
                affine.add(task_id)
        except Exception as e:
            raise AffinePrizeUndecided(
                f"could not tell whether task {task_id} is an Affine task ({type(e).__name__}: {e})"
            ) from e
    return affine


async def _place_records(
    tournament: TournamentData,
    hotkey: str,
    final_position: int,
    round_numbers: dict[str, int],
    affine_task_ids: set[str],
    psql_db: PSQLDB,
) -> list[BossHeadToHeadRecord] | None:
    """The records of one paid place, each marked with whether its task is an Affine task. Never raises: a task that
    cannot be decided has no record, which is a non-win, and when the head-to-heads cannot be read at all the place has
    none (None, so the caller can tell a failed read from a place with no decided task)."""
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
            f"({type(e).__name__}: {e})"
        )
        return None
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
                is_affine_task=head_to_head.task_id in affine_task_ids,
            )
        )
    return records


def _pick_top_scorer(top_scorers: list[str], places: dict[str, int]) -> str | None:
    """The top scorer of a task: of the miners tied on the best score, the one in the better place (a miner with no place
    after every placed one), then the first in the ranking's order."""
    if not top_scorers:
        return None
    return min(top_scorers, key=lambda hotkey: (places.get(hotkey, _UNPLACED), top_scorers.index(hotkey)))


async def _affine_task_top_scorer_record(
    tournament: TournamentData,
    task_id: str,
    round_task: _RoundTask,
    places: dict[str, int],
    records: list[BossHeadToHeadRecord],
    prize_excluded: Collection[str],
    psql_db: PSQLDB,
) -> tuple[int | None, BossHeadToHeadRecord] | None:
    """The record of the top scorer of one Affine task, marked ``affine_top_scorer``, and the index in ``records`` it
    replaces (None for a record of its own). None when no record is marked: no miner has a valid result, the top scorer is
    in 1st, or its head-to-head cannot be read."""
    tournament_id = tournament.tournament_id
    top_scorers = await task_top_scorers(round_task.task, psql_db, exclude=set(prize_excluded))
    hotkey = _pick_top_scorer(top_scorers, places)
    if hotkey is None:
        logger.info(f"Tournament {tournament_id}: Affine task {task_id} has no top scorer; no Affine task prize")
        return None
    position = places.get(hotkey)
    if len(top_scorers) > 1:
        logger.info(
            f"Tournament {tournament_id}: Affine task {task_id} top scorers {top_scorers} tie; {hotkey} has the better place"
        )
    if position == _FIRST_PLACE:
        logger.info(f"Tournament {tournament_id}: Affine task {task_id} top scorer {hotkey} is 1st; the prize changes nothing")
        return None
    for index, record in enumerate(records):
        if record.hotkey == hotkey and record.task_id == task_id:
            logger.info(
                f"Tournament {tournament_id}: Affine task {task_id} top scorer is place {position} {hotkey} "
                f"({record.outcome.value} against the boss)"
            )
            return index, record.model_copy(update={"affine_top_scorer": True})
    if position is not None:
        logger.error(
            f"Tournament {tournament_id}: Affine task {task_id} top scorer {hotkey} holds place {position} but has no "
            f"decided head-to-head on it; no Affine task prize"
        )
        return None
    if round_task.round_data.is_final_round:
        logger.error(
            f"Tournament {tournament_id}: Affine task {task_id} is a boss-round task and its top scorer {hotkey} is not the "
            f"challenger; no Affine task prize"
        )
        return None
    task_object = await get_task(task_id, psql_db)
    if task_object is None:
        logger.error(f"Tournament {tournament_id}: Affine task {task_id} is gone; no Affine task prize")
        return None
    comparisons = await round_task_boss_comparisons(tournament, task_id, task_object, [hotkey], psql_db)
    if not comparisons:
        logger.error(
            f"Tournament {tournament_id}: Affine task {task_id} top scorer {hotkey} has no decided head-to-head; no Affine "
            f"task prize"
        )
        return None
    outcome = HeadToHeadOutcome(comparisons[0].outcome)
    logger.info(
        f"Tournament {tournament_id}: Affine task {task_id} top scorer is {hotkey}, outside the top three "
        f"({outcome.value} against the boss)"
    )
    return None, BossHeadToHeadRecord(
        hotkey=hotkey,
        final_position=None,
        task_id=task_id,
        round_number=round_task.round_data.round_number,
        outcome=outcome,
        is_affine_task=True,
        affine_top_scorer=True,
    )


async def _with_affine_top_scorers(
    tournament: TournamentData,
    round_tasks: dict[str, _RoundTask],
    affine_task_ids: set[str],
    places: dict[str, int],
    records: list[BossHeadToHeadRecord],
    prize_excluded: Collection[str],
    psql_db: PSQLDB,
) -> list[BossHeadToHeadRecord]:
    """``records`` with the top scorer of each Affine task marked, on its place record or on a record of its own. Raises
    AffinePrizeUndecided when the top scorer of an Affine task, or its head-to-head, cannot be read."""
    records = list(records)
    for task_id in sorted(affine_task_ids):
        try:
            marked = await _affine_task_top_scorer_record(
                tournament, task_id, round_tasks[task_id], places, records, prize_excluded, psql_db
            )
        except Exception as e:
            raise AffinePrizeUndecided(
                f"top scorer of Affine task {task_id} could not be decided ({type(e).__name__}: {e})"
            ) from e
        if marked is None:
            continue
        index, record = marked
        if index is None:
            records.append(record)
        else:
            records[index] = record
    return records


async def boss_head_to_head_records(
    tournament: TournamentData,
    second_place: str | None,
    third_place: str | None,
    psql_db: PSQLDB,
    winner: str | None = None,
    with_affine_prize: bool = True,
    prize_excluded: Collection[str] = (),
) -> list[BossHeadToHeadRecord]:
    """The head-to-heads against the boss of the miners in 2nd and 3rd place, from stored results, and, with
    ``with_affine_prize``, the Affine tasks flagged and the top scorer of each marked (``winner`` is 1st, which never takes
    the prize; ``prize_excluded`` are miners that may not, such as a disqualified challenger). Without
    ``with_affine_prize`` every record has both flags False (the module's invariant). An empty place and the boss's own
    placeholder are skipped. Nothing for a tournament that does not play the round plan.

    With ``with_affine_prize``, raises AffinePrizeUndecided when the prize cannot be decided (see the module docstring);
    otherwise a place whose head-to-heads cannot be read has no records."""
    if not await plays_round_plan(tournament, psql_db):
        logger.info(f"Tournament {tournament.tournament_id} does not play the round plan; it has no boss head-to-heads")
        return []
    placed = [
        (position, hotkey)
        for position, hotkey in ((_SECOND_PLACE, second_place), (_THIRD_PLACE, third_place))
        if hotkey is not None and hotkey != EMISSION_BURN_HOTKEY
    ]
    if not placed and not with_affine_prize:
        return []
    round_tasks = await _round_tasks(tournament.tournament_id, psql_db)
    round_numbers = {task_id: round_task.round_data.round_number for task_id, round_task in round_tasks.items()}
    affine_task_ids = await _affine_task_ids(tournament.tournament_id, round_tasks, psql_db) if with_affine_prize else set()
    records: list[BossHeadToHeadRecord] = []
    for position, hotkey in placed:
        place_records = await _place_records(tournament, hotkey, position, round_numbers, affine_task_ids, psql_db)
        if place_records is None:
            if affine_task_ids:
                raise AffinePrizeUndecided(f"the head-to-heads of place {position} {hotkey} could not be read")
            logger.error(f"Tournament {tournament.tournament_id}: place {position} {hotkey} is paid its base share")
            place_records = []
        wins = sum(1 for record in place_records if record.is_win)
        logger.info(
            f"Tournament {tournament.tournament_id} boss head-to-heads: place {position} {hotkey} won {wins} of "
            f"{len(place_records)}"
        )
        records.extend(place_records)
    if with_affine_prize and affine_task_ids:
        places = {
            hotkey: position
            for position, hotkey in ((_THIRD_PLACE, third_place), (_SECOND_PLACE, second_place), (_FIRST_PLACE, winner))
            if hotkey is not None
        }
        records = await _with_affine_top_scorers(
            tournament, round_tasks, affine_task_ids, places, records, prize_excluded, psql_db
        )
    return records


async def _record_once(
    tournament_id: str,
    second_place: str | None,
    third_place: str | None,
    psql_db: PSQLDB,
    winner: str | None,
    prize_excluded: Collection[str],
    decide_affine_prize: bool,
) -> None:
    """One attempt of record_boss_head_to_heads. Raises AffinePrizeUndecided (nothing stored) and any other failure."""
    stored = await get_boss_head_to_heads(tournament_id, psql_db)
    stored_places = {(record.final_position, record.hotkey) for record in stored}
    if (_SECOND_PLACE, second_place) in stored_places:
        second_place = None
    if (_THIRD_PLACE, third_place) in stored_places:
        third_place = None
    if second_place is None and third_place is None and stored:
        logger.info(f"Tournament {tournament_id} already has its boss head-to-heads stored; they are kept")
        return
    tournament = await get_tournament(tournament_id, psql_db)
    if tournament is None:
        logger.error(f"Tournament {tournament_id} not found; no boss head-to-heads stored")
        return
    records = await boss_head_to_head_records(
        tournament,
        second_place,
        third_place,
        psql_db,
        winner=winner,
        with_affine_prize=decide_affine_prize and not stored,
        prize_excluded=prize_excluded,
    )
    if records:
        await store_boss_head_to_heads(tournament_id, records, psql_db)


async def _alert_affine_prize_undecided(tournament_id: str, error: Exception, discord_url: str | None) -> None:
    """Tell the operators the prize was left undecided and how to decide it. Never raises."""
    if not discord_url:
        return
    try:
        detail = f"{type(error).__name__}: {error}"
        if len(detail) > AFFINE_PRIZE_ALERT_ERROR_CHARS:
            detail = detail[:AFFINE_PRIZE_ALERT_ERROR_CHARS] + "..."
        response = await send_to_discord(
            discord_url,
            f"Affine task prize not decided\n"
            f"Tournament: {tournament_id}\n"
            f"Error: {detail}\n"
            f"No boss head-to-heads were stored, so 2nd and 3rd are paid their base shares until it is decided. Once the "
            f"tournament shows its winner (completion writes the placements right after this alert), run:\n"
            f"`python -m ops.tools.tournament.backfill_boss_head_to_heads {tournament_id} --decide-affine-prize --apply`",
        )
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and not 200 <= status < 300:
            logger.error(f"Tournament {tournament_id}: the Affine task prize alert got HTTP {status} from Discord")
        else:
            logger.info(f"Tournament {tournament_id}: the Affine task prize alert was sent (status {status})")
    except Exception as e:
        logger.error(f"Tournament {tournament_id}: failed to send the Affine task prize alert ({type(e).__name__}: {e})")


async def record_boss_head_to_heads(
    tournament_id: str,
    second_place: str | None,
    third_place: str | None,
    psql_db: PSQLDB,
    winner: str | None = None,
    prize_excluded: Collection[str] = (),
    decide_affine_prize: bool = True,
    discord_url: str | None = None,
) -> None:
    """Store the head-to-heads against the boss of the miners in 2nd and 3rd place, for each place that has none stored yet:
    a place's stored rows are never recomputed, and a place left without rows by an earlier failure is filled by the next
    call. The Affine task prize is decided only by the call that stores the tournament's first rows, and only with
    ``decide_affine_prize``; every other call stores both flags False, so a tournament stored earlier never gains a prize
    later (the module's invariant). ``winner`` (1st) and ``prize_excluded`` as in boss_head_to_head_records. Never raises:
    a failure is logged and nothing is stored for the places affected, so they are paid their base shares.

    With ``decide_affine_prize``, a failed attempt (the prize cannot be decided, or any other error) stores nothing and is
    made AFFINE_PRIZE_ATTEMPTS times in all, AFFINE_PRIZE_RETRY_SECONDS apart; when every attempt fails an alert goes to
    ``discord_url`` naming the command that decides it. Without it a failure is logged once and not retried."""
    # A retry cannot store twice: an attempt stores at its very end, in one transaction (store_boss_head_to_heads), so a
    # failed attempt stored nothing or everything. Each attempt re-reads the stored rows first, so one that follows a store
    # finds its places stored and keeps them, and the insert skips a row already there (ON CONFLICT DO NOTHING).
    attempts = AFFINE_PRIZE_ATTEMPTS if decide_affine_prize else 1
    for attempt in range(1, attempts + 1):
        try:
            await _record_once(tournament_id, second_place, third_place, psql_db, winner, prize_excluded, decide_affine_prize)
            return
        except Exception as e:
            if not decide_affine_prize:
                logger.error(
                    f"Tournament {tournament_id}: boss head-to-heads not stored ({type(e).__name__}: {e}); places 2 and 3 "
                    f"are paid their base shares"
                )
                return
            logger.error(
                f"Tournament {tournament_id}: boss head-to-heads not stored, attempt {attempt} of {attempts} "
                f"({type(e).__name__}: {e}); nothing is stored and the Affine task prize is not decided"
            )
            if attempt < attempts:
                await asyncio.sleep(AFFINE_PRIZE_RETRY_SECONDS)
                continue
            logger.error(
                f"Tournament {tournament_id}: the Affine task prize is left undecided; once the tournament shows its winner "
                f"run python -m ops.tools.tournament.backfill_boss_head_to_heads {tournament_id} --decide-affine-prize --apply"
            )
            await _alert_affine_prize_undecided(tournament_id, e, discord_url)
