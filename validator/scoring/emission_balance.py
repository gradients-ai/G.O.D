"""
The emission split between the tournament types.

Three splits exist, each switched on by the creation time of the latest completed text and compression tournaments:

- the Cascade split (cascade_split(): cts.EMISSION_*_SHARE with a Cascade pool, the rest burned), once both were created at
  or after cts.EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM (cascade_split_active);
- before that, the fixed split (fixed_split(): cts.PRE_CASCADE_EMISSION_*_SHARE, the rest burned, no Cascade pool), once
  both were created at or after cts.EMISSION_SPLIT_EFFECTIVE_FROM (fixed_split_active);
- before that, the participation-driven split below, the image pool included.

Participation moves nothing in either fixed split. get_emission_base_weights returns whichever applies.

Participation-driven emission split: guaranteed minimums plus a balanced flex pool.

Each type gets a fixed guaranteed minimum (cts.TOURNAMENT_*_WEIGHT). Only the remaining
cts.EMISSION_FLEX_POOL moves with participation: it is split from the contender counts (challengers
ranked above the boss in round 1) of the last few tournaments of each type, on raw counts: a type with more contenders cedes
flex to one with fewer, driving miners toward the under-contested modality. The minimums are
floors only; they do not set what participation counts as balanced.
The swing is therefore bounded by construction: a type's base always lies in
[minimum, minimum + flex], and the bases always sum to exactly 1.0.

The single knob is cts.EMISSION_BALANCE_ALPHA — the rate of change: 0.0 splits the flex pool
equally, larger values react harder to a given imbalance.

    flex_shareᵢ ∝ (1 / contendersᵢ) ** alpha
    wᵢ = minimumᵢ + EMISSION_FLEX_POOL · flex_shareᵢ

Counts are contenders, not sign-ups: a challenger counts only if it ranked strictly above the boss in
round 1 (round_results.count_round_one_above_boss). When the round-1 ranking cannot be computed the
tournament falls back to the hotkeys that completed a round-1 task.
"""

import time
from datetime import datetime
from statistics import mean

import validator.scoring.constants as cts
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.db.sql.tournaments import count_round_one_completers
from validator.db.sql.tournaments import get_latest_completed_tournament
from validator.db.sql.tournaments import get_recent_completed_tournament_ids
from validator.scoring.tournaments import created_under_cascade_split
from validator.scoring.tournaments import created_under_fixed_split
from validator.tournament.round_results import count_round_one_above_boss


logger = get_logger(__name__)

# Round-1 results of a completed tournament no longer change, so its contender count is computed once per process.
_CONTENDERS_BY_TOURNAMENT: dict[str, int] = {}

_TYPES: tuple[TournamentType, ...] = (TournamentType.TEXT, TournamentType.QUANT, TournamentType.IMAGE)


def _minimums() -> dict[TournamentType, float]:
    return {
        TournamentType.TEXT: cts.TOURNAMENT_TEXT_WEIGHT,
        TournamentType.QUANT: cts.TOURNAMENT_QUANT_WEIGHT,
        TournamentType.IMAGE: cts.TOURNAMENT_IMAGE_WEIGHT,
    }


def compute_dynamic_base_weights(entrant_counts: dict[TournamentType, float | None]) -> dict[TournamentType, float]:
    """Pure allocator: map rolling contender counts per type to base emission weights.

    The flex pool is split on raw counts: equal counts split it equally, and a type with fewer contenders gets more.
    A ``None`` (or non-positive) count means that type has no usable history; it is given the average count of the
    others so it neither gains nor loses flex.
    """
    minimum = _minimums()
    known = {t: n for t in _TYPES if (n := entrant_counts.get(t)) is not None and n > 0}
    average = mean(known.values()) if known else 1.0
    counts = {t: known.get(t, average) for t in _TYPES}

    desirability = {t: (1.0 / counts[t]) ** cts.EMISSION_BALANCE_ALPHA for t in _TYPES}
    total_desirability = sum(desirability.values())
    return {t: minimum[t] + cts.EMISSION_FLEX_POOL * desirability[t] / total_desirability for t in _TYPES}


def fixed_split() -> dict[TournamentType, float]:
    """The fixed share of miner emissions of each type from cts.EMISSION_SPLIT_EFFECTIVE_FROM until the Cascade switch. The
    rest (cts.PRE_CASCADE_EMISSION_BURN_SHARE) is burned."""
    return {
        TournamentType.TEXT: cts.PRE_CASCADE_EMISSION_TEXT_SHARE,
        TournamentType.QUANT: cts.PRE_CASCADE_EMISSION_QUANT_SHARE,
        TournamentType.IMAGE: cts.PRE_CASCADE_EMISSION_IMAGE_SHARE,
    }


def cascade_split() -> dict[TournamentType, float]:
    """The fixed share of miner emissions of each type, the Cascade pool included, once the Cascade switch is on. The rest
    (cts.EMISSION_BURN_SHARE) is burned."""
    return {
        TournamentType.TEXT: cts.EMISSION_TEXT_SHARE,
        TournamentType.QUANT: cts.EMISSION_QUANT_SHARE,
        TournamentType.IMAGE: cts.EMISSION_IMAGE_SHARE,
        TournamentType.CASCADE: cts.EMISSION_CASCADE_SHARE,
    }


def fixed_split_for_created_at(created_at: datetime) -> dict[TournamentType, float]:
    """The fixed split a tournament created at ``created_at`` is paid from once it completes: the Cascade split from
    cts.EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM, the fixed split before it. For projections only; weight setting switches on
    the completed tournaments (get_emission_base_weights)."""
    return cascade_split() if created_under_cascade_split(created_at) else fixed_split()


def burn_share(base_weights: dict[TournamentType, float]) -> float:
    """The share of miner emissions the pools (every type in base_weights) leave over, never negative."""
    return max(0.0, 1.0 - sum(base_weights.values()))


# The types whose latest completed tournament decides the switch. Image is not one: it opens no tournament under the fixed
# split, so its last completed tournament stays an old one.
_SWITCH_TYPES: tuple[TournamentType, ...] = (TournamentType.TEXT, TournamentType.QUANT)


# The mixed-state warning of fixed_split_active is logged at most this often per process; it is evaluated on every weight
# set and by the endpoints.
_MIXED_STATE_WARNING_INTERVAL_SECONDS = 3600.0
_mixed_state_warned_at: float | None = None


async def fixed_split_active(psql_db) -> bool:
    """Whether the fixed split is paid: the latest completed tournament of BOTH text and compression was created at or
    after cts.EMISSION_SPLIT_EFFECTIVE_FROM. A type with no completed tournament, or one whose latest completed tournament
    is older, keeps the participation-driven split for every type. It depends on the tournaments only, never on the
    clock or the deploy date. Warns, at most once an hour, while one of the two is past the gate and the other is not."""
    global _mixed_state_warned_at
    past_gate: dict[TournamentType, bool] = {}
    for tournament_type in _SWITCH_TYPES:
        latest = await get_latest_completed_tournament(psql_db, tournament_type)
        past_gate[tournament_type] = latest is not None and created_under_fixed_split(latest.created_at)
    if all(past_gate.values()):
        return True
    now = time.monotonic()
    warning_due = _mixed_state_warned_at is None or now - _mixed_state_warned_at >= _MIXED_STATE_WARNING_INTERVAL_SECONDS
    if any(past_gate.values()) and warning_due:
        _mixed_state_warned_at = now
        waiting = ", ".join(t.value for t in _SWITCH_TYPES if not past_gate[t])
        done = ", ".join(t.value for t in _SWITCH_TYPES if past_gate[t])
        logger.warning(
            f"Fixed emission split not on yet: the latest completed {done} tournament was created from "
            f"{cts.EMISSION_SPLIT_EFFECTIVE_FROM.isoformat()}, the latest completed {waiting} tournament was not. "
            f"The participation split is still paid, the image pool included, and nothing is burned."
        )
    return False


async def cascade_split_active(psql_db) -> bool:
    """Whether the Cascade split is paid: the latest completed tournament of BOTH text and compression was created at or
    after cts.EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM. Like fixed_split_active it reads the tournaments only, never the clock."""
    for tournament_type in _SWITCH_TYPES:
        latest = await get_latest_completed_tournament(psql_db, tournament_type)
        if latest is None or not created_under_cascade_split(latest.created_at):
            return False
    return True


def max_weight_by_type(fixed: bool = False) -> dict[TournamentType, float]:
    """Upper bound of each type's pool: its minimum plus the whole flex pool, or its fixed share under the fixed split."""
    if fixed:
        return fixed_split()
    return {
        TournamentType.TEXT: cts.MAX_TEXT_TOURNAMENT_WEIGHT,
        TournamentType.QUANT: cts.MAX_QUANT_TOURNAMENT_WEIGHT,
        TournamentType.IMAGE: cts.MAX_IMAGE_TOURNAMENT_WEIGHT,
    }


async def tournament_contenders(psql_db, tournament_id: str) -> int:
    """Contenders of one completed tournament: challengers ranked strictly above the boss in round 1.

    Falls back, uncached, to the round-1 completers when the ranking cannot be computed."""
    if tournament_id in _CONTENDERS_BY_TOURNAMENT:
        return _CONTENDERS_BY_TOURNAMENT[tournament_id]
    try:
        above_boss = await count_round_one_above_boss(tournament_id, psql_db)
    except Exception as e:
        logger.warning(f"Tournament {tournament_id}: round-1 ranks against the boss unavailable ({type(e).__name__}: {e})")
        above_boss = None
    if above_boss is None:
        completers = await count_round_one_completers(psql_db, tournament_id)
        logger.info(f"Tournament {tournament_id}: {completers} round-1 completers counted as contenders")
        return completers
    _CONTENDERS_BY_TOURNAMENT[tournament_id] = above_boss
    return above_boss


async def get_recent_contender_counts(psql_db, tournament_type: TournamentType) -> list[int]:
    """Contender counts of the last EMISSION_BALANCE_ROLLING_WINDOW completed tournaments of this type with at least
    EMISSION_MIN_ENTRANTS_FOR_BALANCE contenders, newest first. Tournaments below the minimum are skipped, so a reseeded
    or near-empty tournament can't distort the split, and older ones fill the window."""
    counts: list[int] = []
    tournament_ids = await get_recent_completed_tournament_ids(
        psql_db, tournament_type, limit=cts.EMISSION_CONTENDER_SCAN_LIMIT
    )
    for tournament_id in tournament_ids:
        contenders = await tournament_contenders(psql_db, tournament_id)
        if contenders >= cts.EMISSION_MIN_ENTRANTS_FOR_BALANCE:
            counts.append(contenders)
        if len(counts) == cts.EMISSION_BALANCE_ROLLING_WINDOW:
            break
    return counts


async def get_dynamic_base_weights(psql_db) -> dict[TournamentType, float]:
    """Fetch rolling contender counts per type and compute the dynamic base split."""
    counts: dict[TournamentType, float | None] = {}
    for tournament_type in _TYPES:
        recent = await get_recent_contender_counts(psql_db, tournament_type)
        counts[tournament_type] = mean(recent) if recent else None

    weights = compute_dynamic_base_weights(counts)
    logger.info(
        "Dynamic emission base split (rolling-%d contenders %s): text=%.4f quant=%.4f image=%.4f",
        cts.EMISSION_BALANCE_ROLLING_WINDOW,
        {t.value: counts[t] for t in _TYPES},
        weights[TournamentType.TEXT],
        weights[TournamentType.QUANT],
        weights[TournamentType.IMAGE],
    )
    return weights


async def get_emission_base_weights(psql_db) -> tuple[dict[TournamentType, float], bool]:
    """The pool of each type as it is paid now, and whether that is a fixed split (the Cascade split, cascade_split_active,
    whose pools include TournamentType.CASCADE, or the fixed split before it, fixed_split_active). Under a fixed split the
    contender counts are not read and the balancer moves nothing."""
    if await cascade_split_active(psql_db):
        weights = cascade_split()
        logger.info(
            "Cascade emission split: text=%.4f quant=%.4f image=%.4f cascade=%.4f burn=%.4f",
            weights[TournamentType.TEXT],
            weights[TournamentType.QUANT],
            weights[TournamentType.IMAGE],
            weights[TournamentType.CASCADE],
            burn_share(weights),
        )
        return weights, True
    if await fixed_split_active(psql_db):
        weights = fixed_split()
        logger.info(
            "Fixed emission split: text=%.4f quant=%.4f image=%.4f burn=%.4f",
            weights[TournamentType.TEXT],
            weights[TournamentType.QUANT],
            weights[TournamentType.IMAGE],
            burn_share(weights),
        )
        return weights, True
    return await get_dynamic_base_weights(psql_db), False
