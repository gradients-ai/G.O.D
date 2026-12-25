"""
The emission split between the tournament types.

Each type's pool is its fixed share of miner emissions (cts.EMISSION_*_SHARE); participation moves nothing. The rest,
cts.EMISSION_BURN_SHARE, is burned. A type whose share is 0 (image while it is paused) is paid nothing.
"""

import validator.scoring.constants as cts
from core.models.tournament_models import TournamentType


_TYPES: tuple[TournamentType, ...] = (TournamentType.TEXT, TournamentType.QUANT, TournamentType.IMAGE)


def fixed_split() -> dict[TournamentType, float]:
    """The share of miner emissions paid to each type's pool. The rest (cts.EMISSION_BURN_SHARE) is burned."""
    return {
        TournamentType.TEXT: cts.EMISSION_TEXT_SHARE,
        TournamentType.QUANT: cts.EMISSION_QUANT_SHARE,
        TournamentType.IMAGE: cts.EMISSION_IMAGE_SHARE,
    }


def burn_share(base_weights: dict[TournamentType, float]) -> float:
    """The share of miner emissions the pools leave over, never negative."""
    return max(0.0, 1.0 - sum(base_weights[t] for t in _TYPES))


def max_weight_by_type() -> dict[TournamentType, float]:
    """Upper bound of each type's pool: its fixed share."""
    return fixed_split()
