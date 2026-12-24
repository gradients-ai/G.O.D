"""The quality budget (nats per token) of each freeform compression task of a quant tournament.

Every freeform slot the tournament creates gets a budget from QUANT_NATS_BUDGET_CHOICES: one slot, picked per tournament,
takes 0 and the others are drawn at random. Both draws are seeded by the tournament id (and slot), so a restart, a
replacement or a round task created without its seed gets the same budget as before. A ratio tournament ignores it.
"""

import random

from validator.scoring.constants import QUANT_NATS_BUDGET_CHOICES
from validator.tournament.models import QuantSourceSlot


def zero_budget_slot(tournament_id: str, free_slots: tuple[QuantSourceSlot, ...]) -> QuantSourceSlot:
    """The freeform slot of the tournament whose budget is 0, picked among free_slots (in a fixed order)."""
    return random.Random(f"{tournament_id}:nats_budget:zero").choice(free_slots)


def slot_nats_budget(tournament_id: str, slot: QuantSourceSlot, free_slots: tuple[QuantSourceSlot, ...]) -> float | None:
    """The budget of the tournament's task in this slot; None for a slot that is not freeform.

    free_slots are the tournament's freeform slots: the slots its kind draw made free (quant_kind_draw), always in the
    same order for a tournament."""
    if slot not in free_slots:
        return None
    if slot == zero_budget_slot(tournament_id, free_slots):
        return 0.0
    return random.Random(f"{tournament_id}:nats_budget:{slot.value}").choice(QUANT_NATS_BUDGET_CHOICES)
