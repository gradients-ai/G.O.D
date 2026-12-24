"""The quality budget (nats per token) of each freeform compression task of a quant tournament.

Every freeform slot the tournament creates gets a budget from QUANT_NATS_BUDGET_CHOICES: one slot, picked per tournament,
takes 0 and the others are drawn at random. Both draws are seeded by the tournament id (and slot), so a restart, a
replacement or a round task created without its seed gets the same budget as before. A ratio tournament ignores it.
"""

import random

from validator.scoring.constants import QUANT_NATS_BUDGET_CHOICES
from validator.tournament.models import QuantSourceSlot


# The freeform slots a quant tournament creates a task for. Written out, never derived: the draw picks by position, so
# adding, removing or reordering a slot here changes the budgets of every tournament id's draw, so ship such a change
# only where no running tournament has drawn budgets under the old tuple. Add new slots at the end.
FREEFORM_BUDGET_SLOTS: tuple[QuantSourceSlot, ...] = (
    QuantSourceSlot.R3,
    QuantSourceSlot.BOSS_R2_FREEFORM,
    QuantSourceSlot.BOSS_CONTINUOUS_FREEFORM,
)


def zero_budget_slot(tournament_id: str) -> QuantSourceSlot:
    """The freeform slot of the tournament whose budget is 0."""
    return random.Random(f"{tournament_id}:nats_budget:zero").choice(FREEFORM_BUDGET_SLOTS)


def slot_nats_budget(tournament_id: str, slot: QuantSourceSlot) -> float | None:
    """The budget of the tournament's task in this slot; None for a slot that is not freeform."""
    if slot not in FREEFORM_BUDGET_SLOTS:
        return None
    if slot == zero_budget_slot(tournament_id):
        return 0.0
    return random.Random(f"{tournament_id}:nats_budget:{slot.value}").choice(QUANT_NATS_BUDGET_CHOICES)
