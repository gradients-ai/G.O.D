"""The quality budget (nats per token) of each freeform compression task of a quant tournament.

Every freeform slot the tournament creates gets a budget from QUANT_NATS_BUDGET_CHOICES: one slot, picked per tournament,
takes 0 and the others are drawn at random. Both draws are seeded by the tournament id (and slot), so a restart, a
replacement or a round task created without its seed gets the same budget as before. A ratio tournament ignores it.
"""

import random

from validator.scoring.constants import QUANT_NATS_BUDGET_CHOICES
from validator.tournament.models import QuantSourceSlot


# The freeform slots a quant tournament created before the kind draw creates a task for (a later tournament's are the
# slots its draw made free). Written out, never derived: the draw picks by position, so adding, removing or reordering a
# slot here changes the budgets of every tournament id's draw, so ship such a change only where no running tournament
# has drawn budgets under the old tuple. Add new slots at the end.
FREEFORM_BUDGET_SLOTS: tuple[QuantSourceSlot, ...] = (
    QuantSourceSlot.R3,
    QuantSourceSlot.BOSS_R2_FREEFORM,
    QuantSourceSlot.BOSS_CONTINUOUS_FREEFORM,
)


def zero_budget_slot(
    tournament_id: str, free_slots: tuple[QuantSourceSlot, ...] = FREEFORM_BUDGET_SLOTS
) -> QuantSourceSlot:
    """The freeform slot of the tournament whose budget is 0, picked among free_slots (in a fixed order)."""
    return random.Random(f"{tournament_id}:nats_budget:zero").choice(free_slots)


def slot_nats_budget(
    tournament_id: str, slot: QuantSourceSlot, free_slots: tuple[QuantSourceSlot, ...] = FREEFORM_BUDGET_SLOTS
) -> float | None:
    """The budget of the tournament's task in this slot; None for a slot that is not freeform.

    free_slots are the tournament's freeform slots: FREEFORM_BUDGET_SLOTS before the kind draw, the slots the draw made
    free after it (quant_kind_draw), always in the same order for a tournament."""
    if slot not in free_slots:
        return None
    if slot == zero_budget_slot(tournament_id, free_slots):
        return 0.0
    return random.Random(f"{tournament_id}:nats_budget:{slot.value}").choice(QUANT_NATS_BUDGET_CHOICES)
