"""The quality budget (nats per token) of each freeform compression task of a quant tournament.

Every freeform slot the tournament creates gets a budget from QUANT_NATS_BUDGET_CHOICES: one slot, picked per tournament,
takes 0 and the others are drawn at random. Both draws are seeded by the tournament id (and slot), so a restart, a
replacement or a round task created without its seed gets the same budget as before. A ratio tournament ignores it.
"""

import random

from core.models.task_models import TaskType
from validator.scoring.constants import QUANT_NATS_BUDGET_CHOICES
from validator.tournament.models import QUANT_SLOT_SPECS
from validator.tournament.models import UNCREATED_BOSS_ROUND_SEED_ROLES
from validator.tournament.models import QuantSourceSlot


# The freeform slots a quant tournament creates a task for, in a fixed order (the zero draw picks from it).
FREEFORM_BUDGET_SLOTS: tuple[QuantSourceSlot, ...] = tuple(
    slot
    for slot, spec in QUANT_SLOT_SPECS.items()
    if spec.task_type == TaskType.QUANTFREEFORMTASK and spec.quant_seed_role not in UNCREATED_BOSS_ROUND_SEED_ROLES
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
