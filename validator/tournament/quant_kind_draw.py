"""The kind of every compression slot of a quant tournament: free, fixed, mixed precision or MLX.

This is the one place that decides what a slot is. quant_slot_draw gives a slot's kind, named format, bit width and (free
only) nats budget; the slot's task type follows the kind (QuantSlotDraw.task_type). Everything is seeded by the tournament
id, so every validator, a restart, a replacement and a round task created without its seed get the same answer.

The draw (tournaments created from QUANT_KIND_DRAW_EFFECTIVE_FROM) goes through QUANT_KIND_DRAW_SLOTS in order:

- Kinds are drawn without replacement: the tournament's kinds (QUANT_DRAW_KINDS) are shuffled and handed out one per slot
  until each has been used, then shuffled again for the next pass.
- Each kind picks one of its options (named format, bit width) at random. In the first pass any option may be picked.
  From the second pass on, an option whose width was already picked in the tournament is left out; a kind with no option
  left is skipped for that pass. free has no width, so it may repeat.
- A mixed-precision budget is a width of its own; whole-bit widths are shared across kinds (fixed 3-bit uses up MLX 3-bit).
- A slot drawn free takes its nats budget from quant_nats_budget.slot_nats_budget over the slots the draw made free: one of
  them has budget 0, the others are drawn, and a free slot never repeats the budget of another one (free_slot_budgets).
  The first pass holds every kind, so every tournament has a free slot.

An earlier tournament keeps the layout it was created with (legacy_slot_draw): fixed types per slot, round 1 mixed, the
boss round's continuous-model fixed task mixed on a seeded coin.
"""

import random
from datetime import datetime
from datetime import timezone

from core.models.quant_models import AnyQuantFormat
from core.models.quant_models import QuantKind
from core.models.quant_models import quant_kind_of
from core.models.task_models import TaskType
from validator.app.config import Config
from validator.db.sql import tournaments as tournament_sql
from validator.scoring.constants import QUANT_NATS_BUDGET_CHOICES
from validator.tasks.synthetics.scheduler import draw_quant_format_without_replacement
from validator.tasks.synthetics.scheduler import draw_quant_mixed_format_without_replacement
from validator.tournament import constants as t_cst
from validator.tournament.models import QUANT_SLOT_SPECS
from validator.tournament.models import QuantDrawKind
from validator.tournament.models import QuantKindOption
from validator.tournament.models import QuantSlotDraw
from validator.tournament.models import QuantSourceSlot
from validator.tournament.quant_nats_budget import slot_nats_budget
from validator.tournament.quant_nats_budget import zero_budget_slot


def _aware(moment: datetime) -> datetime:
    """A naive timestamp is UTC."""
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def draws_quant_kinds(tournament_created_at: datetime) -> bool:
    """Whether a tournament draws its slots' kinds: created at or after QUANT_KIND_DRAW_EFFECTIVE_FROM."""
    return _aware(tournament_created_at) >= t_cst.QUANT_KIND_DRAW_EFFECTIVE_FROM


def tournament_draw_kinds(tournament_created_at: datetime) -> tuple[QuantDrawKind, ...]:
    """The kinds a tournament draws from: those in effect when it was created, in QUANT_DRAW_KINDS order."""
    created_at = _aware(tournament_created_at)
    return tuple(draw_kind for draw_kind in t_cst.QUANT_DRAW_KINDS if created_at >= draw_kind.effective_from)


def _open_options(draw_kind: QuantDrawKind, draw_pass: int, used_widths: set[str]) -> list[QuantKindOption]:
    """The options a kind may still take: all of them in the first pass, then only widths the tournament has not used."""
    if draw_pass == 0:
        return list(draw_kind.options)
    return [option for option in draw_kind.options if option.width_key is None or option.width_key not in used_widths]


def draw_quant_kinds(
    tournament_id: str,
    kinds: tuple[QuantDrawKind, ...] = t_cst.QUANT_DRAW_KINDS,
    slots: tuple[QuantSourceSlot, ...] = t_cst.QUANT_KIND_DRAW_SLOTS,
) -> dict[QuantSourceSlot, QuantSlotDraw]:
    """The draw of a tournament: each slot's kind, named format, bit width and, for a free slot, nats budget."""
    if not any(option.width_key is None for draw_kind in kinds for option in draw_kind.options):
        raise ValueError("the kind draw needs a kind with no width (free), or a later pass could run out of options")
    picked: dict[QuantSourceSlot, tuple[QuantKind, QuantKindOption]] = {}
    used_widths: set[str] = set()
    pool: list[QuantDrawKind] = []
    draw_pass = -1
    for slot in slots:
        while slot not in picked:
            if not pool:
                draw_pass += 1
                pool = list(kinds)
                random.Random(f"{tournament_id}:quant_kind_pass:{draw_pass}").shuffle(pool)
            draw_kind = pool.pop(0)
            options = _open_options(draw_kind, draw_pass, used_widths)
            if not options:
                continue
            option = random.Random(f"{tournament_id}:quant_kind_option:{slot.value}").choice(options)
            picked[slot] = (draw_kind.kind, option)
            if option.width_key is not None:
                used_widths.add(option.width_key)
    budgets = free_slot_budgets(tournament_id, tuple(slot for slot in slots if picked[slot][0] == QuantKind.FREE))
    return {
        slot: QuantSlotDraw(
            slot=slot,
            kind=kind,
            quant_format=option.quant_format,
            bit_width=option.bit_width,
            nats_budget=budgets.get(slot),
        )
        for slot, (kind, option) in picked.items()
    }


def free_slot_budgets(tournament_id: str, free_slots: tuple[QuantSourceSlot, ...]) -> dict[QuantSourceSlot, float]:
    """The nats budget of each slot the draw made free: no two free slots of a tournament share a budget.

    Each slot starts from quant_nats_budget.slot_nats_budget over free_slots (one slot takes 0, the others draw). The
    slot with budget 0 keeps it. Any other slot whose draw repeats a budget already given (0 included) draws again,
    seeded by the tournament and slot, among the budgets not yet given; with every budget given, it keeps its draw.
    """
    zero_slot = zero_budget_slot(tournament_id, free_slots) if free_slots else None
    budgets: dict[QuantSourceSlot, float] = {} if zero_slot is None else {zero_slot: 0.0}
    for slot in free_slots:
        if slot == zero_slot:
            continue
        budget = slot_nats_budget(tournament_id, slot, free_slots)
        unused = [choice for choice in QUANT_NATS_BUDGET_CHOICES if choice not in budgets.values()]
        if budget in budgets.values() and unused:
            budget = random.Random(f"{tournament_id}:nats_budget:{slot.value}:distinct").choice(unused)
        budgets[slot] = budget
    return budgets


def boss_continuous_fixed_is_mixed(tournament_id: str) -> bool:
    """Before the kind draw: whether the boss round's continuous-model fixed task of a quant tournament is mixed precision,
    a coin seeded by the tournament, so every validator, restart and replacement agrees."""
    coin = random.Random(f"{tournament_id}:boss_continuous_fixed_mixed").random()
    return coin < t_cst.QUANT_BOSS_CONTINUOUS_MIXED_PROBABILITY


def legacy_slot_format(tournament_id: str, slot: QuantSourceSlot) -> AnyQuantFormat:
    """Before the kind draw: the format of a fixed-track slot of a quant tournament.

    Round 1 is mixed precision with the first budget of the tournament's budget draw; the boss round's continuous-model task
    is mixed with the second budget when boss_continuous_fixed_is_mixed. Every other fixed slot (and the continuous-model one
    when it is not mixed) takes the format at its position in QUANT_FIXED_FORMAT_SLOTS from the tournament's format draw, so
    formats do not repeat within a tournament until all have been used, and round 2 and the boss round's round-3 task hold
    one 2-bit and one 3-bit format."""
    if slot == QuantSourceSlot.R1:
        return draw_quant_mixed_format_without_replacement(tournament_id, 0)
    if slot == QuantSourceSlot.BOSS_CONTINUOUS_FIXED and boss_continuous_fixed_is_mixed(tournament_id):
        return draw_quant_mixed_format_without_replacement(tournament_id, 1)
    slots = t_cst.QUANT_FIXED_FORMAT_SLOTS + t_cst.QUANT_UNCREATED_FIXED_FORMAT_SLOTS
    return draw_quant_format_without_replacement(tournament_id, slots.index(slot), covering=t_cst.QUANT_FORMAT_COVERING_SLOTS)


def legacy_slot_draw(tournament_id: str, slot: QuantSourceSlot) -> QuantSlotDraw:
    """Before the kind draw: a slot's static layout (QUANT_SLOT_SPECS type, legacy_slot_format, FREEFORM_BUDGET_SLOTS) in
    the shape of a draw."""
    if QUANT_SLOT_SPECS[slot].task_type == TaskType.QUANTFREEFORMTASK:
        return QuantSlotDraw(slot=slot, kind=QuantKind.FREE, nats_budget=slot_nats_budget(tournament_id, slot))
    quant_format = legacy_slot_format(tournament_id, slot)
    bit_width = next(
        (
            option.bit_width
            for draw_kind in t_cst.QUANT_DRAW_KINDS
            for option in draw_kind.options
            if option.quant_format == quant_format
        ),
        None,
    )
    return QuantSlotDraw(slot=slot, kind=quant_kind_of(quant_format.spec()), quant_format=quant_format, bit_width=bit_width)


def quant_slot_draw(tournament_id: str, slot: QuantSourceSlot, tournament_created_at: datetime) -> QuantSlotDraw:
    """What a slot of a quant tournament is. A tournament created before the draw, and a slot outside the draw (the ones
    nothing creates), keep the static layout."""
    if not draws_quant_kinds(tournament_created_at) or slot not in t_cst.QUANT_KIND_DRAW_SLOTS:
        return legacy_slot_draw(tournament_id, slot)
    return draw_quant_kinds(tournament_id, tournament_draw_kinds(tournament_created_at))[slot]


async def _tournament_created_at(tournament_id: str, config: Config) -> datetime:
    tournament, created_at = await tournament_sql.get_tournament_with_created_at(tournament_id, config.psql_db)
    if tournament is None or created_at is None:
        raise ValueError(f"Tournament {tournament_id} not found; cannot draw the kinds of its compression tasks")
    return created_at


async def tournament_slot_draw(tournament_id: str, slot: QuantSourceSlot, config: Config) -> QuantSlotDraw:
    """quant_slot_draw for a stored tournament, read with its creation time."""
    return quant_slot_draw(tournament_id, slot, await _tournament_created_at(tournament_id, config))
