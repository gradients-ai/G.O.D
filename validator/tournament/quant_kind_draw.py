"""The kind of every compression slot of a quant tournament: free, fixed, mixed precision or MLX.

This is the one place that decides what a slot is. quant_slot_draw gives a slot's kind, named format, bit width and (free
only) nats budget; the slot's task type follows the kind (QuantSlotDraw.task_type). Everything is seeded by the tournament
id, so every validator, a restart, a replacement and a round task created without its seed get the same answer.

The draw applies to every compression tournament and goes through QUANT_KIND_DRAW_SLOTS in order:

- Kinds are drawn without replacement: the tournament's kinds (QUANT_DRAW_KINDS) are shuffled and handed out one per slot
  until each has been used, then shuffled again for the next pass.
- Each kind picks one of its options (named format, bit width) at random. In the first pass any option may be picked.
  From the second pass on, an option whose width was already picked in the tournament is left out; a kind with no option
  left is skipped for that pass. free has no width, so it may repeat.
- The tournament's Affine slot (affine_quant.affine_slot) never takes a kind in AFFINE_QUANT_EXCLUDED_KINDS, a kind its
  task could not be graded on. The set is empty today: the Affine task is graded on generations in vLLM for every kind
  (a GGUF upload decoded to bf16 first), so the Affine slot draws like any other. A kind in the set drawn for that slot
  swaps with the nearest slot of the same pass (earlier first), so the pass still holds every kind once.
- A mixed-precision budget is a width of its own; whole-bit widths are shared across kinds (fixed 3-bit uses up MLX 3-bit).
- A slot drawn free takes its nats budget from quant_nats_budget.slot_nats_budget over the slots the draw made free: one of
  them has budget 0, the others are drawn, and a free slot never repeats the budget of another one (free_slot_budgets).
  The first pass holds every kind, so every tournament has a free slot.

A slot linked to a text task always compresses the model that text task passes in. When the drawn kind cannot use that
model (quant_shapes.check_quant_kind_fit), the slot's kind is changed instead (slot_draw_for_model, refit_slot_draw):
another kind the model fits, with an option of the same width as the drawn one if there is one, else of a width no other
slot of the tournament drew, else free. The Affine slot still never takes an excluded kind, and the choice is seeded by
the tournament and slot, so a task created for the same slot on the same model gets the same kind (a held task whose
kind already fits a new model keeps it: quant_sources.refit_chained_task).
"""

import random
from collections.abc import Collection

from core.logging import get_logger
from core.models.quant_models import QuantKind
from validator.scoring.constants import QUANT_NATS_BUDGET_CHOICES
from validator.tasks import quant_shapes
from validator.tournament import constants as t_cst
from validator.tournament.affine_quant import affine_slot
from validator.tournament.models import QuantDrawKind
from validator.tournament.models import QuantKindOption
from validator.tournament.models import QuantSlotDraw
from validator.tournament.models import QuantSourceSlot
from validator.tournament.quant_nats_budget import slot_nats_budget
from validator.tournament.quant_nats_budget import zero_budget_slot


logger = get_logger(__name__)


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
    pass_of: dict[QuantSourceSlot, int] = {}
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
            pass_of[slot] = draw_pass
            if option.width_key is not None:
                used_widths.add(option.width_key)
    _keep_affine_slot_loadable(picked, pass_of, affine_slot(tournament_id), slots)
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


def _keep_affine_slot_loadable(
    picked: dict[QuantSourceSlot, tuple[QuantKind, QuantKindOption]],
    pass_of: dict[QuantSourceSlot, int],
    affine: QuantSourceSlot,
    slots: tuple[QuantSourceSlot, ...],
) -> None:
    """The Affine slot swaps a kind it cannot take (AFFINE_QUANT_EXCLUDED_KINDS) with the nearest slot of the same pass
    that has a kind it can, earlier slots first. A swap within a pass keeps every rule of the draw: each kind still
    appears once in the pass and the same widths are used."""
    if affine not in picked or picked[affine][0] not in t_cst.AFFINE_QUANT_EXCLUDED_KINDS:
        return
    at = slots.index(affine)
    by_distance = sorted((abs(i - at), i > at, slot) for i, slot in enumerate(slots) if slot != affine)
    for _, _, slot in by_distance:
        if pass_of[slot] == pass_of[affine] and picked[slot][0] not in t_cst.AFFINE_QUANT_EXCLUDED_KINDS:
            picked[affine], picked[slot] = picked[slot], picked[affine]
            return
    raise ValueError(f"the kind draw left the Affine slot {affine.value} no kind it can take in its pass")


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


def quant_slot_draw(tournament_id: str, slot: QuantSourceSlot) -> QuantSlotDraw:
    """What a slot of a quant tournament is. Only the slots in QUANT_KIND_DRAW_SLOTS have a task; any other raises.

    BOSS_CONTINUOUS_FIXED, a slot of tournaments created before BOSS_R2_FIXED replaced it, is drawn over
    PREVIOUS_QUANT_KIND_DRAW_SLOTS; every other slot draws the same under both tuples."""
    return draw_quant_kinds(tournament_id, slots=_draw_slots(slot))[slot]


def _draw_slots(slot: QuantSourceSlot) -> tuple[QuantSourceSlot, ...]:
    """The slot tuple a slot is drawn over: QUANT_KIND_DRAW_SLOTS, or PREVIOUS_QUANT_KIND_DRAW_SLOTS for a slot only it
    has (BOSS_CONTINUOUS_FIXED). Any other slot raises."""
    if slot in t_cst.QUANT_KIND_DRAW_SLOTS:
        return t_cst.QUANT_KIND_DRAW_SLOTS
    if slot in t_cst.PREVIOUS_QUANT_KIND_DRAW_SLOTS:
        return t_cst.PREVIOUS_QUANT_KIND_DRAW_SLOTS
    raise ValueError(f"Compression slot {slot.value} is not in the kind draw (QUANT_KIND_DRAW_SLOTS)")


def _width_key(draw: QuantSlotDraw, kinds: tuple[QuantDrawKind, ...]) -> str | None:
    """The width a slot's draw used up (QuantKindOption.width_key); None for free."""
    for draw_kind in kinds:
        if draw_kind.kind == draw.kind:
            for option in draw_kind.options:
                if option.quant_format == draw.quant_format:
                    return option.width_key
    return None


def refit_slot_draw(
    tournament_id: str,
    slot: QuantSourceSlot,
    fitting: Collection[QuantKind],
    kinds: tuple[QuantDrawKind, ...] = t_cst.QUANT_DRAW_KINDS,
    slots: tuple[QuantSourceSlot, ...] | None = None,
) -> QuantSlotDraw | None:
    """The slot's draw for a model that only the kinds in `fitting` can use: the drawn one when its kind fits, else another
    kind of `fitting` with one of its options, picked in this order of preference:

    1. an option of the same width as the drawn one (fixed 4-bit for a GGUF 4-bit slot),
    2. an option of a width no other slot of the tournament drew (the draw's no-repeat-width rule),
    3. free, which has no width and may repeat (its nats budget one no other free slot of the tournament has, if any is left).

    The Affine slot never takes a kind in AFFINE_QUANT_EXCLUDED_KINDS. The pick within a tier is seeded by the tournament
    and slot, so the same slot and the same fitting kinds give the same draw. None when no kind fits. `slots` defaults to
    the tuple the slot is drawn over (_draw_slots).
    """
    draws = draw_quant_kinds(tournament_id, kinds, slots if slots is not None else _draw_slots(slot))
    drawn = draws[slot]
    if drawn.kind in fitting:
        return drawn
    excluded = t_cst.AFFINE_QUANT_EXCLUDED_KINDS if slot == affine_slot(tournament_id) else frozenset()
    options = [
        (draw_kind.kind, option)
        for draw_kind in kinds
        if draw_kind.kind in fitting and draw_kind.kind not in excluded
        for option in draw_kind.options
    ]
    own_width = _width_key(drawn, kinds)
    used_widths = {_width_key(draw, kinds) for other, draw in draws.items() if other != slot}
    tiers = (
        [(kind, option) for kind, option in options if own_width is not None and option.width_key == own_width],
        [(kind, option) for kind, option in options if option.width_key is not None and option.width_key not in used_widths],
        [(kind, option) for kind, option in options if option.width_key is None],
    )
    tier = next((tier for tier in tiers if tier), None)
    if tier is None:
        return None
    kind, option = random.Random(f"{tournament_id}:quant_kind_refit:{slot.value}").choice(tier)
    nats_budget = None
    if kind == QuantKind.FREE:
        given = {draw.nats_budget for other, draw in draws.items() if other != slot and draw.kind == QuantKind.FREE}
        choices = [choice for choice in QUANT_NATS_BUDGET_CHOICES if choice not in given] or list(QUANT_NATS_BUDGET_CHOICES)
        nats_budget = random.Random(f"{tournament_id}:nats_budget:{slot.value}:refit").choice(choices)
    return QuantSlotDraw(
        slot=slot, kind=kind, quant_format=option.quant_format, bit_width=option.bit_width, nats_budget=nats_budget
    )


def _describe(draw: QuantSlotDraw) -> str:
    return draw.kind.value if draw.quant_format is None else f"{draw.kind.value} {draw.quant_format.value}"


async def slot_draw_for_model(
    tournament_id: str, slot: QuantSourceSlot, model_id: str, *, raise_unavailable: bool = False
) -> QuantSlotDraw:
    """The draw a slot linked to a text task takes on that task's model (model_id, the text task's base: the text boss's
    output has its architecture). The drawn one when its kind can use the model (quant_shapes.check_quant_kind_fit);
    else refit_slot_draw over the kinds that can, logged. When none can, the drawn one, logged as an error: the task is
    still created and released on the model, as before kinds were re-decided.

    When the model's config.json cannot be downloaded (quant_shapes.QuantConfigUnavailable) the fit is unknown, never taken
    as a fit: the drawn one, logged as unchecked (with raise_unavailable, the error is raised instead). A held task is
    checked again when it is released (quant_sources.refit_chained_task)."""
    drawn = quant_slot_draw(tournament_id, slot)
    try:
        reason = await quant_shapes.check_quant_kind_fit(model_id, drawn.kind)
        if reason is None:
            return drawn
        fitting = [
            draw_kind.kind
            for draw_kind in t_cst.QUANT_DRAW_KINDS
            if draw_kind.kind != drawn.kind and await quant_shapes.check_quant_kind_fit(model_id, draw_kind.kind) is None
        ]
    except quant_shapes.QuantConfigUnavailable as e:
        if raise_unavailable:
            raise
        logger.warning(
            f"Tournament {tournament_id}: slot {slot.value} keeps {_describe(drawn)} on the text model {model_id} unchecked "
            f"({e}); the kind is checked again at release"
        )
        return drawn
    refit = refit_slot_draw(tournament_id, slot, fitting)
    if refit is None:
        logger.error(
            f"Tournament {tournament_id}: slot {slot.value} drew {_describe(drawn)}, and no compression kind can use the text "
            f"model {model_id} ({reason}); the slot keeps {_describe(drawn)} on that model"
        )
        return drawn
    logger.warning(
        f"Tournament {tournament_id}: slot {slot.value} changes kind {_describe(drawn)} -> {_describe(refit)} for the text "
        f"model {model_id}: {reason}"
    )
    return refit
