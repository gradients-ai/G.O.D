"""General compression tasks: the slots of a quant tournament that compress a public base model on general web text.

A general slot (QUANT_GENERAL_SLOTS) has no text seed behind it, unless the slot already had a text-seed task (a
tournament that was running when general tasks were deployed keeps its text seeds). Its kind, format and nats budget
still come from the tournament's kind draw (quant_kind_draw.py): general is a property of the slot, laid over whatever
kind the draw gives it. This module decides which slots are general, draws the
slot's model and creates its task with its source row (source_kind general), so the slot never has two live tasks and the
task never exists without its row.

The model is seeded by the tournament and the slot, so a restart and a replacement keep it. The data is drawn at prep with a
fresh random key (validator/tasks/general_corpus.py); the task's `ds` label names the corpora, and its attempt is a label
that every new task of a slot increments. Documents of earlier draws are never drawn again, so a replacement gets new rows
and a new test set.

The same list gives a text-seed slot its own base (slot_own_base) when the slot's drawn kind cannot use its text seed's
model: drawn from the text seed's band, seeded by the tournament and slot, on the text task's data.
"""

import random
from collections.abc import AsyncGenerator
from collections.abc import Callable
from uuid import UUID

from core.logging import get_logger
from core.models.quant_models import QuantKind
from validator.app.config import Config
from validator.db.sql import quant_sources as sources_sql
from validator.tasks import general_corpus
from validator.tasks import quant_shapes
from validator.tasks.models import RawTask
from validator.tasks.quant_shapes import filter_gguf_supported
from validator.tasks.quant_shapes import filter_has_chat_template
from validator.tasks.quant_shapes import filter_mlx_supported
from validator.tasks.quant_shapes import filter_quant_compatible
from validator.tasks.synthetics.scheduler import create_general_quant_task
from validator.tasks.synthetics.scheduler import quant_flat_hours
from validator.tournament import constants as t_cst
from validator.tournament import quant_sources
from validator.tournament.models import QUANT_SLOT_SPECS
from validator.tournament.models import QuantSourceKind
from validator.tournament.models import QuantSourceSlot
from validator.tournament.models import QuantTaskSource
from validator.tournament.models import SeedRole
from validator.tournament.quant_kind_draw import quant_slot_draw


logger = get_logger(__name__)

# Extra model checks for the kind a general slot drew, applied after the quant shape check (e.g. MLX skips granite,
# GGUF takes only the architectures its layout check knows).
KIND_MODEL_FILTERS: dict[QuantKind, Callable[[AsyncGenerator[str, None]], AsyncGenerator[str, None]]] = {
    QuantKind.MLX: filter_mlx_supported,
    QuantKind.GGUF: filter_gguf_supported,
}


def is_general_slot(slot: QuantSourceSlot) -> bool:
    """Whether the slot plays general tasks (QUANT_GENERAL_SLOTS)."""
    return slot in t_cst.QUANT_GENERAL_SLOTS


async def tournament_slot_is_general(tournament_id: str, slot: QuantSourceSlot, config: Config) -> bool:
    """Whether the slot of a stored tournament draws a general task: it is a general slot and has never had a text-seed
    task. A text-seed row (superseded or not) means its tasks were created before general tasks were deployed, or that
    the slot fell back to a text seed; its replacements stay text seed. A slot outside QUANT_GENERAL_SLOTS reads nothing."""
    if not is_general_slot(slot):
        return False
    rows = await sources_sql.list_quant_task_sources(tournament_id, config.psql_db)
    return not any(row.slot == slot and row.source_kind == QuantSourceKind.TEXT_SEED for row in rows)


def _seeded_models(tournament_id: str, slot: QuantSourceSlot, low: float, high: float, top_included: bool) -> list[str]:
    """The GENERAL_QUANT_MODELS of a size band in the order the slot tries them: a shuffle seeded by the tournament and slot."""
    models = sorted(
        model_id
        for model_id, params_b in t_cst.GENERAL_QUANT_MODELS.items()
        if low <= params_b and (params_b <= high if top_included else params_b < high)
    )
    random.Random(f"{tournament_id}:general_quant_model:{slot.value}").shuffle(models)
    return models


def general_model_candidates(tournament_id: str, slot: QuantSourceSlot) -> list[str]:
    """The models of the slot's size band in the order the slot tries them: a shuffle seeded by the tournament and slot."""
    low, high = t_cst.QUANT_GENERAL_MODEL_BANDS_B[slot]
    top_included = high >= max(band_high for _, band_high in t_cst.QUANT_GENERAL_MODEL_BANDS_B.values())
    return _seeded_models(tournament_id, slot, low, high, top_included)


def own_base_candidates(tournament_id: str, slot: QuantSourceSlot) -> list[str]:
    """The models a slot tries for its own base (QUANT_OWN_BASE_MODEL_BANDS_B of its text seed role), in seeded order."""
    low, high = t_cst.QUANT_OWN_BASE_MODEL_BANDS_B[QUANT_SLOT_SPECS[slot].text_role]
    return _seeded_models(tournament_id, slot, low, high, top_included=True)


async def _as_stream(model_ids: list[str]) -> AsyncGenerator[str, None]:
    for model_id in model_ids:
        yield model_id


async def draw_general_model(tournament_id: str, slot: QuantSourceSlot) -> str:
    """The slot's model: the first of general_model_candidates that passes the quant shape check for the slot's drawn kind
    now (quant_kind_compatible), and the extra check of that kind (KIND_MODEL_FILTERS) where it has one."""
    return await _first_fitting_model(tournament_id, slot, general_model_candidates(tournament_id, slot), "general models")


async def draw_own_base(tournament_id: str, slot: QuantSourceSlot) -> str:
    """The slot's own base: the first of own_base_candidates that passes the checks of draw_general_model for the slot's
    drawn kind and, for a slot on chat data (the continuous seed), has a chat template of its own."""
    chat = QUANT_SLOT_SPECS[slot].text_role == SeedRole.TEXT_CONTINUOUS
    candidates = own_base_candidates(tournament_id, slot)
    return await _first_fitting_model(tournament_id, slot, candidates, "own-base models", chat=chat)


async def slot_own_base(tournament_id: str, slot: QuantSourceSlot, model_id: str) -> str | None:
    """None when a task of the slot's drawn kind can use model_id (the text seed's model, which a chained task compresses
    trained); else the slot's own base (draw_own_base), logged. Seeded by the tournament and slot, so a recreated or
    re-pointed task of the slot gets the same base."""
    kind = quant_slot_draw(tournament_id, slot).kind
    reason = await quant_shapes.check_quant_kind_fit(model_id, kind)
    if reason is None:
        return None
    base = await draw_own_base(tournament_id, slot)
    logger.warning(
        f"Tournament {tournament_id}: slot {slot.value} drew {kind.value}, which cannot use the text model {model_id} "
        f"({reason}); the slot compresses its own base {base} on the same data"
    )
    return base


def own_base_params(model_id: str) -> int:
    """The listed size of an own base (GENERAL_QUANT_MODELS), in params."""
    return round(t_cst.GENERAL_QUANT_MODELS[model_id] * 1e9)


async def chained_task_own_base(task_id: UUID | str, model_id: str, config: Config) -> str | None:
    """slot_own_base for a held task of a bound quant tournament chained on a text seed (its source row names the
    tournament and slot); None for any other task."""
    source = await sources_sql.get_quant_task_source(task_id, config.psql_db)
    if source is None or source.source_kind != QuantSourceKind.TEXT_SEED:
        return None
    return await slot_own_base(source.quant_tournament_id, source.slot, model_id)


def apply_own_base(task: RawTask, model_id: str) -> None:
    """Put a held chained task on its slot's own base: the model, its listed size and the flat hours for that size (prep
    resizes them from the task's own stats). The upstream link and the data stay."""
    task.model_id = model_id
    task.model_params_count = own_base_params(model_id)
    task.hours_to_complete = quant_flat_hours(task.task_type, task.model_params_count, boss=True)


async def _first_fitting_model(
    tournament_id: str, slot: QuantSourceSlot, candidates: list[str], label: str, *, chat: bool = False
) -> str:
    shape_passed: list[str] = []

    async def _counted(stream: AsyncGenerator[str, None]) -> AsyncGenerator[str, None]:
        async for model_id in stream:
            shape_passed.append(model_id)
            yield model_id

    kind = quant_slot_draw(tournament_id, slot).kind
    models = _counted(filter_quant_compatible(_as_stream(candidates), kind=kind))
    kind_filter = KIND_MODEL_FILTERS.get(kind)
    if kind_filter is not None:
        models = kind_filter(models)
    if chat:
        models = filter_has_chat_template(models)
    async for model_id in models:
        return model_id
    if kind_filter is not None and shape_passed:
        failed = f"the {kind.value} check ({len(shape_passed)} passed the quant shape check)"
    else:
        failed = "the quant shape check"
    if chat:
        failed += " and has a chat template"
    raise ValueError(f"Tournament {tournament_id}: none of the {len(candidates)} {label} of slot {slot.value} passes {failed}")


async def _general_slot_rows(tournament_id: str, slot: QuantSourceSlot, config: Config) -> list[QuantTaskSource]:
    """The general source rows the slot has had (superseded ones included)."""
    rows = await sources_sql.list_quant_task_sources(tournament_id, config.psql_db)
    return [row for row in rows if row.slot == slot and row.source_kind == QuantSourceKind.GENERAL]


async def next_general_attempt(tournament_id: str, slot: QuantSourceSlot, config: Config) -> int:
    """The attempt of the slot's next task: one more than the tasks the slot has had (superseded ones included)."""
    return len(await _general_slot_rows(tournament_id, slot, config)) + 1


async def general_slot_model(tournament_id: str, slot: QuantSourceSlot, config: Config) -> str:
    """The slot's model: the one its earlier tasks were created on when it has had any (a replacement keeps the model even
    when the hub cannot be read now), else a fresh draw."""
    for row in await _general_slot_rows(tournament_id, slot, config):
        if row.source_model_repo:
            return row.source_model_repo
    return await draw_general_model(tournament_id, slot)


async def create_general_slot_task(tournament_id: str, slot: QuantSourceSlot, config: Config, *, boss: bool) -> RawTask:
    """A new general task for a slot: the slot's model, the kind, format and nats budget of the tournament's kind draw,
    and the next attempt of the slot's corpus draw. boss selects the boss-round hours budget."""
    draw = quant_slot_draw(tournament_id, slot)
    primary, secondary = general_corpus.pick_corpora(tournament_id, slot.value)
    ds = general_corpus.GeneralQuantDs(
        primary=primary,
        secondary=secondary,
        tournament_id=tournament_id,
        slot=slot.value,
        attempt=await next_general_attempt(tournament_id, slot, config),
    )
    model_id = await general_slot_model(tournament_id, slot, config)
    listed_size = t_cst.GENERAL_QUANT_MODELS.get(model_id)
    if listed_size is None:
        # A slot whose stored model has since left the list: its size is looked up on the hub at creation instead.
        logger.warning(
            f"General slot {slot.value} of {tournament_id}: {model_id} is not in GENERAL_QUANT_MODELS; hub lookup for its size"
        )
    return await create_general_quant_task(
        config,
        draw.task_type,
        model_id=model_id,
        model_params_count=round(listed_size * 1e9) if listed_size is not None else 0,
        ds=ds.label(),
        quant_format=draw.quant_format,
        boss=boss,
        tournament_id=tournament_id,
        nats_budget=draw.nats_budget,
    )


def new_general_task_source(task: RawTask, tournament_id: str, slot: QuantSourceSlot) -> QuantTaskSource:
    """The source row of a freshly created general task: no text seed, the base model as its source model."""
    return QuantTaskSource(
        quant_task_id=UUID(str(task.task_id)),
        quant_tournament_id=tournament_id,
        slot=slot,
        source_kind=QuantSourceKind.GENERAL,
        source_model_repo=task.model_id,
    )


async def create_recorded_general_task(
    tournament_id: str, slot: QuantSourceSlot, config: Config, *, boss: bool, replacing_task_id: UUID | None = None
) -> tuple[RawTask, QuantTaskSource]:
    """Create a slot's general task and record its source row. Returns the task and the live row of the slot: when the row
    names another task, a concurrent pass got there first and the task created here is already deleted."""
    task = await create_general_slot_task(tournament_id, slot, config, boss=boss)
    source = await quant_sources.record_new_quant_task(
        new_general_task_source(task, tournament_id, slot), config, replacing_task_id
    )
    return task, source
