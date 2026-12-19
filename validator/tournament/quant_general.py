"""General compression tasks: the slots of a quant tournament that compress a public base model on general web text.

A general slot (QUANT_GENERAL_SLOTS, in a tournament created from QUANT_GENERAL_EFFECTIVE_FROM) has no text seed behind
it. Its kind, format and nats budget still come from the tournament's kind draw (quant_kind_draw.py): general is a
property of the slot, laid over whatever kind the draw gives it. This module decides which slots are general, draws the
slot's model and creates its task with its source row (source_kind general), so the slot never has two live tasks and the
task never exists without its row.

The model is seeded by the tournament and the slot, so a restart and a replacement keep it. The data is drawn at prep with a
fresh random key (validator/tasks/general_corpus.py); the task's `ds` label names the corpora, and its attempt is a label
that every new task of a slot increments. Documents of earlier draws are never drawn again, so a replacement gets new rows
and a new test set.
"""

import random
from collections.abc import AsyncGenerator
from datetime import datetime
from datetime import timezone
from uuid import UUID

from core.logging import get_logger
from validator.app.config import Config
from validator.db.sql import quant_sources as sources_sql
from validator.db.sql import tournaments as tournament_sql
from validator.tasks import general_corpus
from validator.tasks.models import RawTask
from validator.tasks.quant_shapes import filter_quant_compatible
from validator.tasks.synthetics.scheduler import create_general_quant_task
from validator.tournament import constants as t_cst
from validator.tournament import quant_sources
from validator.tournament.models import QuantSourceKind
from validator.tournament.models import QuantSourceSlot
from validator.tournament.models import QuantTaskSource
from validator.tournament.quant_kind_draw import quant_slot_draw


logger = get_logger(__name__)


def is_general_slot(slot: QuantSourceSlot, tournament_created_at: datetime) -> bool:
    """Whether a slot of a tournament created at tournament_created_at (a naive time is UTC) is a general task."""
    created_at = tournament_created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return slot in t_cst.QUANT_GENERAL_SLOTS and created_at >= t_cst.QUANT_GENERAL_EFFECTIVE_FROM


async def _tournament_created_at(tournament_id: str, config: Config) -> datetime:
    tournament, created_at = await tournament_sql.get_tournament_with_created_at(tournament_id, config.psql_db)
    if tournament is None or created_at is None:
        raise ValueError(f"Tournament {tournament_id} not found; cannot tell whether its compression slots are general")
    return created_at


async def tournament_slot_is_general(tournament_id: str, slot: QuantSourceSlot, config: Config) -> bool:
    """is_general_slot for a stored tournament. A slot outside QUANT_GENERAL_SLOTS never reads the tournament."""
    if slot not in t_cst.QUANT_GENERAL_SLOTS:
        return False
    return is_general_slot(slot, await _tournament_created_at(tournament_id, config))


def general_model_candidates(tournament_id: str, slot: QuantSourceSlot) -> list[str]:
    """The models of the slot's size band in the order the slot tries them: a shuffle seeded by the tournament and slot."""
    low, high = t_cst.QUANT_GENERAL_MODEL_BANDS_B[slot]
    top_included = high >= max(band_high for _, band_high in t_cst.QUANT_GENERAL_MODEL_BANDS_B.values())
    models = sorted(
        model_id
        for model_id, params_b in t_cst.GENERAL_QUANT_MODELS.items()
        if low <= params_b and (params_b <= high if top_included else params_b < high)
    )
    random.Random(f"{tournament_id}:general_quant_model:{slot.value}").shuffle(models)
    return models


async def _as_stream(model_ids: list[str]) -> AsyncGenerator[str, None]:
    for model_id in model_ids:
        yield model_id


async def draw_general_model(tournament_id: str, slot: QuantSourceSlot) -> str:
    """The slot's model: the first of general_model_candidates that passes the quant shape check now."""
    candidates = general_model_candidates(tournament_id, slot)
    async for model_id in filter_quant_compatible(_as_stream(candidates)):
        return model_id
    raise ValueError(
        f"Tournament {tournament_id}: none of the {len(candidates)} general models of slot {slot.value} passes the quant "
        f"shape check"
    )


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
    created_at = await _tournament_created_at(tournament_id, config)
    draw = quant_slot_draw(tournament_id, slot, created_at)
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
