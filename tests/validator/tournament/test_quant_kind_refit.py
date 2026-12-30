"""A compression slot linked to a text task always compresses that task's model; a kind that cannot use it is changed.

Text seeds draw any model of their band, so the kind a slot drew may not fit the model. The slot then takes another kind
the model fits (quant_kind_draw.refit_slot_draw, driven by quant_shapes.check_quant_kind_fit through slot_draw_for_model):
an option of the drawn width first, else a width no other slot drew, else free; never an excluded kind on the Affine slot;
seeded by the tournament and slot. When no kind fits, the drawn kind stays and an error names the model. The re-decision
runs at every point a task takes a text model: seed creation, a round task with no seed, both re-points, the release.
General slots draw their own model from GENERAL_QUANT_MODELS and are not touched.
"""

import re
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from uuid import UUID
from uuid import uuid4

import pytest

from core.models.quant_models import QuantKind
from core.models.quant_models import QuantPenaltyUnit
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from tests.validator.tournament.test_quant_text_linkage import QUANT_TID
from tests.validator.tournament.test_quant_text_linkage import QuantWorld
from tests.validator.tournament.test_quant_text_linkage import _fail_quant_role
from tests.validator.tournament.test_quant_text_linkage import _round_task_without_seed
from tests.validator.tournament.test_seed_tasks import _instruct
from tests.validator.tournament.test_seed_tasks import env  # noqa: F401  (fixture)
from validator.db import constants as db_cst
from validator.db.sql import tasks as task_sql
from validator.scoring.constants import QUANT_NATS_BUDGET_CHOICES
from validator.tasks import quant_shapes
from validator.tasks.models import QuantFixedRawTask
from validator.tasks.models import QuantFreeformRawTask
from validator.tasks.synthetics import scheduler
from validator.tournament import constants as t_cst
from validator.tournament import orchestrator
from validator.tournament import quant_general
from validator.tournament import quant_kind_draw
from validator.tournament import seed_tasks
from validator.tournament import task_creator
from validator.tournament.affine_quant import affine_slot
from validator.tournament.models import QUANT_SLOT_SPECS
from validator.tournament.models import QuantSourceSlot
from validator.tournament.models import SeedRole
from validator.tournament.quant_kind_draw import draw_quant_kinds
from validator.tournament.quant_kind_draw import quant_slot_draw
from validator.tournament.quant_kind_draw import refit_slot_draw


REAL_UPDATE_TASK = task_sql.update_task
ALL_KINDS = frozenset(QuantKind)
TIDS = [f"refit_{i}" for i in range(200)]
SLOTS = t_cst.QUANT_KIND_DRAW_SLOTS


def _width(draw) -> str | None:
    return quant_kind_draw._width_key(draw, t_cst.QUANT_DRAW_KINDS)


def _without(kind: QuantKind) -> frozenset[QuantKind]:
    return ALL_KINDS - {kind}


def _other_track(kind: QuantKind) -> frozenset[QuantKind]:
    """Fitting kinds that force a change of track: only free for a fixed-track kind, only the fixed-track kinds for free."""
    return frozenset({QuantKind.FREE}) if kind != QuantKind.FREE else _without(QuantKind.FREE)


class TestRefitSlotDraw:
    def test_a_model_that_fits_the_drawn_kind_keeps_the_draw(self):
        for tid in TIDS[:50]:
            for slot in SLOTS:
                drawn = quant_slot_draw(tid, slot)
                assert refit_slot_draw(tid, slot, ALL_KINDS) == drawn
                assert refit_slot_draw(tid, slot, {drawn.kind}) == drawn

    def test_a_model_that_does_not_fit_gets_a_kind_it_fits(self):
        for tid in TIDS:
            for slot in SLOTS:
                drawn = quant_slot_draw(tid, slot)
                fitting = _without(drawn.kind)
                refit = refit_slot_draw(tid, slot, fitting)
                assert refit.kind in fitting and refit.slot == slot
                assert (refit.quant_format is None) == (refit.kind == QuantKind.FREE)
                # Only a free slot has a budget, as in the draw.
                assert (refit.nats_budget is not None) == (refit.kind == QuantKind.FREE)

    def test_the_same_width_is_preferred(self):
        seen = 0
        for tid in TIDS:
            for slot in SLOTS:
                drawn = quant_slot_draw(tid, slot)
                fitting = _without(drawn.kind)
                same_width = [
                    option
                    for draw_kind in t_cst.QUANT_DRAW_KINDS
                    if draw_kind.kind in fitting
                    for option in draw_kind.options
                    if _width(drawn) is not None and option.width_key == _width(drawn)
                ]
                if not same_width or (slot == affine_slot(tid) and QuantKind.GGUF in fitting):
                    continue
                seen += 1
                refit = refit_slot_draw(tid, slot, fitting)
                assert _width(refit) == _width(drawn), (tid, slot, drawn, refit)
        assert seen > 100

    def test_a_new_width_is_one_no_other_slot_drew_else_free(self):
        """No option of the drawn width (a GGUF 4-bit slot where only free and fixed fit): a width the tournament has not
        used, and free when every fitting width is used."""
        seen_width = seen_free = 0
        for tid in TIDS:
            draws = draw_quant_kinds(tid)
            for slot in SLOTS:
                drawn = draws[slot]
                if drawn.kind == QuantKind.FREE:
                    continue
                fitting = {QuantKind.FREE, QuantKind.FIXED if drawn.kind != QuantKind.FIXED else QuantKind.MIXED}
                fitting_widths = {o.width_key for k in t_cst.QUANT_DRAW_KINDS if k.kind in fitting for o in k.options}
                if _width(drawn) in fitting_widths:
                    continue
                used = {_width(draw) for other, draw in draws.items() if other != slot}
                open_widths = {
                    option.width_key
                    for k in t_cst.QUANT_DRAW_KINDS
                    if k.kind in fitting
                    for option in k.options
                    if option.width_key is not None and option.width_key not in used
                }
                refit = refit_slot_draw(tid, slot, fitting)
                if open_widths:
                    seen_width += 1
                    assert _width(refit) in open_widths
                else:
                    seen_free += 1
                    assert refit.kind == QuantKind.FREE
        assert seen_width and seen_free

    def test_a_free_refit_takes_a_budget_no_other_free_slot_has(self):
        for tid in TIDS:
            draws = draw_quant_kinds(tid)
            for slot in SLOTS:
                if draws[slot].kind == QuantKind.FREE:
                    continue
                refit = refit_slot_draw(tid, slot, {QuantKind.FREE})
                given = {d.nats_budget for other, d in draws.items() if other != slot and d.kind == QuantKind.FREE}
                assert refit.kind == QuantKind.FREE and refit.nats_budget in QUANT_NATS_BUDGET_CHOICES
                if len(given) < len(QUANT_NATS_BUDGET_CHOICES):
                    assert refit.nats_budget not in given

    def test_the_same_slot_and_fitting_kinds_give_the_same_draw(self):
        for tid in TIDS[:50]:
            for slot in SLOTS:
                fitting = _without(quant_slot_draw(tid, slot).kind)
                assert refit_slot_draw(tid, slot, fitting) == refit_slot_draw(tid, slot, set(fitting))

    def test_the_affine_slot_never_takes_an_excluded_kind(self, monkeypatch):
        # Nothing is excluded today (AFFINE_QUANT_EXCLUDED_KINDS is empty): the rule is held with GGUF put back in it.
        monkeypatch.setattr(t_cst, "AFFINE_QUANT_EXCLUDED_KINDS", frozenset({QuantKind.GGUF}))
        seen = 0
        for tid in TIDS:
            slot = affine_slot(tid)
            drawn = quant_slot_draw(tid, slot)
            assert drawn.kind not in t_cst.AFFINE_QUANT_EXCLUDED_KINDS  # the draw's own rule still holds
            if drawn.kind == QuantKind.FREE:
                continue
            seen += 1
            refit = refit_slot_draw(tid, slot, {QuantKind.GGUF, QuantKind.FREE})
            assert refit.kind == QuantKind.FREE
            assert refit_slot_draw(tid, slot, {QuantKind.GGUF}) is None
        assert seen

    def test_with_nothing_excluded_the_affine_slot_can_be_refit_to_gguf(self):
        refits = []
        for tid in TIDS:
            slot = affine_slot(tid)
            if quant_slot_draw(tid, slot).kind in (QuantKind.GGUF, QuantKind.FREE):
                continue
            refits.append(refit_slot_draw(tid, slot, {QuantKind.GGUF, QuantKind.FREE}).kind)
        # A GGUF option of the drawn width, or of a width no other slot drew, is taken before free.
        assert QuantKind.GGUF in refits

    def test_no_fitting_kind_gives_none(self):
        for slot in SLOTS:
            assert refit_slot_draw(QUANT_TID, slot, set()) is None


def _fits(table: dict[str, frozenset[QuantKind]]):
    """A check_quant_kind_fit over a table of model -> kinds it fits (any model not listed fits every kind)."""
    calls: list[tuple[str, QuantKind]] = []

    async def check(model_id, kind, token=None):
        calls.append((model_id, kind))
        return None if kind in table.get(model_id, ALL_KINDS) else f"{kind.value} cannot use {model_id}"

    check.calls = calls
    return check


class TestSlotDrawForModel:
    async def test_a_fitting_model_is_checked_once_and_keeps_the_draw(self, monkeypatch):
        check = _fits({})
        monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", check)
        drawn = quant_slot_draw(QUANT_TID, QuantSourceSlot.R1)
        assert await quant_kind_draw.slot_draw_for_model(QUANT_TID, QuantSourceSlot.R1, "org/fits") == drawn
        assert check.calls == [("org/fits", drawn.kind)]

    async def test_a_non_fitting_model_changes_the_kind_and_logs_it(self, monkeypatch):
        slot = QuantSourceSlot.R2
        drawn = quant_slot_draw(QUANT_TID, slot)
        monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", _fits({"org/odd": _without(drawn.kind)}))
        logger = MagicMock()
        monkeypatch.setattr(quant_kind_draw, "logger", logger)

        first = await quant_kind_draw.slot_draw_for_model(QUANT_TID, slot, "org/odd")
        again = await quant_kind_draw.slot_draw_for_model(QUANT_TID, slot, "org/odd")

        assert first == again == refit_slot_draw(QUANT_TID, slot, _without(drawn.kind))
        assert first.kind != drawn.kind
        message = logger.warning.call_args.args[0]
        assert f"{drawn.kind.value}" in message and f"-> {first.kind.value}" in message and "org/odd" in message

    async def test_no_kind_fits_keeps_the_drawn_kind_and_logs_an_error(self, monkeypatch):
        monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", _fits({"org/remote-code": frozenset()}))
        logger = MagicMock()
        monkeypatch.setattr(quant_kind_draw, "logger", logger)
        drawn = quant_slot_draw(QUANT_TID, QuantSourceSlot.R1)
        assert await quant_kind_draw.slot_draw_for_model(QUANT_TID, QuantSourceSlot.R1, "org/remote-code") == drawn
        assert "org/remote-code" in logger.error.call_args.args[0]

    @pytest.mark.parametrize("fails_on", ["drawn", "other"])
    async def test_an_unreadable_config_is_not_a_fit_the_drawn_kind_stays_unchecked(self, monkeypatch, fails_on):
        """A config.json that cannot be downloaded tells nothing: it is never counted as a fit for another kind, and the
        drawn kind stays, logged as unchecked (the release checks again)."""
        slot = QuantSourceSlot.R2
        drawn = quant_slot_draw(QUANT_TID, slot)

        async def check(model_id, kind, token=None):
            if fails_on == "drawn" or kind != drawn.kind:
                raise quant_shapes.QuantConfigUnavailable(f"could not read config.json of {model_id}: 503")
            return f"{kind.value} cannot use {model_id}"

        monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", check)
        logger = MagicMock()
        monkeypatch.setattr(quant_kind_draw, "logger", logger)

        assert await quant_kind_draw.slot_draw_for_model(QUANT_TID, slot, "org/unreadable") == drawn
        message = logger.warning.call_args.args[0]
        assert "unchecked" in message and "org/unreadable" in message and "->" not in message
        logger.error.assert_not_called()


# ------------------------------------------------------------------------------------------------- the task points


def _real_held(task_type, upstream, quant_format, *, ds, dataset_type, hours, **fields):
    task = scheduler._new_quant_task(
        task_type,
        model_id=upstream.model_id,
        ds=ds,
        dataset_type=dataset_type,
        hours_to_complete=hours,
        quant_spec=quant_format.spec() if quant_format else None,
        upstream_task_id=upstream.task_id,
        status=TaskStatus.AWAITING_UPSTREAM,
        model_params_count=upstream.model_params_count,
        **fields,
    )
    task.task_id = uuid4()
    return task


class RefitWorld(QuantWorld):
    """QuantWorld with real quant task models (a change of track builds a new one), a store that keeps what update_task
    writes, and a hub whose models fit the kinds in `fits` (any other model fits every kind)."""

    def __init__(self, env, monkeypatch) -> None:  # noqa: F811
        super().__init__(env, monkeypatch)
        self.fits: dict[str, frozenset[QuantKind]] = {}
        self.budgets: list = []
        monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", self._check)
        monkeypatch.setattr(scheduler, "_freeform_penalty_fields", self._penalty_fields)

    async def _check(self, model_id, kind, token=None):
        return None if kind in self.fits.get(model_id, ALL_KINDS) else f"{kind.value} cannot use {model_id}"

    async def _penalty_fields(self, config, task_type, tournament_id, nats_budget):
        self.budgets.append((tournament_id, nats_budget))
        return dict(penalty_unit=QuantPenaltyUnit.NATS)

    async def _chained(self, config, task_type, upstream, *, quant_format, boss=True, tournament_id=None, nats_budget=None):
        task = _real_held(
            task_type,
            upstream,
            quant_format,
            ds=upstream.ds,
            dataset_type=scheduler._upstream_dataset_type(upstream),
            hours=2.0 if boss else 1.0,
        )
        self.created.append((task, upstream, quant_format, boss))
        self.env.tasks[task.task_id] = task
        return task

    async def _continuous(self, config, task_type, upstream, *, quant_format, train_index, tournament_id, nats_budget=None):
        task = _real_held(
            task_type,
            upstream,
            quant_format,
            ds=t_cst.continuous_quant_ds(train_index, tournament_id, "chunk-label"),
            dataset_type=scheduler._continuous_quant_dataset_type(),
            hours=2.0,
            training_data="https://minio/train-at-creation",
            test_data="https://minio/test-at-creation",
        )
        self.continuous_calls.append((task, upstream, quant_format, train_index, tournament_id))
        self.env.tasks[task.task_id] = task
        return task

    async def _update_task(self, task, _db):
        self.updates.append(task.task_id)
        self.env.tasks[UUID(str(task.task_id))] = task

    def stored(self, task):
        return self.env.tasks[UUID(str(task.task_id))]


@pytest.fixture
def rw(env, monkeypatch):  # noqa: F811
    return RefitWorld(env, monkeypatch)


def _assert_kind(task, draw) -> None:
    assert task.task_type == draw.task_type
    if draw.task_type == TaskType.QUANTFIXEDTASK:
        assert isinstance(task, QuantFixedRawTask) and task.quant_spec == draw.quant_format.spec()
    else:
        assert isinstance(task, QuantFreeformRawTask)


def _refit(slot: QuantSourceSlot, fitting) -> object:
    return refit_slot_draw(QUANT_TID, slot, fitting)


class TestCreation:
    @pytest.mark.parametrize("role", [SeedRole.QUANT_R1, SeedRole.BOSS_CONTINUOUS_FIXED])
    async def test_a_fitting_model_keeps_the_drawn_kind(self, rw, role):
        slot = seed_tasks.QUANT_SLOT_BY_SEED_ROLE[role]
        text_role = QUANT_SLOT_SPECS[slot].text_role
        task = await seed_tasks.draw_compression_task(role, QUANT_TID, rw.text_rows[text_role], rw.config)
        assert task.model_id == rw.text_task(text_role).model_id
        _assert_kind(task, quant_slot_draw(QUANT_TID, slot))

    @pytest.mark.parametrize("role", [SeedRole.QUANT_R1, SeedRole.BOSS_CONTINUOUS_FIXED])
    async def test_a_non_fitting_model_is_kept_and_the_kind_changes_the_same_way_each_time(self, rw, role):
        slot = seed_tasks.QUANT_SLOT_BY_SEED_ROLE[role]
        text_role = QUANT_SLOT_SPECS[slot].text_role
        model = rw.text_task(text_role).model_id
        drawn = quant_slot_draw(QUANT_TID, slot)
        rw.fits[model] = _without(drawn.kind)

        first = await seed_tasks.draw_compression_task(role, QUANT_TID, rw.text_rows[text_role], rw.config)
        again = await seed_tasks.draw_compression_task(role, QUANT_TID, rw.text_rows[text_role], rw.config)

        assert first.model_id == again.model_id == model
        expected = _refit(slot, _without(drawn.kind))
        assert expected.kind != drawn.kind
        _assert_kind(first, expected)
        _assert_kind(again, expected)

    async def test_a_round_task_without_its_seed_takes_the_seeds_kind(self, rw):
        model = rw.text_task(SeedRole.TEXT_R1).model_id
        rw.fits[model] = _other_track(quant_slot_draw(QUANT_TID, QuantSourceSlot.R1).kind)
        _fail_quant_role(rw, SeedRole.QUANT_R1)

        task = await _round_task_without_seed(rw, 1)

        assert task.model_id == model
        _assert_kind(task, _refit(QuantSourceSlot.R1, rw.fits[model]))

    async def test_no_kind_fits_keeps_the_drawn_kind_on_the_text_model(self, rw):
        model = rw.text_task(SeedRole.TEXT_R1).model_id
        rw.fits[model] = frozenset()
        task = await seed_tasks.draw_compression_task(SeedRole.QUANT_R1, QUANT_TID, rw.text_rows[SeedRole.TEXT_R1], rw.config)
        assert task.model_id == model
        _assert_kind(task, quant_slot_draw(QUANT_TID, QuantSourceSlot.R1))


class TestRepoint:
    async def _held_r2(self, rw):
        await rw.create_seeds()
        return rw.quant_task(SeedRole.QUANT_R2), rw.text_task(SeedRole.TEXT_R2)

    def _replacement(self, rw, model_id):
        new_text = _instruct(model_id=model_id, ds="org/ds-new", status=TaskStatus.TRAINING)
        rw.env.tasks[new_text.task_id] = new_text
        return new_text

    async def test_onto_a_fitting_model_the_kind_stays(self, rw):
        task, old_text = await self._held_r2(rw)
        new_text = self._replacement(rw, "org/fits")
        assert await seed_tasks.repoint_task_onto_seed(task, old_text, new_text, rw.config) is True
        stored = rw.stored(task)
        assert stored.model_id == "org/fits" and stored.upstream_task_id == new_text.task_id
        _assert_kind(stored, quant_slot_draw(QUANT_TID, QuantSourceSlot.R2))

    async def test_onto_a_non_fitting_model_the_kind_changes(self, rw):
        task, old_text = await self._held_r2(rw)
        fitting = _other_track(quant_slot_draw(QUANT_TID, QuantSourceSlot.R2).kind)
        rw.fits["org/odd"] = fitting
        new_text = self._replacement(rw, "org/odd")

        assert await seed_tasks.repoint_task_onto_seed(task, old_text, new_text, rw.config) is True
        stored = rw.stored(task)
        assert stored.model_id == "org/odd" and stored.task_id == task.task_id and stored.ds == new_text.ds
        _assert_kind(stored, _refit(QuantSourceSlot.R2, fitting))
        assert stored.hours_to_complete == scheduler._chained_hours(new_text, stored.task_type)

        # A later model the changed kind still fits keeps it; one it does not fit takes the slot's kind on that model.
        fits_all = self._replacement(rw, "org/fits")
        assert await seed_tasks.repoint_task_onto_seed(stored, new_text, fits_all, rw.config) is True
        _assert_kind(rw.stored(task), _refit(QuantSourceSlot.R2, fitting))
        rw.fits["org/drawn-only"] = frozenset({quant_slot_draw(QUANT_TID, QuantSourceSlot.R2).kind})
        drawn_only = self._replacement(rw, "org/drawn-only")
        assert await seed_tasks.repoint_task_onto_seed(rw.stored(task), fits_all, drawn_only, rw.config) is True
        _assert_kind(rw.stored(task), quant_slot_draw(QUANT_TID, QuantSourceSlot.R2))

    async def test_a_task_whose_kind_fits_is_never_changed_even_if_the_draw_differs(self, rw):
        """A task created under an earlier draw (a tournament running when the draw changed) keeps its kind."""
        task, old_text = await self._held_r2(rw)
        drawn = quant_slot_draw(QUANT_TID, QuantSourceSlot.R2)
        other_kind = next(iter(_other_track(drawn.kind)))
        other = next(k for k in t_cst.QUANT_DRAW_KINDS if k.kind == other_kind).options[0]
        legacy = await scheduler.change_quant_task_kind(
            rw.config,
            task,
            TaskType.QUANTFREEFORMTASK if other_kind == QuantKind.FREE else TaskType.QUANTFIXEDTASK,
            quant_format=other.quant_format,
            tournament_id=QUANT_TID,
        )
        rw.env.tasks[UUID(str(task.task_id))] = legacy
        new_text = self._replacement(rw, "org/fits")
        assert await seed_tasks.repoint_task_onto_seed(legacy, old_text, new_text, rw.config) is True
        assert rw.stored(task).task_type == legacy.task_type
        assert getattr(rw.stored(task), "quant_spec", None) == getattr(legacy, "quant_spec", None)

    async def test_the_round_repoint_re_decides_too(self, rw, monkeypatch):
        task, old_text = await self._held_r2(rw)
        fitting = _without(quant_slot_draw(QUANT_TID, QuantSourceSlot.R2).kind)
        rw.fits["org/odd"] = fitting
        new_text = self._replacement(rw, "org/odd")

        async def tournament_tasks(round_id, _db):
            return [MagicMock(task_id=task.task_id)]

        monkeypatch.setattr(task_creator, "get_tournament_tasks", tournament_tasks)
        monkeypatch.setattr(task_creator, "is_chained", lambda t: True)

        await task_creator._repoint_chained_dependents(old_text, new_text, "round_1", rw.config)

        stored = rw.stored(task)
        assert stored.upstream_task_id == new_text.task_id and stored.model_id == "org/odd"
        _assert_kind(stored, _refit(QuantSourceSlot.R2, fitting))


class TestRelease:
    async def test_a_fitting_model_is_released_with_the_drawn_kind(self, rw):
        task = await rw.create_round_task(1)
        raw = rw.land(SeedRole.TEXT_R1)
        await orchestrator._release_chained_task(task, rw.config)
        stored = rw.stored(task)
        assert stored.status == TaskStatus.PENDING and stored.model_id == raw
        _assert_kind(stored, quant_slot_draw(QUANT_TID, QuantSourceSlot.R1))

    async def test_a_model_found_unfit_at_release_keeps_the_model_and_changes_the_kind(self, rw):
        """Created while the model's kind could not be checked (the config did not download): the release decides again,
        and the boss's output is still the model."""
        task = await rw.create_round_task(1)
        raw = rw.land(SeedRole.TEXT_R1)
        fitting = _other_track(quant_slot_draw(QUANT_TID, QuantSourceSlot.R1).kind)
        rw.fits[rw.text_task(SeedRole.TEXT_R1).model_id] = fitting

        await orchestrator._release_chained_task(task, rw.config)

        stored = rw.stored(task)
        upstream = rw.text_task(SeedRole.TEXT_R1)
        assert stored.status == TaskStatus.PENDING and stored.model_id == raw
        _assert_kind(stored, _refit(QuantSourceSlot.R1, fitting))
        assert (stored.training_data, stored.test_data) == (upstream.training_data, upstream.test_data)

    async def test_no_kind_fits_releases_on_the_boss_output_with_the_drawn_kind(self, rw):
        task = await rw.create_round_task(1)
        raw = rw.land(SeedRole.TEXT_R1)
        rw.fits[rw.text_task(SeedRole.TEXT_R1).model_id] = frozenset()

        await orchestrator._release_chained_task(task, rw.config)

        stored = rw.stored(task)
        assert stored.status == TaskStatus.PENDING and stored.model_id == raw
        _assert_kind(stored, quant_slot_draw(QUANT_TID, QuantSourceSlot.R1))

    async def test_a_task_held_for_its_unprepped_text_task_does_not_check_its_kind(self, rw, monkeypatch):
        """The kind is decided only once nothing holds the release: a held task does not fetch the config or log a change
        on every pass."""
        task = await rw.create_round_task(1)
        rw.land(SeedRole.TEXT_R1)
        upstream = rw.text_task(SeedRole.TEXT_R1)
        prepped = (upstream.training_data, upstream.test_data)
        upstream.training_data = upstream.test_data = None
        rw.fits[upstream.model_id] = _other_track(quant_slot_draw(QUANT_TID, QuantSourceSlot.R1).kind)
        checks = []

        async def check(model_id, kind, token=None):
            checks.append((model_id, kind))
            return await rw._check(model_id, kind, token)

        monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", check)

        await orchestrator._release_chained_task(task, rw.config)
        await orchestrator._release_chained_task(task, rw.config)

        assert checks == []
        assert rw.stored(task).status == TaskStatus.AWAITING_UPSTREAM
        _assert_kind(rw.stored(task), quant_slot_draw(QUANT_TID, QuantSourceSlot.R1))

        upstream.training_data, upstream.test_data = prepped
        await orchestrator._release_chained_task(task, rw.config)

        assert checks and rw.stored(task).status == TaskStatus.PENDING
        _assert_kind(rw.stored(task), _refit(QuantSourceSlot.R1, rw.fits[upstream.model_id]))

    async def test_a_config_lost_between_the_two_checks_keeps_the_tasks_kind(self, rw, monkeypatch):
        """The task's kind is found not to fit, then the config cannot be read for the slot's other kinds: nothing is known
        about them, so the task keeps its kind rather than taking the drawn one unchecked."""
        task = await rw.create_round_task(1)
        rw.land(SeedRole.TEXT_R1)
        drawn = quant_slot_draw(QUANT_TID, QuantSourceSlot.R1)
        other = next(iter(_other_track(drawn.kind)))
        option = next(k for k in t_cst.QUANT_DRAW_KINDS if k.kind == other).options[0]
        moved = await scheduler.change_quant_task_kind(
            rw.config,
            rw.stored(task),
            TaskType.QUANTFREEFORMTASK if other == QuantKind.FREE else TaskType.QUANTFIXEDTASK,
            quant_format=option.quant_format,
            tournament_id=QUANT_TID,
        )
        rw.env.tasks[UUID(str(task.task_id))] = moved
        calls = []

        async def check(model_id, kind, token=None):
            calls.append(kind)
            if len(calls) == 1:
                return f"{kind.value} cannot use {model_id}"
            raise quant_shapes.QuantConfigUnavailable(f"could not read config.json of {model_id}: 503")

        monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", check)

        await orchestrator._release_chained_task(moved, rw.config)

        stored = rw.stored(task)
        assert len(calls) == 2 and stored.status == TaskStatus.PENDING
        assert stored.task_type == moved.task_type
        assert getattr(stored, "quant_spec", None) == getattr(moved, "quant_spec", None)

    async def test_an_unreadable_config_at_release_keeps_the_kind_unchecked(self, rw, monkeypatch):
        task = await rw.create_round_task(1)
        raw = rw.land(SeedRole.TEXT_R1)

        async def unreadable(model_id, kind, token=None):
            raise quant_shapes.QuantConfigUnavailable(f"could not read config.json of {model_id}: 503")

        monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", unreadable)

        await orchestrator._release_chained_task(task, rw.config)

        stored = rw.stored(task)
        assert stored.status == TaskStatus.PENDING and stored.model_id == raw
        _assert_kind(stored, quant_slot_draw(QUANT_TID, QuantSourceSlot.R1))


class TestChangeOfTrack:
    async def test_a_task_moved_to_free_takes_the_slots_budget_and_free_hours(self, rw):
        task = await seed_tasks.draw_compression_task(SeedRole.QUANT_R1, QUANT_TID, rw.text_rows[SeedRole.TEXT_R1], rw.config)
        drawn = quant_slot_draw(QUANT_TID, QuantSourceSlot.R1)
        if drawn.kind == QuantKind.FREE:
            pytest.skip("this tournament drew free for r1")
        refit = _refit(QuantSourceSlot.R1, {QuantKind.FREE})
        moved = await scheduler.change_quant_task_kind(
            rw.config, task, refit.task_type, quant_format=None, tournament_id=QUANT_TID, nats_budget=refit.nats_budget
        )
        assert isinstance(moved, QuantFreeformRawTask) and moved.task_id == task.task_id and moved.ds == task.ds
        assert rw.budgets[-1] == (QUANT_TID, refit.nats_budget) and moved.penalty_unit == QuantPenaltyUnit.NATS
        assert moved.hours_to_complete == scheduler.quant_flat_hours(TaskType.QUANTFREEFORMTASK, task.model_params_count, True)
        assert isinstance(task, QuantFixedRawTask)  # the task passed in is untouched

    async def test_the_same_kind_returns_the_task_itself(self, rw):
        task = await seed_tasks.draw_compression_task(SeedRole.QUANT_R1, QUANT_TID, rw.text_rows[SeedRole.TEXT_R1], rw.config)
        drawn = quant_slot_draw(QUANT_TID, QuantSourceSlot.R1)
        same = await scheduler.change_quant_task_kind(
            rw.config, task, drawn.task_type, quant_format=drawn.quant_format, tournament_id=QUANT_TID
        )
        assert same is task

    async def test_a_change_within_the_fixed_track_is_a_copy_with_the_new_spec(self, rw):
        task = await seed_tasks.draw_compression_task(SeedRole.QUANT_R1, QUANT_TID, rw.text_rows[SeedRole.TEXT_R1], rw.config)
        if not isinstance(task, QuantFixedRawTask):
            pytest.skip("this tournament drew free for r1")
        refit = next(
            r
            for kind in (QuantKind.FIXED, QuantKind.MIXED, QuantKind.MLX, QuantKind.GGUF)
            if (r := _refit(QuantSourceSlot.R1, {kind})) is not None and r.quant_format.spec() != task.quant_spec
        )
        moved = await scheduler.change_quant_task_kind(
            rw.config, task, refit.task_type, quant_format=refit.quant_format, tournament_id=QUANT_TID
        )
        assert moved is not task and moved.task_id == task.task_id and moved.quant_spec == refit.quant_format.spec()
        assert task.quant_spec != moved.quant_spec  # the task passed in is untouched


class TestGeneralSlots:
    async def test_a_general_slot_still_draws_its_model_from_the_list_and_never_re_decides(self, monkeypatch):
        check = _fits({})
        monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", check)

        async def passthrough(models, token=None, kind=None):
            async for model_id in models:
                yield model_id

        monkeypatch.setattr(quant_general, "filter_quant_compatible", passthrough)
        monkeypatch.setattr(quant_general, "KIND_MODEL_FILTERS", {})
        for slot in t_cst.QUANT_GENERAL_SLOTS:
            model = await quant_general.draw_general_model(QUANT_TID, slot)
            low, high = t_cst.QUANT_GENERAL_MODEL_BANDS_B[slot]
            assert model == quant_general.general_model_candidates(QUANT_TID, slot)[0]
            assert model in t_cst.GENERAL_QUANT_MODELS and low <= t_cst.GENERAL_QUANT_MODELS[model] <= high
        assert check.calls == []


class _Connection:
    """Records the statements update_task runs."""

    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple]] = []

    def transaction(self):
        return _NullContext()

    async def fetchval(self, query, *args):
        self.statements.append((query, args))

    async def execute(self, query, *args):
        self.statements.append((query, args))


class _NullContext:
    def __init__(self, value=None) -> None:
        self.value = value

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, *exc):
        return False


class TestSavingAChangeOfTrack:
    @pytest.mark.parametrize("to_free", [True, False])
    async def test_the_other_tracks_columns_are_cleared(self, monkeypatch, to_free):
        async def penalty_fields(config, task_type, tournament_id, nats_budget):
            return dict(penalty_unit=QuantPenaltyUnit.NATS)

        monkeypatch.setattr(scheduler, "_freeform_penalty_fields", penalty_fields)
        upstream = _instruct(model_id="org/base", ds="org/ds")
        fixed_format = next(k for k in t_cst.QUANT_DRAW_KINDS if k.kind == QuantKind.FIXED).options[0].quant_format
        dataset_type = scheduler._upstream_dataset_type(upstream)
        before = _real_held(
            TaskType.QUANTFIXEDTASK if to_free else TaskType.QUANTFREEFORMTASK,
            upstream,
            fixed_format if to_free else None,
            ds=upstream.ds,
            dataset_type=dataset_type,
            hours=2.0,
        )
        after = await scheduler.change_quant_task_kind(
            MagicMock(),
            before,
            TaskType.QUANTFREEFORMTASK if to_free else TaskType.QUANTFIXEDTASK,
            quant_format=None if to_free else fixed_format,
            tournament_id=QUANT_TID,
            nats_budget=0.02,
        )
        connection = _Connection()
        psql_db = MagicMock()
        psql_db.connection = AsyncMock(return_value=_NullContext(connection))
        monkeypatch.setattr(task_sql, "get_task", AsyncMock(return_value=before))
        tables = {
            db_cst.TASKS_TABLE: {db_cst.TASK_TYPE, "hours_to_complete", "model_id"},
            db_cst.QUANT_TASKS_TABLE: {
                db_cst.TASK_ID,
                db_cst.QUANT_SPEC,
                db_cst.BAR_CAP,
                db_cst.PENALTY_KNEE,
                db_cst.PENALTY_CURVATURE,
                db_cst.PENALTY_UNIT,
            },
        }
        monkeypatch.setattr(task_sql, "get_table_fields", AsyncMock(side_effect=lambda table, _c: tables[table]))

        await REAL_UPDATE_TASK(after, psql_db)

        base, quant = connection.statements
        assert "UPDATE tasks" in base[0] and after.task_type.value in base[1]
        assert db_cst.QUANT_TASKS_TABLE in quant[0]
        columns = re.findall(r"(\w+) = \$\d+", quant[0])
        written = dict(zip(columns, quant[1][1:]))
        if to_free:
            assert written[db_cst.QUANT_SPEC] is None and written[db_cst.PENALTY_UNIT] == QuantPenaltyUnit.NATS
            # The fixed row held NULLs in the penalty columns: the change writes the freeform defaults explicitly.
            defaults = QuantFreeformRawTask.model_fields
            for column in (db_cst.BAR_CAP, db_cst.PENALTY_KNEE, db_cst.PENALTY_CURVATURE):
                assert written[column] == defaults[column].default
        else:
            assert written[db_cst.QUANT_SPEC] == fixed_format.spec().model_dump()
            assert written[db_cst.BAR_CAP] is None and written[db_cst.PENALTY_KNEE] is None
            assert written[db_cst.PENALTY_UNIT] == QuantPenaltyUnit.RATIO.value
