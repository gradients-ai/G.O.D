"""A compression slot whose drawn kind cannot use its text seed's model compresses a base of its own.

Text seeds draw any model of their band, so the kind a slot drew may not fit it. At every point a compression task takes
the text task's model (creation of a seed and of a round task with no seed, the two re-points, the release, a recreated
copy) the slot then takes its own base (quant_general.slot_own_base): a GENERAL_QUANT_MODELS entry of its text seed's band
that fits the kind, seeded by the tournament and slot. The task keeps its kind and its text task's data. Each point is
checked three ways: a fitting model is kept, a non-fitting one is replaced by a fitting one, and the same slot gets the same
base again.
"""

from types import SimpleNamespace
from uuid import UUID
from uuid import uuid4

import pytest

from core.models.task_models import TaskStatus
from tests.validator.tournament.test_quant_text_linkage import CHUNK_INDEX
from tests.validator.tournament.test_quant_text_linkage import QUANT_TID
from tests.validator.tournament.test_quant_text_linkage import QuantWorld
from tests.validator.tournament.test_quant_text_linkage import _fail_quant_role
from tests.validator.tournament.test_quant_text_linkage import _round_task_without_seed
from tests.validator.tournament.test_quant_text_linkage import _source
from tests.validator.tournament.test_seed_tasks import _instruct
from tests.validator.tournament.test_seed_tasks import env  # noqa: F401  (fixture)
from validator.tasks import quant_shapes
from validator.tasks.models import QuantFreeformRawTask
from validator.tasks.synthetics import scheduler
from validator.tournament import orchestrator
from validator.tournament import quant_general
from validator.tournament import seed_tasks
from validator.tournament import task_creator
from validator.tournament.models import QUANT_SLOT_SPECS
from validator.tournament.models import QuantSourceSlot
from validator.tournament.models import SeedRole
from validator.tournament.quant_kind_draw import quant_slot_draw


UNFIT = "org/unfit-text-model"


class OwnBaseWorld(QuantWorld):
    """QuantWorld with a hub that rejects UNFIT for every kind (and, for the own-base draw, the models in `rejected`)."""

    def __init__(self, env, monkeypatch) -> None:  # noqa: F811
        super().__init__(env, monkeypatch)
        self.unfit = {UNFIT}
        self.rejected: set[str] = set()
        self.fit_checks: list[tuple[str, object]] = []
        monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", self._fit)
        monkeypatch.setattr(quant_general, "filter_quant_compatible", self._compatible)
        monkeypatch.setattr(quant_general, "KIND_MODEL_FILTERS", {})
        monkeypatch.setattr(quant_general, "filter_has_chat_template", self._passthrough)

    async def _fit(self, model_id, kind, token=None):
        self.fit_checks.append((model_id, kind))
        return "model_type 'custom' is not supported" if model_id in self.unfit else None

    async def _compatible(self, models, token=None, kind=None):
        async for model_id in models:
            if model_id not in self.rejected:
                yield model_id

    async def _passthrough(self, models, token=None):
        async for model_id in models:
            yield model_id

    def make_unfit(self, role: SeedRole) -> None:
        """The role's text task is on a model no compression kind can use."""
        self.text_task(role).model_id = UNFIT

    def expected_base(self, slot: QuantSourceSlot) -> str:
        """The slot's own base: its first seeded candidate, which this test rejects so the draw must skip it."""
        first, second = quant_general.own_base_candidates(QUANT_TID, slot)[:2]
        self.rejected.add(first)
        return second


@pytest.fixture
def ow(env, monkeypatch):  # noqa: F811
    return OwnBaseWorld(env, monkeypatch)


def _band(slot: QuantSourceSlot) -> tuple[float, float]:
    return quant_general.t_cst.QUANT_OWN_BASE_MODEL_BANDS_B[QUANT_SLOT_SPECS[slot].text_role]


def _assert_own_base(task, slot: QuantSourceSlot, base: str) -> None:
    low, high = _band(slot)
    assert task.model_id == base and low <= quant_general.t_cst.GENERAL_QUANT_MODELS[base] <= high
    assert task.model_params_count == quant_general.own_base_params(base)


class TestTheDraw:
    def test_candidates_are_the_general_pool_in_the_text_seeds_band(self):
        for slot in QUANT_SLOT_SPECS:
            low, high = _band(slot)
            candidates = quant_general.own_base_candidates(QUANT_TID, slot)
            assert candidates and all(low <= quant_general.t_cst.GENERAL_QUANT_MODELS[m] <= high for m in candidates)
            assert candidates == quant_general.own_base_candidates(QUANT_TID, slot)  # seeded

    async def test_a_fitting_model_draws_nothing(self, ow):
        assert await quant_general.slot_own_base(QUANT_TID, QuantSourceSlot.R1, "org/fits") is None
        assert ow.fit_checks == [("org/fits", quant_slot_draw(QUANT_TID, QuantSourceSlot.R1).kind)]

    async def test_a_slot_on_chat_data_needs_a_chat_template(self, ow, monkeypatch):
        slot = QuantSourceSlot.BOSS_CONTINUOUS_FIXED
        first, second = quant_general.own_base_candidates(QUANT_TID, slot)[:2]

        async def templated(models, token=None):
            async for model_id in models:
                if model_id != first:
                    yield model_id

        monkeypatch.setattr(quant_general, "filter_has_chat_template", templated)
        assert await quant_general.slot_own_base(QUANT_TID, slot, UNFIT) == second


class TestSeedCreation:
    """seed_tasks.draw_compression_task (seed creation, its replacement, and task_creator's _draw_slot_normal_task)."""

    @pytest.mark.parametrize("role", [SeedRole.QUANT_R1, SeedRole.BOSS_CONTINUOUS_FIXED])
    async def test_a_fitting_model_is_kept(self, ow, role):
        slot = seed_tasks.QUANT_SLOT_BY_SEED_ROLE[role]
        text_role = QUANT_SLOT_SPECS[slot].text_role
        task = await seed_tasks.draw_compression_task(role, QUANT_TID, ow.text_rows[text_role], ow.config)
        assert task.model_id == ow.text_task(text_role).model_id

    @pytest.mark.parametrize("role", [SeedRole.QUANT_R1, SeedRole.BOSS_CONTINUOUS_FIXED])
    async def test_a_model_the_kind_cannot_use_is_replaced_and_the_same_slot_gets_the_same_base(self, ow, role):
        slot = seed_tasks.QUANT_SLOT_BY_SEED_ROLE[role]
        text_role = QUANT_SLOT_SPECS[slot].text_role
        ow.make_unfit(text_role)
        base = ow.expected_base(slot)

        first = await seed_tasks.draw_compression_task(role, QUANT_TID, ow.text_rows[text_role], ow.config)
        again = await seed_tasks.draw_compression_task(role, QUANT_TID, ow.text_rows[text_role], ow.config)

        _assert_own_base(first, slot, base)
        assert again.model_id == base
        # Still chained on the text task for its data, and of the slot's drawn kind.
        assert first.upstream_task_id == ow.text_task(text_role).task_id and first.ds == again.ds
        assert first.task_type == quant_slot_draw(QUANT_TID, slot).task_type


class TestRoundTaskWithoutItsSeed:
    """task_creator._create_round_task_without_boss (on quant_sources.slot_text_seed's row)."""

    async def test_a_fitting_model_is_kept(self, ow):
        _fail_quant_role(ow, SeedRole.QUANT_R1)
        task = await _round_task_without_seed(ow, 1)
        assert task.model_id == ow.text_task(SeedRole.TEXT_R1).model_id

    async def test_a_model_the_kind_cannot_use_is_replaced_by_the_slots_base(self, ow):
        ow.make_unfit(SeedRole.TEXT_R1)
        base = ow.expected_base(QuantSourceSlot.R1)
        _fail_quant_role(ow, SeedRole.QUANT_R1)

        task = await _round_task_without_seed(ow, 1)

        _assert_own_base(task, QuantSourceSlot.R1, base)
        assert task.upstream_task_id == ow.text_task(SeedRole.TEXT_R1).task_id
        # The seed this round task stands in for was drawn on the same base.
        seed = await seed_tasks.draw_compression_task(SeedRole.QUANT_R1, QUANT_TID, ow.text_rows[SeedRole.TEXT_R1], ow.config)
        assert seed.model_id == base


class TestRepoint:
    """seed_tasks.repoint_task_onto_seed and task_creator._repoint_chained_dependents re-decide on the new upstream."""

    async def _held_r2(self, ow):
        await ow.create_seeds()
        return ow.quant_task(SeedRole.QUANT_R2), ow.text_task(SeedRole.TEXT_R2)

    def _replacement(self, ow, model_id):
        new_text = _instruct(model_id=model_id, ds="org/ds-new", status=TaskStatus.TRAINING)
        ow.env.tasks[new_text.task_id] = new_text
        return new_text

    async def test_onto_a_fitting_model_the_task_follows_it(self, ow):
        task, old_text = await self._held_r2(ow)
        new_text = self._replacement(ow, "org/fits")
        assert await seed_tasks.repoint_task_onto_seed(task, old_text, new_text, ow.config) is True
        assert task.model_id == "org/fits"

    async def test_onto_a_model_the_kind_cannot_use_the_task_takes_the_slots_base_each_time(self, ow):
        task, old_text = await self._held_r2(ow)
        base = ow.expected_base(QuantSourceSlot.R2)
        new_text = self._replacement(ow, UNFIT)

        assert await seed_tasks.repoint_task_onto_seed(task, old_text, new_text, ow.config) is True
        _assert_own_base(task, QuantSourceSlot.R2, base)
        assert task.upstream_task_id == new_text.task_id and task.ds == new_text.ds  # the data follows the text task
        assert task.hours_to_complete == scheduler.quant_flat_hours(task.task_type, task.model_params_count, boss=True)

        newer = self._replacement(ow, UNFIT)
        assert await seed_tasks.repoint_task_onto_seed(task, new_text, newer, ow.config) is True
        assert task.model_id == base

    @pytest.mark.parametrize("model_id", ["org/fits", UNFIT])
    async def test_the_round_repoint_re_decides_too(self, ow, monkeypatch, model_id):
        task, old_text = await self._held_r2(ow)
        base = ow.expected_base(QuantSourceSlot.R2)
        new_text = self._replacement(ow, model_id)
        task.upstream_task_id = old_text.task_id
        monkeypatch.setattr(
            task_creator, "get_tournament_tasks", lambda round_id, _db: _async([SimpleNamespace(task_id=task.task_id)])
        )
        monkeypatch.setattr(task_creator, "is_chained", lambda t: True)

        await task_creator._repoint_chained_dependents(old_text, new_text, "round_1", ow.config)

        assert task.upstream_task_id == new_text.task_id
        assert task.model_id == (model_id if model_id != UNFIT else base)


async def _async(value):
    return value


class TestRelease:
    """orchestrator._release_on_text_boss_model and a recreated copy (scheduler.recreate_chained_quant_task)."""

    async def test_a_fitting_model_is_released_on_the_boss_output(self, ow):
        task = await ow.create_round_task(1)
        raw = ow.land(SeedRole.TEXT_R1)
        await orchestrator._release_chained_task(task, ow.config)
        assert task.status == TaskStatus.PENDING and task.model_id == raw

    async def test_a_model_the_kind_cannot_use_is_released_on_the_slots_base_with_the_text_data(self, ow):
        ow.make_unfit(SeedRole.TEXT_R1)
        base = ow.expected_base(QuantSourceSlot.R1)
        task = await ow.create_round_task(1)
        ow.land(SeedRole.TEXT_R1)

        await orchestrator._release_chained_task(task, ow.config)

        upstream = ow.text_task(SeedRole.TEXT_R1)
        assert task.status == TaskStatus.PENDING
        _assert_own_base(task, QuantSourceSlot.R1, base)
        assert (task.training_data, task.test_data, task.calibration_data) == (
            upstream.training_data,
            upstream.test_data,
            upstream.calibration_data,
        )
        assert task.hours_to_complete == scheduler.quant_flat_hours(task.task_type, task.model_params_count, boss=True)
        source = _source(ow, QuantSourceSlot.R1)
        assert (source.source_model_repo, source.source_is_fallback) == (base, False)

    async def test_a_model_found_unfit_only_at_release_is_swapped_then(self, ow):
        """Created while the text model fitted (e.g. before its prep changed it): the release checks again."""
        base = ow.expected_base(QuantSourceSlot.R1)
        task = await ow.create_round_task(1)
        assert task.model_id == ow.text_task(SeedRole.TEXT_R1).model_id
        ow.land(SeedRole.TEXT_R1)
        ow.make_unfit(SeedRole.TEXT_R1)

        await orchestrator._release_chained_task(task, ow.config)

        assert task.status == TaskStatus.PENDING and task.model_id == base

    @pytest.mark.parametrize("upstream_calibration", [True, False])
    async def test_a_continuous_task_on_its_own_base_keeps_its_chunk(self, ow, upstream_calibration):
        """The text task's split of the chunk when it held calibration rows out; else, as for the fallback base (never
        trained on the chunk either), fresh urls of the same chunk and a calibration set of its own."""
        ow.make_unfit(SeedRole.TEXT_CONTINUOUS)
        upstream = ow.text_task(SeedRole.TEXT_CONTINUOUS)
        if not upstream_calibration:
            upstream.calibration_data = None
        base = ow.expected_base(QuantSourceSlot.BOSS_CONTINUOUS_FREEFORM)
        await ow.create_seeds()
        task = ow.quant_task(SeedRole.BOSS_CONTINUOUS_FREEFORM)
        ds = task.ds
        ow.land(SeedRole.TEXT_CONTINUOUS)

        await orchestrator._release_chained_task(task, ow.config)

        assert task.status == TaskStatus.PENDING and task.model_id == base and task.ds == ds
        if upstream_calibration:
            assert (task.training_data, task.calibration_data) == (upstream.training_data, upstream.calibration_data)
            assert task.carve_calibration is False
        else:
            assert ow.chunk_fetches == [CHUNK_INDEX] and task.training_data.startswith("https://minio/train-fresh")
            assert task.carve_calibration is True

    async def test_a_recreated_copy_is_released_on_the_same_base(self, ow, monkeypatch):
        ow.make_unfit(SeedRole.TEXT_R1)
        base = ow.expected_base(QuantSourceSlot.R1)
        task = await ow.create_round_task(1)
        ow.land(SeedRole.TEXT_R1)
        await orchestrator._release_chained_task(task, ow.config)
        assert task.model_id == base

        async def add_task(fresh, _db):
            fresh.task_id = uuid4()
            ow.env.tasks[fresh.task_id] = fresh
            return fresh

        monkeypatch.setattr(scheduler, "add_task", add_task)
        copy = await scheduler.recreate_chained_quant_task(ow.config, _as_quant_task(task))
        original = _source(ow, QuantSourceSlot.R1)
        await ow.sources.insert_quant_task_source(
            original.model_copy(update={"quant_task_id": UUID(str(copy.task_id)), "source_model_repo": None}),
            ow.config.psql_db,
            replacing_task_id=original.quant_task_id,
        )
        ow.env.assigned.setdefault(str(copy.task_id), ["5Challenger"])

        await orchestrator._release_chained_task(copy, ow.config)

        assert copy.status == TaskStatus.PENDING and copy.model_id == base
        assert _source(ow, QuantSourceSlot.R1).source_model_repo == base


def _as_quant_task(task):
    """The harness's namespace task as the quant task model recreate_chained_quant_task reads."""
    fresh = scheduler._new_quant_task(
        task.task_type,
        model_id=task.model_id,
        ds=task.ds,
        dataset_type=task.dataset_type,
        hours_to_complete=task.hours_to_complete,
        quant_spec=task.quant_spec,
        upstream_task_id=task.upstream_task_id,
        status=TaskStatus.FAILURE,
        model_params_count=task.model_params_count,
    )
    fresh.task_id = task.task_id
    assert isinstance(fresh, QuantFreeformRawTask) or fresh.quant_spec is not None
    return fresh
