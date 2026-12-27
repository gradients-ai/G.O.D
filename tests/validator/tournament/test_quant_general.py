"""General compression tasks: the slots of a quant tournament that compress a public base model on general web text.

Round 2 and the boss round's round-2 slot have no text seed: their task is created
PENDING on a model of the slot's size band, with a source row of kind `general`. The kind, format and nats budget still come
from the kind draw. A replacement keeps the model and the kind and takes the next attempt of the corpus draw.
"""

import math
from datetime import datetime
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID
from uuid import uuid4

import pytest

import validator.db.constants as db_cst
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantKind
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from tests.validator.tournament.test_quant_text_linkage import QUANT_TID
from tests.validator.tournament.test_quant_text_linkage import QuantWorld
from tests.validator.tournament.test_seed_tasks import env  # noqa: F401  (fixture)
from validator.endpoints import tournament_analytics
from validator.tasks import general_corpus
from validator.tasks.models import QuantFixedRawTask
from validator.tasks.models import QuantFreeformRawTask
from validator.tasks.synthetics import scheduler
from validator.tournament import constants as t_cst
from validator.tournament import quant_general
from validator.tournament import quant_kind_draw
from validator.tournament import seed_tasks
from validator.tournament import task_creator
from validator.tournament.models import QUANT_SLOT_BY_SEED_ROLE
from validator.tournament.models import QUANT_SLOT_SPECS
from validator.tournament.models import Group
from validator.tournament.models import GroupRound
from validator.tournament.models import QuantSourceKind
from validator.tournament.models import QuantSourceSlot
from validator.tournament.models import SeedRole
from validator.tournament.models import SeedStatus


GENERAL_ROLES = {SeedRole.QUANT_R2, SeedRole.BOSS_R2_FREEFORM}


def _general_task(task_type, *, model_id, ds, quant_format, boss, nats_budget, model_params_count=0):
    return SimpleNamespace(
        task_id=uuid4(),
        task_type=task_type,
        model_id=model_id,
        ds=ds,
        status=TaskStatus.PENDING,
        upstream_task_id=None,
        quant_spec=quant_format.spec() if quant_format else None,
        quant_format=quant_format,
        nats_budget=nats_budget,
        boss=boss,
        training_data=None,
        test_data=None,
        calibration_data=None,
        hours_to_complete=2.0 if boss else 1.0,
        model_params_count=model_params_count,
        baseline_stats=None,
    )


class GeneralWorld(QuantWorld):
    """QuantWorld with general tasks in their slots."""

    def __init__(self, env, monkeypatch) -> None:  # noqa: F811
        super().__init__(env, monkeypatch)
        self.general: list = []
        self.incompatible: set[str] = set()
        self.no_gguf: set[str] = set()
        self.gguf_checked: list[str] = []
        self.shape_kinds: list = []
        monkeypatch.setattr(quant_general, "create_general_quant_task", self._general)
        monkeypatch.setattr(quant_general, "filter_quant_compatible", self._compatible)
        self.mlx_rejected: set[str] = set()
        monkeypatch.setitem(quant_general.KIND_MODEL_FILTERS, QuantKind.GGUF, self._gguf_supported)
        monkeypatch.setitem(quant_general.KIND_MODEL_FILTERS, QuantKind.MLX, self._mlx_supported)

    async def _general(
        self, config, task_type, *, model_id, ds, quant_format, boss, tournament_id, nats_budget=None, model_params_count=0
    ):
        task = _general_task(
            task_type,
            model_id=model_id,
            ds=ds,
            quant_format=quant_format,
            boss=boss,
            nats_budget=nats_budget,
            model_params_count=model_params_count,
        )
        self.general.append(task)
        self.env.tasks[task.task_id] = task
        return task

    async def _mlx_supported(self, models):
        async for model_id in models:
            if model_id not in self.mlx_rejected:
                yield model_id

    async def _compatible(self, models, kind=None):
        self.shape_kinds.append(kind)
        async for model_id in models:
            if model_id not in self.incompatible:
                yield model_id

    async def _gguf_supported(self, models):
        async for model_id in models:
            self.gguf_checked.append(model_id)
            if model_id not in self.no_gguf:
                yield model_id

    def unbind(self) -> None:
        """No text tournament to take tasks from: nothing bound and none to bind."""
        self.sources.bindings.clear()
        self.tournaments.clear()


@pytest.fixture
def gw(env, monkeypatch):  # noqa: F811
    return GeneralWorld(env, monkeypatch)


def _round(round_number: int) -> GroupRound:
    return GroupRound(
        round_id=f"{QUANT_TID}_round_{round_number:03d}", round_number=round_number, groups=[Group(member_ids=["a", "b"])]
    )


class TestWhichSlotsAreGeneral:
    def test_round_two_and_the_boss_round_two_slot_are_general(self):
        general = {slot for slot in QuantSourceSlot if quant_general.is_general_slot(slot)}

        assert general == {QuantSourceSlot.R2, QuantSourceSlot.BOSS_R2_FREEFORM}

    def test_every_general_slot_draws_a_kind_and_has_a_model_band(self):
        assert set(t_cst.QUANT_GENERAL_SLOTS) <= set(t_cst.QUANT_KIND_DRAW_SLOTS)
        assert set(t_cst.QUANT_GENERAL_MODEL_BANDS_B) == set(t_cst.QUANT_GENERAL_SLOTS)

    async def test_a_slot_that_is_never_general_does_not_read_the_database(self, monkeypatch):
        monkeypatch.setattr(quant_general.sources_sql, "list_quant_task_sources", AsyncMock(side_effect=AssertionError("read")))

        assert await quant_general.tournament_slot_is_general(QUANT_TID, QuantSourceSlot.R1, SimpleNamespace()) is False

    @pytest.mark.parametrize("superseded", [False, True])
    async def test_a_general_slot_that_had_a_text_seed_task_stays_text_seed(self, monkeypatch, superseded):
        row = SimpleNamespace(slot=QuantSourceSlot.R2, source_kind=QuantSourceKind.TEXT_SEED, superseded=superseded)
        monkeypatch.setattr(quant_general.sources_sql, "list_quant_task_sources", AsyncMock(return_value=[row]))
        config = SimpleNamespace(psql_db=None)

        assert await quant_general.tournament_slot_is_general(QUANT_TID, QuantSourceSlot.R2, config) is False
        assert await quant_general.tournament_slot_is_general(QUANT_TID, QuantSourceSlot.BOSS_R2_FREEFORM, config) is True


class TestModels:
    def test_the_list_is_long_enough_that_shipping_weights_for_all_of_it_is_impractical(self):
        assert len(t_cst.GENERAL_QUANT_MODELS) >= 20

    def test_every_model_falls_in_exactly_one_band(self):
        small = set(quant_general.general_model_candidates("t", QuantSourceSlot.R2))
        large = set(quant_general.general_model_candidates("t", QuantSourceSlot.BOSS_R2_FREEFORM))

        assert small and large and not small & large
        assert small | large == set(t_cst.GENERAL_QUANT_MODELS)

    def test_round_two_takes_the_small_band_and_the_boss_round_the_large_one(self):
        sizes = t_cst.GENERAL_QUANT_MODELS
        small = quant_general.general_model_candidates("t", QuantSourceSlot.R2)
        large = quant_general.general_model_candidates("t", QuantSourceSlot.BOSS_R2_FREEFORM)

        assert all(1.5 <= sizes[model_id] < 4.0 for model_id in small)
        assert all(4.0 <= sizes[model_id] <= 8.25 for model_id in large)

    def test_the_order_is_fixed_per_tournament_and_slot_and_differs_between_tournaments(self):
        first = quant_general.general_model_candidates("tourn_a", QuantSourceSlot.R2)

        assert first == quant_general.general_model_candidates("tourn_a", QuantSourceSlot.R2)
        orders = {tuple(quant_general.general_model_candidates(f"tourn_{i}", QuantSourceSlot.R2)) for i in range(20)}
        assert len(orders) > 1

    async def test_a_model_that_fails_the_shape_check_is_skipped_for_the_next_in_order(self, gw):
        first, second = quant_general.general_model_candidates(QUANT_TID, QuantSourceSlot.R2)[:2]
        gw.incompatible.add(first)

        assert await quant_general.draw_general_model(QUANT_TID, QuantSourceSlot.R2) == second

    @staticmethod
    def _r2_draws(monkeypatch, kind: QuantKind) -> None:
        real = quant_kind_draw.quant_slot_draw
        donor = next(f"tourn_{i}" for i in range(2000) if real(f"tourn_{i}", QuantSourceSlot.R2).kind == kind)

        def draw(tournament_id, slot):
            return real(donor if slot == QuantSourceSlot.R2 else tournament_id, slot)

        monkeypatch.setattr(quant_general, "quant_slot_draw", draw)

    async def test_a_gguf_slot_skips_a_model_gguf_cannot_check_for_the_next_in_order(self, gw, monkeypatch):
        self._r2_draws(monkeypatch, QuantKind.GGUF)
        first, second = quant_general.general_model_candidates(QUANT_TID, QuantSourceSlot.R2)[:2]
        gw.no_gguf.add(first)

        assert await quant_general.draw_general_model(QUANT_TID, QuantSourceSlot.R2) == second

    async def test_a_slot_of_another_kind_never_runs_the_gguf_check(self, gw, monkeypatch):
        self._r2_draws(monkeypatch, QuantKind.FIXED)
        first = quant_general.general_model_candidates(QUANT_TID, QuantSourceSlot.R2)[0]
        gw.no_gguf.add(first)

        assert await quant_general.draw_general_model(QUANT_TID, QuantSourceSlot.R2) == first
        assert gw.gguf_checked == []

    async def test_no_model_passing_the_shape_check_is_an_error(self, gw):
        gw.incompatible.update(t_cst.GENERAL_QUANT_MODELS)

        with pytest.raises(ValueError, match="none of the .* passes the quant shape check$"):
            await quant_general.draw_general_model(QUANT_TID, QuantSourceSlot.R2)

    async def test_a_gguf_slot_whose_models_all_fail_the_gguf_check_names_that_check(self, gw, monkeypatch):
        self._r2_draws(monkeypatch, QuantKind.GGUF)
        gw.no_gguf.update(t_cst.GENERAL_QUANT_MODELS)

        with pytest.raises(ValueError, match="passes the gguf check"):
            await quant_general.draw_general_model(QUANT_TID, QuantSourceSlot.R2)

    @pytest.mark.parametrize("kind", list(QuantKind))
    async def test_the_shape_check_is_the_one_of_the_slots_drawn_kind(self, gw, monkeypatch, kind):
        monkeypatch.setattr(quant_general, "quant_slot_draw", lambda tid, slot: SimpleNamespace(kind=kind))

        await quant_general.draw_general_model(QUANT_TID, QuantSourceSlot.R2)

        assert gw.shape_kinds == [kind]

    @pytest.mark.parametrize("kind, skipped", [(QuantKind.MLX, True), (QuantKind.FIXED, False)])
    async def test_a_slot_that_drew_mlx_also_skips_models_mlx_rejects(self, gw, monkeypatch, kind, skipped):
        monkeypatch.setattr(quant_general, "quant_slot_draw", lambda tid, slot: SimpleNamespace(kind=kind))
        first, second = quant_general.general_model_candidates(QUANT_TID, QuantSourceSlot.R2)[:2]
        gw.mlx_rejected.add(first)

        model = await quant_general.draw_general_model(QUANT_TID, QuantSourceSlot.R2)

        assert model == (second if skipped else first)


class TestSeeds:
    async def test_the_two_general_seeds_are_pending_tasks_on_a_base_model_with_no_text_seed(self, gw):
        seeds = await gw.create_seeds()

        assert list(seeds) == list(seed_tasks.SEED_CREATION_ORDER)
        for role in GENERAL_ROLES:
            slot = QUANT_SLOT_BY_SEED_ROLE[role]
            task = gw.env.tasks[seeds[role].task_id]
            assert task.status == TaskStatus.PENDING and task.upstream_task_id is None
            assert task.model_id == quant_general.general_model_candidates(QUANT_TID, slot)[0]
            source = gw.sources.live(QUANT_TID, slot)
            assert source.quant_task_id == task.task_id and source.source_kind == QuantSourceKind.GENERAL
            assert (source.source_tournament_id, source.source_role, source.source_task_id) == (None, None, None)
            assert source.source_model_repo == task.model_id and source.source_is_fallback is False

    async def test_the_other_five_seeds_stay_chained_on_their_text_seed(self, gw):
        seeds = await gw.create_seeds()

        assert len(gw.general) == 2
        for role, seed in seeds.items():
            if role in GENERAL_ROLES:
                continue
            slot = QUANT_SLOT_BY_SEED_ROLE[role]
            task = gw.env.tasks[seed.task_id]
            assert task.upstream_task_id == gw.text_task(QUANT_SLOT_SPECS[slot].text_role).task_id
            assert gw.sources.live(QUANT_TID, slot).source_kind == QuantSourceKind.TEXT_SEED

    async def test_a_general_task_takes_the_kind_format_and_budget_of_the_kind_draw(self, gw):
        seeds = await gw.create_seeds()

        for role in GENERAL_ROLES:
            slot = QUANT_SLOT_BY_SEED_ROLE[role]
            draw = quant_kind_draw.quant_slot_draw(QUANT_TID, slot)
            task = gw.env.tasks[seeds[role].task_id]
            assert (task.task_type, task.quant_format, task.nats_budget) == (draw.task_type, draw.quant_format, draw.nats_budget)

    async def test_the_round_task_takes_the_round_budget_and_the_boss_task_the_boss_budget(self, gw):
        seeds = await gw.create_seeds()

        assert gw.env.tasks[seeds[SeedRole.QUANT_R2].task_id].boss is False
        assert gw.env.tasks[seeds[SeedRole.BOSS_R2_FREEFORM].task_id].boss is True

    async def test_the_ds_label_names_the_corpora_the_tournament_the_slot_and_attempt_one(self, gw):
        seeds = await gw.create_seeds()

        for role in GENERAL_ROLES:
            slot = QUANT_SLOT_BY_SEED_ROLE[role]
            label = general_corpus.parse_general_quant_ds(gw.env.tasks[seeds[role].task_id].ds)
            assert (label.tournament_id, label.slot, label.attempt) == (QUANT_TID, slot.value, 1)
            assert (label.primary, label.secondary) == general_corpus.pick_corpora(QUANT_TID, slot.value)

    async def test_general_seeds_are_created_while_the_tournament_has_no_text_tournament(self, gw):
        gw.unbind()

        seeds = await gw.create_seeds()

        assert set(seeds) == GENERAL_ROLES
        assert {source.slot for source in gw.sources.sources} == set(t_cst.QUANT_GENERAL_SLOTS)

    async def test_a_second_pass_creates_no_second_task(self, gw):
        await gw.create_seeds()
        await gw.create_seeds()

        assert len(gw.general) == 2 and len(gw.sources.sources) == 7

    async def test_a_tournament_running_at_the_deploy_keeps_text_seeds_in_its_general_slots(self, gw, monkeypatch):
        """Its seeds were created on text seeds before general tasks were deployed; a replacement after it stays text seed."""
        real_rule = quant_general.tournament_slot_is_general
        monkeypatch.setattr(quant_general, "tournament_slot_is_general", AsyncMock(return_value=False))
        await gw.create_seeds()
        monkeypatch.setattr(quant_general, "tournament_slot_is_general", real_rule)
        old = gw.quant_seed(SeedRole.QUANT_R2)
        gw.env.tasks[old.task_id].status = TaskStatus.PREP_TASK_FAILURE

        new = await seed_tasks.replace_seed(old, "prep failed", gw.config)

        assert not gw.general and new.task_id != old.task_id
        assert gw.sources.live(QUANT_TID, QuantSourceSlot.R2).source_kind == QuantSourceKind.TEXT_SEED
        assert await quant_general.tournament_slot_is_general(QUANT_TID, QuantSourceSlot.R2, gw.config) is False


class TestReplacement:
    @pytest.mark.parametrize("role", sorted(GENERAL_ROLES, key=lambda role: role.value))
    async def test_a_replaced_general_seed_keeps_its_model_kind_format_and_budget_and_draws_again(self, gw, role):
        await gw.create_seeds()
        slot = QUANT_SLOT_BY_SEED_ROLE[role]
        old = gw.quant_seed(role)
        old_task = gw.env.tasks[old.task_id]
        old_task.status = TaskStatus.PREP_TASK_FAILURE

        new = await seed_tasks.replace_seed(old, "prep failed", gw.config)

        new_task = gw.env.tasks[new.task_id]
        assert new.attempt == 2 and new.task_id != old.task_id
        assert (new_task.model_id, new_task.task_type, new_task.quant_format, new_task.nats_budget) == (
            old_task.model_id,
            old_task.task_type,
            old_task.quant_format,
            old_task.nats_budget,
        )
        old_label = general_corpus.parse_general_quant_ds(old_task.ds)
        assert general_corpus.parse_general_quant_ds(new_task.ds) == old_label.next_attempt()
        live = gw.sources.live(QUANT_TID, slot)
        assert live.quant_task_id == new.task_id and live.source_kind == QuantSourceKind.GENERAL
        assert next(s for s in gw.sources.sources if s.quant_task_id == old.task_id).superseded
        assert [r.status for r in gw.env.store.rows if r.role == role] == [SeedStatus.REPLACED, SeedStatus.TRAINING]

    async def test_a_replacement_keeps_the_model_when_the_hub_cannot_read_it_any_more(self, gw):
        """The slot's model comes from its earlier source row, not from a new draw that a hub error could shift."""
        await gw.create_seeds()
        old = gw.quant_seed(SeedRole.QUANT_R2)
        old_task = gw.env.tasks[old.task_id]
        old_task.status = TaskStatus.PREP_TASK_FAILURE
        gw.incompatible.add(old_task.model_id)

        new = await seed_tasks.replace_seed(old, "prep failed", gw.config)

        assert gw.env.tasks[new.task_id].model_id == old_task.model_id

    async def test_a_general_task_is_created_with_the_listed_size_of_its_model(self, gw):
        await gw.create_seeds()

        for task in gw.general:
            assert task.model_params_count == round(t_cst.GENERAL_QUANT_MODELS[task.model_id] * 1e9) > 0

    async def test_a_round_whose_general_seed_failed_plays_its_own_general_task(self, gw):
        await gw.create_seeds()
        seed = gw.quant_seed(SeedRole.QUANT_R2)
        seed.status = SeedStatus.FAILED
        gw.unbind()  # a general slot needs no text tournament here either

        task = await task_creator._create_round_task_without_boss(_round(2), QUANT_TID, gw.config)

        seed_task = gw.env.tasks[seed.task_id]
        assert task.task_id != seed.task_id and task.upstream_task_id is None and task.boss is False
        assert (task.model_id, task.task_type, task.quant_format) == (
            seed_task.model_id,
            seed_task.task_type,
            seed_task.quant_format,
        )
        assert general_corpus.parse_general_quant_ds(task.ds).attempt == 2
        live = gw.sources.live(QUANT_TID, QuantSourceSlot.R2)
        assert live.quant_task_id == task.task_id and live.source_kind == QuantSourceKind.GENERAL
        assert gw.registrations[-1][0] == task.task_id

    async def test_a_boss_round_slot_whose_general_seed_failed_plays_its_own_general_task(self, gw):
        await gw.create_seeds()
        seed = gw.quant_seed(SeedRole.BOSS_R2_FREEFORM)
        seed.status = SeedStatus.FAILED

        task = await task_creator._create_boss_round_task_without_boss(
            SeedRole.BOSS_R2_FREEFORM, QUANT_TID, f"{QUANT_TID}_round_004", "pair", gw.config
        )

        assert task.task_id != seed.task_id and task.upstream_task_id is None and task.boss is True
        assert task.model_id == gw.env.tasks[seed.task_id].model_id
        assert gw.sources.live(QUANT_TID, QuantSourceSlot.BOSS_R2_FREEFORM).quant_task_id == task.task_id

    async def test_a_registered_general_task_is_replaced_by_the_next_attempt_not_as_a_chained_task(self, monkeypatch):
        ds = general_corpus.GeneralQuantDs(
            primary=general_corpus.GeneralCorpus.FINEWEB,
            secondary=general_corpus.GeneralCorpus.C4,
            tournament_id=QUANT_TID,
            slot="r2",
            attempt=1,
        ).label()
        task = SimpleNamespace(task_id=uuid4(), task_type=TaskType.QUANTFIXEDTASK, ds=ds, upstream_task_id=None)
        recreate = AsyncMock(return_value="fresh")
        monkeypatch.setattr(task_creator, "recreate_general_quant_task", recreate)

        assert await task_creator.create_new_task_of_same_type(task, SimpleNamespace()) == "fresh"
        recreate.assert_awaited_once()


def _label(attempt: int = 1) -> str:
    return general_corpus.GeneralQuantDs(
        primary=general_corpus.GeneralCorpus.FINEWEB_EDU,
        secondary=general_corpus.GeneralCorpus.WIKIPEDIA,
        tournament_id=QUANT_TID,
        slot="r2",
        attempt=attempt,
    ).label()


@pytest.fixture
def saved(monkeypatch):
    """scheduler's task creation with the database, the hub size lookup and the tournament read stubbed out."""

    async def add_task(task, _db):
        task.task_id = uuid4()
        return task

    monkeypatch.setattr(scheduler, "add_task", AsyncMock(side_effect=add_task))
    monkeypatch.setattr(scheduler, "get_model_num_params", lambda model_id: 3_000_000_000)
    created = AsyncMock(return_value=(SimpleNamespace(tournament_id=QUANT_TID), datetime(2027, 1, 11, tzinfo=timezone.utc)))
    monkeypatch.setattr(scheduler.tournament_sql, "get_tournament_with_created_at", created)
    return SimpleNamespace(psql_db=None)


class TestTaskCreation:
    async def test_a_general_fixed_task_is_pending_raw_text_with_no_upstream_and_no_stored_data(self, saved):
        task = await scheduler.create_general_quant_task(
            saved,
            TaskType.QUANTFIXEDTASK,
            model_id="Qwen/Qwen2.5-3B",
            ds=_label(),
            quant_format=QuantFormat.W2A16_ASYM_G64,
            boss=False,
            tournament_id=QUANT_TID,
        )

        assert isinstance(task, QuantFixedRawTask)
        assert task.status == TaskStatus.PENDING and task.upstream_task_id is None
        assert (task.model_id, task.ds) == ("Qwen/Qwen2.5-3B", _label())
        assert task.quant_spec == QuantFormat.W2A16_ASYM_G64.spec()
        assert task.dataset_type == general_corpus.GENERAL_DATASET_TYPE and task.dataset_type.field_output is None
        assert (task.training_data, task.test_data, task.calibration_data) == (None, None, None)
        assert task.augmentation_config is None and task.yarn_factor is None

    async def test_a_general_freeform_task_takes_the_budget_of_the_draw_in_nats(self, saved):
        budgeted = await scheduler.create_general_quant_task(
            saved,
            TaskType.QUANTFREEFORMTASK,
            model_id="Qwen/Qwen2.5-7B",
            ds=_label(),
            quant_format=None,
            boss=True,
            tournament_id=QUANT_TID,
            nats_budget=0.02,
        )
        chained_fields = await scheduler._freeform_penalty_fields(saved, TaskType.QUANTFREEFORMTASK, QUANT_TID, 0.02)

        assert isinstance(budgeted, QuantFreeformRawTask)
        assert budgeted.penalty_unit == chained_fields["penalty_unit"]
        assert (budgeted.penalty_knee, budgeted.penalty_curvature, budgeted.bar_cap) == (
            chained_fields["penalty_knee"],
            chained_fields["penalty_curvature"],
            chained_fields["bar_cap"],
        )

    async def test_the_recreated_task_is_the_same_task_on_the_next_attempt(self, saved):
        original = await scheduler.create_general_quant_task(
            saved,
            TaskType.QUANTFREEFORMTASK,
            model_id="Qwen/Qwen2.5-7B",
            ds=_label(1),
            quant_format=None,
            boss=True,
            tournament_id=QUANT_TID,
            nats_budget=0.03,
        )
        original.training_data, original.test_data, original.calibration_data = "s3://train", "s3://test", "s3://cal"
        original.model_params_count = 7_600_000_000

        fresh = await scheduler.recreate_general_quant_task(saved, original)

        assert fresh.task_id != original.task_id and fresh.ds == _label(2)
        assert fresh.status == TaskStatus.PENDING and fresh.upstream_task_id is None
        assert (fresh.training_data, fresh.test_data, fresh.calibration_data) == (None, None, None)
        for field in ("model_id", "task_type", "hours_to_complete", "penalty_unit", "penalty_knee", "penalty_curvature"):
            assert getattr(fresh, field) == getattr(original, field), field
        assert (fresh.bar_cap, fresh.model_params_count) == (original.bar_cap, original.model_params_count)

    async def test_a_recreated_fixed_task_keeps_its_format(self, saved):
        original = await scheduler.create_general_quant_task(
            saved,
            TaskType.QUANTFIXEDTASK,
            model_id="Qwen/Qwen2.5-3B",
            ds=_label(3),
            quant_format=QuantFormat.W3A16_ASYM_G128,
            boss=False,
            tournament_id=QUANT_TID,
        )

        fresh = await scheduler.recreate_general_quant_task(saved, original)

        assert fresh.quant_spec == original.quant_spec and fresh.ds == _label(4)


class TestAnalytics:
    def _scores(self, *losses):
        return [{db_cst.HOTKEY: f"hk{i}", db_cst.TEST_LOSS: loss} for i, loss in enumerate(losses)]

    def test_a_general_task_reports_its_corpora_and_each_entry_perplexity(self):
        task = SimpleNamespace(task_type=TaskType.QUANTFIXEDTASK, ds=_label())

        fields = tournament_analytics._general_task_fields(task, self._scores(2.0, 2.5))

        assert fields["general_primary_corpus"] == "fineweb-edu" and fields["general_secondary_corpus"] == "wikipedia"
        assert fields["perplexities"] == {"hk0": pytest.approx(math.exp(2.0)), "hk1": pytest.approx(math.exp(2.5))}

    def test_an_entry_without_a_usable_loss_has_no_perplexity(self):
        task = SimpleNamespace(task_type=TaskType.QUANTFREEFORMTASK, ds=_label())

        fields = tournament_analytics._general_task_fields(task, self._scores(None, float("nan"), float("inf"), 900.0, 1.0))

        assert fields["perplexities"] == {"hk4": pytest.approx(math.e)}

    @pytest.mark.parametrize(
        "task",
        [
            None,
            SimpleNamespace(task_type=TaskType.QUANTFIXEDTASK, ds="org/some-dataset"),
            SimpleNamespace(task_type=TaskType.INSTRUCTTEXTTASK, ds=_label()),
        ],
    )
    def test_any_other_task_reports_nothing(self, task):
        assert tournament_analytics._general_task_fields(task, self._scores(2.0)) == {}


def test_the_source_row_of_a_general_task_needs_no_text_seed_and_a_text_seed_row_defaults_to_its_kind():
    task = SimpleNamespace(task_id=uuid4(), model_id="Qwen/Qwen2.5-3B")

    general = quant_general.new_general_task_source(task, QUANT_TID, QuantSourceSlot.R2)

    assert general.quant_task_id == UUID(str(task.task_id)) and general.source_kind == QuantSourceKind.GENERAL
    assert general.source_task_id is None and general.source_model_repo == "Qwen/Qwen2.5-3B"
    assert (
        quant_general.QuantTaskSource(
            quant_task_id=uuid4(),
            quant_tournament_id=QUANT_TID,
            slot=QuantSourceSlot.R1,
            source_tournament_id="text",
            source_role=SeedRole.TEXT_R1,
            source_task_id=uuid4(),
        ).source_kind
        == QuantSourceKind.TEXT_SEED
    )


def test_creation_hours_use_the_listed_size_without_asking_the_hub(monkeypatch):
    from core.models.task_models import TaskType
    from validator.tasks.synthetics import scheduler

    def no_hub(model_id):
        raise AssertionError("the hub was asked")

    monkeypatch.setattr(scheduler, "get_model_num_params", no_hub)
    hours = scheduler._quant_creation_hours(TaskType.QUANTFIXEDTASK, "org/small", False, 3_000_000_000)
    assert hours == scheduler.quant_flat_hours(TaskType.QUANTFIXEDTASK, 3_000_000_000, False)


def test_general_slots_are_never_the_affine_slot():
    """A slot is general or Affine, never both: the Affine pick draws only from slots that are never general."""
    from validator.tournament import constants as t_cst

    assert not set(t_cst.QUANT_GENERAL_SLOTS) & set(t_cst.AFFINE_QUANT_SLOT_CHOICES)


def test_the_general_migration_admits_every_source_kind_after_the_affine_one():
    """After the Affine migration added source_kind, the general one re-adds its named check with every kind."""
    import re
    from pathlib import Path

    migrations = Path(__file__).parents[3] / "validator/db/migrations"
    migration = migrations / "20261227130000_quant_task_sources_general.sql"
    up, down = migration.read_text().split("-- migrate:down")
    flat = " ".join(up.split())
    check = re.search(r"ADD CONSTRAINT quant_task_sources_source_kind_check CHECK \(source_kind IN \((.*?)\)\)", flat)
    assert check and set(re.findall(r"'(\w+)'", check.group(1))) == {kind.value for kind in QuantSourceKind}
    assert "DROP CONSTRAINT IF EXISTS quant_task_sources_source_kind_check" in flat
    assert "NOT VALID" in down
    # A re-apply re-marks the general slots' rows, which the Affine migration marked affine.
    remark = re.search(r"UPDATE quant_task_sources SET source_kind = 'general' WHERE (.*?);", flat)
    assert remark and set(re.findall(r"'(\w+)'", remark.group(1).split("slot IN")[1])) == {
        slot.value for slot in t_cst.QUANT_GENERAL_SLOTS
    }
    names = sorted(p.name for p in migrations.glob("*.sql"))
    assert names.index(migration.name) > names.index("20261226120000_quant_task_sources_affine.sql")
