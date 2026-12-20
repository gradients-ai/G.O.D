"""The Affine compression task: the slot it takes, the model it compresses, its creation as a self-contained boss-round task,
its replacement on the same model, its source row and the migration that allows it."""

import re
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.models.dataset_models import GrpoDatasetType
from core.models.payload_models import TrainRequestQuant
from core.models.quant_models import LAUNCH_QUANT_FORMATS
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from tests.validator.tournament.test_quant_text_linkage import QUANT_TID
from tests.validator.tournament.test_quant_text_linkage import _Conn
from tests.validator.tournament.test_quant_text_linkage import _Db
from tests.validator.tournament.test_quant_text_linkage import _flat
from tests.validator.tournament.test_quant_text_linkage import _ReplaceHarness
from tests.validator.tournament.test_quant_text_linkage import _task_source_row
from tests.validator.tournament.test_quant_text_linkage import qw  # noqa: F401  (fixture)
from tests.validator.tournament.test_seed_tasks import env  # noqa: F401  (fixture)
from validator.db.sql import affine_grpo as affine_grpo_sql
from validator.db.sql import quant_sources as sources_sql
from validator.db.sql import tournament_seeds as seeds_sql
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tasks.datasets.constants import HF_MODEL_INFO_TIMEOUT_SECONDS
from validator.tasks.models import QuantFixedRawTask
from validator.tasks.models import is_affine_quant_task
from validator.tasks.synthetics.scheduler import affine_quant_dataset_type
from validator.tournament import affine_quant
from validator.tournament import affine_tasks
from validator.tournament import constants as t_cst
from validator.tournament import quant_kind_draw
from validator.tournament import seed_tasks
from validator.tournament import task_creator
from validator.tournament.models import BOSS_ROUND_SEED_ROLES
from validator.tournament.models import QUANT_SLOT_BY_SEED_ROLE
from validator.tournament.models import QUANT_SLOT_SPECS
from validator.tournament.models import QuantSourceKind
from validator.tournament.models import QuantSourceSlot
from validator.tournament.models import QuantTaskSource
from validator.tournament.models import SeedRole
from validator.tournament.models import SeedStatus


pytestmark = pytest.mark.usefixtures("affine_slot_on")

MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261226120000_quant_task_sources_affine.sql"
FALLBACK_MIGRATION = MIGRATION.parent / "20261226130000_quant_affine_fallbacks.sql"
AFTER = datetime(2027, 1, 4, 10, 0, tzinfo=timezone.utc)
KING_REPO = t_cst.AFFINE_QUANT_MODEL_REPO
NEWER_KING_REPO = "gradients-io-tournaments/affine-i-9b-text-newer"


# ------------------------------------------------------------------------------------------------------- the slot


class TestSlotPick:
    def test_round_3_is_the_affine_slot_of_every_tournament(self):
        assert t_cst.AFFINE_QUANT_SLOT == QuantSourceSlot.R3
        assert {affine_quant.affine_slot(f"tourn_{i}") for i in range(300)} == {QuantSourceSlot.R3}
        assert QUANT_SLOT_SPECS[QuantSourceSlot.R3].quant_seed_role == SeedRole.QUANT_R3

    def test_no_boss_round_slot_is_the_affine_slot(self):
        boss_slots = {slot for role, slot in QUANT_SLOT_BY_SEED_ROLE.items() if role in BOSS_ROUND_SEED_ROLES}
        assert boss_slots and QuantSourceSlot.R3 not in boss_slots
        assert not boss_slots & {affine_quant.affine_slot(f"tourn_{i}") for i in range(300)}

    def test_the_slot_is_a_created_slot_and_the_kind_draw_is_untouched(self):
        assert t_cst.AFFINE_QUANT_SLOT in set(QUANT_SLOT_BY_SEED_ROLE.values())
        assert len(t_cst.QUANT_KIND_DRAW_SLOTS) == 7 and t_cst.QUANT_KIND_DRAW_SLOTS[2] == QuantSourceSlot.R3
        assert t_cst.QUANT_KIND_DRAW_SLOTS[3] == QuantSourceSlot.BOSS_R2_FREEFORM


# ------------------------------------------------------------------------------------------------------ the model


class _Hub:
    """The hub as affine_quant_model sees it: repo -> commit of a full model (absent: not a full model / not found)."""

    def __init__(self, monkeypatch, repos: dict[str, str]) -> None:
        self.repos = repos
        self.timeouts: list = []

        async def rejection(repo):
            return None if repo in self.repos else f"{repo} is not a full model"

        class _Api:
            def __init__(self, token=None):
                pass

            def model_info(_self, repo, timeout=None):
                self.timeouts.append(timeout)
                return SimpleNamespace(sha=self.repos[repo])

        monkeypatch.setattr(affine_quant, "full_model_rejection", rejection)
        monkeypatch.setattr(affine_quant, "HfApi", _Api)


class TestModel:
    def test_the_model_is_a_pinned_text_only_copy_of_affine_i_9b(self):
        assert t_cst.AFFINE_QUANT_SOURCE_REPO == "affine-sn120/Affine-I-9B"
        assert t_cst.AFFINE_QUANT_SOURCE_REVISION == "0936636dd1b478cb2e2fd3782b942d7a957be07d"
        assert t_cst.AFFINE_QUANT_MODEL_REPO.startswith("gradients-io-tournaments/")
        assert re.fullmatch(r"[0-9a-f]{40}", t_cst.AFFINE_QUANT_MODEL_REVISION)

    async def test_the_copy_is_used_at_its_pinned_commit(self, monkeypatch):
        hub = _Hub(monkeypatch, {KING_REPO: t_cst.AFFINE_QUANT_MODEL_REVISION})
        assert await affine_quant.affine_quant_model() == KING_REPO
        # A stalled hub connection must not hang seed creation.
        assert hub.timeouts == [HF_MODEL_INFO_TIMEOUT_SECONDS]

    async def test_a_copy_that_moved_is_refused(self, monkeypatch):
        _Hub(monkeypatch, {KING_REPO: "c0ffee"})
        with pytest.raises(ValueError, match="not the checked"):
            await affine_quant.affine_quant_model()

    async def test_a_copy_that_is_not_a_full_model_is_refused(self, monkeypatch):
        _Hub(monkeypatch, {})
        with pytest.raises(ValueError, match="not usable"):
            await affine_quant.affine_quant_model()


# -------------------------------------------------------------------------------------------------- creation


def _affine_slot_of(tournament_id: str) -> QuantSourceSlot:
    return affine_quant.affine_slot(tournament_id)


_ROUND_3 = SimpleNamespace(round_id=f"{QUANT_TID}_round_003", round_number=3)


def _role_of(slot: QuantSourceSlot) -> SeedRole:
    return QUANT_SLOT_SPECS[slot].quant_seed_role


class _Affine:
    """The model check and the task creation are faked."""

    def __init__(self, qw, monkeypatch, model_repo: str = KING_REPO) -> None:  # noqa: F811
        self.qw = qw
        self.calls: list = []
        self.built: set = set()  # the tasks whose Affine build was recorded (_store_affine_quant_task does it)
        self.model = model_repo
        monkeypatch.setattr(seed_tasks, "_tournament_created_at", AsyncMock(return_value=AFTER))
        monkeypatch.setattr(affine_quant, "affine_quant_model", AsyncMock(side_effect=lambda: self.model))
        monkeypatch.setattr(seed_tasks, "create_affine_quant_task", self._create)
        self.slot = _affine_slot_of(QUANT_TID)
        self.role = _role_of(self.slot)

    async def _create(self, config, task_type, *, model_id, quant_format, tournament_id, nats_budget, model_params_count):
        task = SimpleNamespace(
            task_id=uuid4(),
            task_type=task_type,
            model_id=model_id,
            ds="affine-grpo:r000303:b10:build7",
            status=TaskStatus.PENDING,
            upstream_task_id=None,
            dataset_type=affine_quant_dataset_type(),
            quant_spec=quant_format.spec() if quant_format else None,
            model_params_count=model_params_count or 9_000_000_000,
            training_start_point=None,
            hours_to_complete=3.0,
        )
        self.calls.append((task_type, model_id, quant_format, tournament_id, nats_budget, model_params_count))
        self.built.add(task.task_id)
        self.qw.env.tasks[task.task_id] = task
        return task


@pytest.fixture
def affine(qw, monkeypatch):  # noqa: F811
    return _Affine(qw, monkeypatch)


class TestCreation:
    async def test_the_affine_slot_is_a_self_contained_pending_task_on_the_model(self, qw, affine):  # noqa: F811
        seeds = await qw.create_seeds()

        task = qw.env.tasks[seeds[affine.role].task_id]
        assert is_affine_quant_task(task) and task.status == TaskStatus.PENDING and task.upstream_task_id is None
        assert task.model_id == KING_REPO
        source = qw.sources.live(QUANT_TID, affine.slot)
        assert source.source_kind == QuantSourceKind.AFFINE and source.source_model_repo == KING_REPO
        assert (source.source_tournament_id, source.source_role, source.source_task_id) == (None, None, None)
        draw = quant_kind_draw.quant_slot_draw(QUANT_TID, affine.slot)
        ((task_type, _, quant_format, tournament_id, nats_budget, _),) = affine.calls
        assert (task_type, quant_format, tournament_id, nats_budget) == (
            draw.task_type,
            draw.quant_format,
            QUANT_TID,
            draw.nats_budget,
        )

    async def test_every_other_slot_is_still_chained_on_its_text_seed(self, qw, affine):  # noqa: F811
        seeds = await qw.create_seeds()

        assert len(seeds) == 7
        for role, seed in seeds.items():
            if role == affine.role:
                continue
            task = qw.env.tasks[seed.task_id]
            assert not is_affine_quant_task(task) and task.status == TaskStatus.AWAITING_UPSTREAM
            assert qw.sources.live(QUANT_TID, QUANT_SLOT_BY_SEED_ROLE[role]).source_kind == QuantSourceKind.TEXT_SEED
        assert not is_affine_quant_task(qw.env.tasks[seeds[SeedRole.BOSS_R2_FREEFORM].task_id])

    async def test_it_does_not_wait_for_a_binding(self, qw, affine):  # noqa: F811
        qw.sources.bindings.clear()
        qw.tournaments[:] = []

        task = await seed_tasks._acquire_compression_task(affine.role, QUANT_TID, 1, None, qw.config)

        assert is_affine_quant_task(task) and qw.sources.live(QUANT_TID, affine.slot).quant_task_id == task.task_id

    async def test_an_affine_task_is_never_released_or_held(self, qw, affine):  # noqa: F811
        seeds = await qw.create_seeds()
        task = qw.env.tasks[seeds[affine.role].task_id]

        held = [t for t in qw.env.tasks.values() if t.status == TaskStatus.AWAITING_UPSTREAM]

        assert task not in held and task.upstream_task_id is None


class TestRoundThree:
    async def test_the_round_3_task_is_created_without_a_text_seed_or_a_binding(self, qw, affine):  # noqa: F811
        qw.sources.bindings.clear()
        qw.tournaments[:] = []

        task = await seed_tasks._acquire_compression_task(SeedRole.QUANT_R3, QUANT_TID, 1, None, qw.config)

        assert is_affine_quant_task(task) and task.status == TaskStatus.PENDING and task.upstream_task_id is None
        source = qw.sources.live(QUANT_TID, QuantSourceSlot.R3)
        assert source.source_kind == QuantSourceKind.AFFINE
        assert (source.source_tournament_id, source.source_role, source.source_task_id) == (None, None, None)

    async def test_the_boss_round_slots_wait_on_their_text_seeds_and_round_3_does_not(self, qw, affine):  # noqa: F811
        seeds = await qw.create_seeds()

        held = {role for role, seed in seeds.items() if qw.env.tasks[seed.task_id].status == TaskStatus.AWAITING_UPSTREAM}

        assert SeedRole.QUANT_R3 not in held
        assert held == set(seeds) - {SeedRole.QUANT_R3}

    async def test_the_task_of_round_3_is_marked_as_an_affine_task_and_the_other_rounds_are_not(
        self,
        qw,  # noqa: F811
        affine,
        monkeypatch,
    ):
        async def build(task_id, _db):
            return object() if task_id in affine.built else None

        monkeypatch.setattr(affine_tasks, "get_affine_grpo_task_build", build)
        seeds = await qw.create_seeds()

        marked = {role for role, seed in seeds.items() if await affine_tasks.is_affine_task(seed.task_id, None)}

        assert marked == {SeedRole.QUANT_R3}

    async def test_a_round_3_seed_out_of_replacements_plays_an_affine_task_of_its_own(self, qw, affine):  # noqa: F811
        seeds = await qw.create_seeds()
        for row in qw.env.store.rows:
            if row.task_id == seeds[SeedRole.QUANT_R3].task_id:
                row.status = SeedStatus.FAILED

        task = await task_creator._create_round_task_without_boss(_ROUND_3, QUANT_TID, qw.config)

        assert is_affine_quant_task(task) and task.task_id in qw.registered
        assert qw.sources.live(QUANT_TID, QuantSourceSlot.R3).source_kind == QuantSourceKind.AFFINE

    async def test_a_tournament_created_with_a_boss_round_affine_slot_keeps_that_task(self, qw, affine, monkeypatch):  # noqa: F811
        """Seeds made while the Affine slot was a boss-round slot: that slot is still Affine when its seed is replaced, and
        round 3 (which then holds its normal task) is not made Affine."""
        real_slot = affine_quant.affine_slot
        monkeypatch.setattr(affine_quant, "affine_slot", lambda tournament_id: QuantSourceSlot.BOSS_R3_FIXED)
        seeds = await qw.create_seeds()
        monkeypatch.setattr(affine_quant, "affine_slot", real_slot)
        old = qw.env.tasks[seeds[SeedRole.BOSS_R3_FIXED].task_id]
        assert is_affine_quant_task(old) and not is_affine_quant_task(qw.env.tasks[seeds[SeedRole.QUANT_R3].task_id])
        old.status = TaskStatus.PREP_TASK_FAILURE

        new_seed = await seed_tasks.replace_seed(seeds[SeedRole.BOSS_R3_FIXED], "prep failed", qw.config)

        assert is_affine_quant_task(qw.env.tasks[new_seed.task_id])
        assert qw.sources.live(QUANT_TID, QuantSourceSlot.R3).source_kind == QuantSourceKind.TEXT_SEED


class TestReplacementKeepsTheModel:
    async def test_a_replaced_seed_is_affine_again_on_the_same_model(self, qw, affine):  # noqa: F811
        seeds = await qw.create_seeds()
        old = qw.env.tasks[seeds[affine.role].task_id]
        old.status = TaskStatus.PREP_TASK_FAILURE
        affine.model = NEWER_KING_REPO  # the pinned model changed since

        new_seed = await seed_tasks.replace_seed(seeds[affine.role], "prep failed", qw.config)

        new = qw.env.tasks[new_seed.task_id]
        assert is_affine_quant_task(new) and new.model_id == KING_REPO and new.task_id != old.task_id
        live = qw.sources.live(QUANT_TID, affine.slot)
        assert live.quant_task_id == new.task_id and live.source_kind == QuantSourceKind.AFFINE
        assert next(s for s in qw.sources.sources if s.quant_task_id == old.task_id).superseded

    async def test_a_failed_role_plays_an_affine_task_without_the_boss_on_the_same_model(self, qw, affine):  # noqa: F811
        seeds = await qw.create_seeds()
        old_seed = seeds[affine.role]
        affine.model = NEWER_KING_REPO
        for row in qw.env.store.rows:
            if row.task_id == old_seed.task_id:
                row.status = SeedStatus.FAILED

        task = await task_creator._create_round_task_without_boss(_ROUND_3, QUANT_TID, qw.config)

        assert is_affine_quant_task(task) and task.model_id == KING_REPO and task.task_id in qw.registered
        assert qw.sources.live(QUANT_TID, affine.slot).source_kind == QuantSourceKind.AFFINE

    async def test_round_3_attaches_the_affine_seed_and_the_boss_trains_it_with_the_miners(self, qw, affine):  # noqa: F811
        await qw.create_seeds()

        task = await qw.create_round_task(3)

        seed = qw.quant_seed(SeedRole.QUANT_R3)
        assert task.task_id == seed.task_id and is_affine_quant_task(task)
        assert seed.attached_round_id == f"{QUANT_TID}_round_003"
        assert task.upstream_task_id is None and task.status == TaskStatus.PENDING
        assert qw.registered == [task.task_id]
        assert qw.env.assigned[str(task.task_id)] == [EMISSION_BURN_HOTKEY]

    async def test_the_boss_round_attaches_four_normal_tasks(self, qw, affine):  # noqa: F811
        seeds = await qw.create_seeds()

        tasks = await task_creator._attach_boss_round_seeds(
            {role: seed for role, seed in seeds.items() if role in BOSS_ROUND_SEED_ROLES},
            QUANT_TID,
            f"{QUANT_TID}_round_004",
            f"{QUANT_TID}_round_004_pair_001",
            qw.config,
        )

        assert len(tasks) == 4 and not any(is_affine_quant_task(t) for t in tasks)
        assert all(t.status == TaskStatus.AWAITING_UPSTREAM for t in tasks)

    async def test_a_tournament_task_replacement_recreates_it_and_keeps_the_source_model(
        self,
        qw,  # noqa: F811
        affine,
        monkeypatch,
    ):
        seeds = await qw.create_seeds()
        original = qw.env.tasks[seeds[affine.role].task_id]
        _ReplaceHarness(qw, monkeypatch, original)
        recreated = []

        async def recreate(config, task):
            new = SimpleNamespace(**{**vars(task), "task_id": uuid4(), "status": TaskStatus.PENDING})
            qw.env.tasks[new.task_id] = new
            recreated.append(new)
            return new

        monkeypatch.setattr(task_creator, "create_new_task_of_same_type", _real_same_type)  # the harness fakes it
        monkeypatch.setattr(task_creator, "recreate_affine_quant_task", recreate)

        new_id = await task_creator.replace_tournament_task(
            str(original.task_id), QUANT_TID, f"{QUANT_TID}_round_003", f"{QUANT_TID}_round_003_group_001", None, qw.config
        )

        (new,) = recreated
        assert new_id == new.task_id and new.model_id == KING_REPO
        live = qw.sources.live(QUANT_TID, affine.slot)
        assert live.quant_task_id == new.task_id
        assert live.source_kind == QuantSourceKind.AFFINE and live.source_model_repo == KING_REPO


class _Clock(datetime):
    moment = AFTER

    @classmethod
    def now(cls, tz=None):
        return cls.moment


@pytest.fixture
def unavailable(affine, monkeypatch):
    """The Affine task cannot be created (the content service's build or the model is unavailable)."""
    affine.error = ValueError("Affine model is at commit abc, not the checked one")
    monkeypatch.setattr(affine_quant, "affine_quant_model", AsyncMock(side_effect=lambda: _raise(affine.error)))
    monkeypatch.setattr(_Clock, "moment", AFTER)
    monkeypatch.setattr(seed_tasks, "datetime", _Clock)
    monkeypatch.setattr(seed_tasks, "alert_seed_issue", AsyncMock())
    monkeypatch.setattr(seed_tasks, "_AFFINE_DRAW_FAILURES", {})
    return affine


def _raise(error):
    raise error


def _past_the_fallback(hours_after: float = 0.0) -> None:
    _Clock.moment = AFTER + timedelta(seconds=t_cst.AFFINE_QUANT_FALLBACK_AFTER_SECONDS, hours=hours_after)


def _later(seconds: float) -> None:
    _Clock.moment = _Clock.moment + timedelta(seconds=seconds)


async def _failed_draws(draw, times: int) -> None:
    """Draws that fail and are retried, spread evenly over the failing span the fallback needs."""
    step = t_cst.AFFINE_QUANT_FALLBACK_FAILING_SPAN_SECONDS / max(t_cst.AFFINE_QUANT_FALLBACK_MIN_FAILURES - 1, 1)
    for _ in range(times):
        with pytest.raises(Exception):
            await draw()
        _later(step)


class TestFallbackWhenTheAffineTaskCannotBeCreated:
    async def test_before_the_fallback_time_the_draw_is_retried(self, qw, unavailable):  # noqa: F811
        _Clock.moment = AFTER + timedelta(seconds=t_cst.AFFINE_QUANT_FALLBACK_AFTER_SECONDS - 1)

        with pytest.raises(ValueError, match="commit"):
            await seed_tasks._acquire_compression_task(unavailable.role, QUANT_TID, 1, None, qw.config)

        assert qw.sources.live(QUANT_TID, unavailable.slot) is None
        seed_tasks.alert_seed_issue.assert_not_awaited()

    async def test_one_failed_draw_past_the_fallback_time_is_only_retried(self, qw, unavailable):  # noqa: F811
        _past_the_fallback(hours_after=48)

        with pytest.raises(ValueError, match="commit"):
            await seed_tasks._acquire_compression_task(unavailable.role, QUANT_TID, 1, None, qw.config)

        assert qw.sources.live(QUANT_TID, unavailable.slot) is None
        seed_tasks.alert_seed_issue.assert_not_awaited()

    async def test_failures_must_span_the_window_not_just_add_up(self, qw, unavailable):  # noqa: F811
        _past_the_fallback()
        for _ in range(t_cst.AFFINE_QUANT_FALLBACK_MIN_FAILURES + 2):  # many failures within a minute
            with pytest.raises(ValueError, match="commit"):
                await seed_tasks._acquire_compression_task(unavailable.role, QUANT_TID, 1, None, qw.config)
            _later(10)

        assert qw.sources.live(QUANT_TID, unavailable.slot) is None

    async def test_a_successful_draw_resets_the_count(self, qw, unavailable, monkeypatch):  # noqa: F811
        _past_the_fallback()
        draw = lambda: seed_tasks.draw_affine_or_fall_back(unavailable.role, QUANT_TID, qw.config)  # noqa: E731
        await _failed_draws(draw, t_cst.AFFINE_QUANT_FALLBACK_MIN_FAILURES - 1)
        monkeypatch.setattr(affine_quant, "affine_quant_model", AsyncMock(return_value=KING_REPO))
        assert await draw() is not None
        monkeypatch.setattr(affine_quant, "affine_quant_model", AsyncMock(side_effect=ValueError("down again")))
        _later(t_cst.AFFINE_QUANT_FALLBACK_FAILING_SPAN_SECONDS)

        with pytest.raises(ValueError, match="down again"):
            await draw()

    async def test_past_it_the_slot_takes_its_normal_task_and_alerts(self, qw, unavailable):  # noqa: F811
        _past_the_fallback()
        await _failed_draws(
            lambda: seed_tasks._acquire_compression_task(unavailable.role, QUANT_TID, 1, None, qw.config),
            t_cst.AFFINE_QUANT_FALLBACK_MIN_FAILURES - 1,
        )

        seeds = await qw.create_seeds()

        assert len(seeds) == 7
        task = qw.env.tasks[seeds[unavailable.role].task_id]
        assert not is_affine_quant_task(task) and task.status == TaskStatus.AWAITING_UPSTREAM
        assert qw.sources.live(QUANT_TID, unavailable.slot).source_kind == QuantSourceKind.TEXT_SEED
        (key, message, _), _ = seed_tasks.alert_seed_issue.await_args
        assert key.endswith(":affine_fallback") and "normal compression task" in message

    async def test_a_slot_that_fell_back_stays_normal_when_affine_is_back(self, qw, unavailable, monkeypatch):  # noqa: F811
        _past_the_fallback()
        await _failed_draws(
            lambda: seed_tasks._acquire_compression_task(unavailable.role, QUANT_TID, 1, None, qw.config),
            t_cst.AFFINE_QUANT_FALLBACK_MIN_FAILURES - 1,
        )
        seeds = await qw.create_seeds()
        old = qw.env.tasks[seeds[unavailable.role].task_id]
        monkeypatch.setattr(affine_quant, "affine_quant_model", AsyncMock(return_value=KING_REPO))
        old.status = TaskStatus.PREP_TASK_FAILURE

        new_seed = await seed_tasks.replace_seed(seeds[unavailable.role], "prep failed", qw.config)

        assert not is_affine_quant_task(qw.env.tasks[new_seed.task_id]) and unavailable.calls == []
        assert qw.sources.live(QUANT_TID, unavailable.slot).source_kind == QuantSourceKind.TEXT_SEED

    async def test_a_failed_role_plays_the_normal_task_when_affine_cannot_be_created(
        self,
        qw,  # noqa: F811
        unavailable,
        monkeypatch,
    ):
        monkeypatch.setattr(affine_quant, "affine_quant_model", AsyncMock(return_value=KING_REPO))
        seeds = await qw.create_seeds()  # created before the fallback time: an Affine seed
        old_seed = seeds[unavailable.role]
        assert is_affine_quant_task(qw.env.tasks[old_seed.task_id])
        for row in qw.env.store.rows:
            if row.task_id == old_seed.task_id:
                row.status = SeedStatus.FAILED
        monkeypatch.setattr(seed_tasks, "create_affine_quant_task", AsyncMock(side_effect=ValueError("no build")))
        _past_the_fallback(hours_after=72)
        play = lambda: task_creator._create_round_task_without_boss(_ROUND_3, QUANT_TID, qw.config)  # noqa: E731
        await _failed_draws(play, t_cst.AFFINE_QUANT_FALLBACK_MIN_FAILURES - 1)

        task = await play()

        assert not is_affine_quant_task(task) and task.task_id in qw.registered
        assert qw.sources.live(QUANT_TID, unavailable.slot).source_kind == QuantSourceKind.TEXT_SEED

    async def test_the_fallback_holds_when_its_normal_task_is_discarded_before_its_seed_row(
        self,
        qw,  # noqa: F811
        unavailable,
        monkeypatch,
    ):
        """The normal task of a fallback whose seed row cannot be written is deleted with its source row; the recorded
        fallback still keeps the slot normal, so the retry is the normal task even with Affine back."""
        _past_the_fallback()
        draw = lambda: seed_tasks._acquire_compression_task(unavailable.role, QUANT_TID, 1, None, qw.config)  # noqa: E731
        await _failed_draws(draw, t_cst.AFFINE_QUANT_FALLBACK_MIN_FAILURES - 1)
        real_insert = seeds_sql.insert_seed_task

        async def failing_insert(seed, db):
            if seed.role == unavailable.role:
                raise ConnectionError("db down")
            return await real_insert(seed, db)

        monkeypatch.setattr(seeds_sql, "insert_seed_task", failing_insert)
        seeds = await qw.create_seeds()
        assert unavailable.role not in seeds and qw.sources.live(QUANT_TID, unavailable.slot) is None
        assert not any(row.slot == unavailable.slot for row in qw.sources.sources)
        assert qw.sources.affine_fallbacks == {(QUANT_TID, unavailable.slot): seed_tasks.AFFINE_FALLBACK_DRAW_FAILURES}
        monkeypatch.setattr(seeds_sql, "insert_seed_task", real_insert)
        monkeypatch.setattr(affine_quant, "affine_quant_model", AsyncMock(return_value=KING_REPO))

        seeds = await qw.create_seeds()

        assert not is_affine_quant_task(qw.env.tasks[seeds[unavailable.role].task_id]) and unavailable.calls == []
        assert qw.sources.live(QUANT_TID, unavailable.slot).source_kind == QuantSourceKind.TEXT_SEED


async def _fail_affine_seed_prep(qw, affine, times: int):  # noqa: F811
    """The Affine seed fails prep `times` times; returns the last seed row (None once the role is out of replacements)."""
    seed = (await qw.create_seeds())[affine.role]
    for _ in range(times):
        assert is_affine_quant_task(qw.env.tasks[seed.task_id])
        qw.env.tasks[seed.task_id].status = TaskStatus.PREP_TASK_FAILURE
        seed = await seed_tasks.replace_seed(seed, "prep failed", qw.config)
    return seed


class TestAFailedRoundDrawAlerts:
    async def test_a_failed_affine_draw_for_a_failed_role_alerts_and_raises(self, qw, unavailable, monkeypatch):  # noqa: F811
        monkeypatch.setattr(affine_quant, "affine_quant_model", AsyncMock(return_value=KING_REPO))
        seeds = await qw.create_seeds()
        for row in qw.env.store.rows:
            if row.task_id == seeds[unavailable.role].task_id:
                row.status = SeedStatus.FAILED
        monkeypatch.setattr(seed_tasks, "create_affine_quant_task", AsyncMock(side_effect=ValueError("no build")))

        with pytest.raises(ValueError, match="no build"):
            await task_creator._create_round_task_without_boss(_ROUND_3, QUANT_TID, qw.config)

        (key, message, _), _ = seed_tasks.alert_seed_issue.await_args
        assert key == f"{QUANT_TID}:{unavailable.slot.value}:affine_round_draw"
        assert "no build" in message and "retried every cycle" in message


class TestFallbackWhenAffineTasksKeepFailingPrep:
    async def test_after_the_seeds_attempts_fail_prep_the_round_plays_the_normal_task_without_the_boss(
        self,
        qw,  # noqa: F811
        affine,
        monkeypatch,
    ):
        """With a count equal to the seed's attempts (SEED_MAX_REPLACEMENTS + 1), every attempt failing prep reaches it, so the
        round's task for the failed role (_create_round_task_without_boss) is the slot's normal task, not Affine."""
        alert = AsyncMock()
        monkeypatch.setattr(seed_tasks, "alert_seed_issue", alert)
        monkeypatch.setattr(t_cst, "AFFINE_QUANT_FALLBACK_PREP_FAILURES", t_cst.SEED_MAX_REPLACEMENTS + 1)

        assert await _fail_affine_seed_prep(qw, affine, t_cst.AFFINE_QUANT_FALLBACK_PREP_FAILURES) is None
        task = await task_creator._create_round_task_without_boss(_ROUND_3, QUANT_TID, qw.config)

        assert not is_affine_quant_task(task) and task.task_id in qw.registered
        assert len(affine.calls) == t_cst.AFFINE_QUANT_FALLBACK_PREP_FAILURES
        assert qw.sources.live(QUANT_TID, affine.slot).source_kind == QuantSourceKind.TEXT_SEED
        assert alert.await_args.args[0].endswith(":affine_prep_fallback")
        assert qw.sources.affine_fallbacks == {(QUANT_TID, affine.slot): seed_tasks.AFFINE_FALLBACK_PREP_FAILURES}

    async def test_a_seed_replacement_past_the_count_is_the_normal_task(self, qw, affine, monkeypatch):  # noqa: F811
        """The count is below the seed's attempts, so the seed's last attempt is the normal task and the boss plays it."""
        monkeypatch.setattr(seed_tasks, "alert_seed_issue", AsyncMock())
        count = t_cst.AFFINE_QUANT_FALLBACK_PREP_FAILURES
        assert count < t_cst.SEED_MAX_REPLACEMENTS + 1

        seed = await _fail_affine_seed_prep(qw, affine, count)

        assert not is_affine_quant_task(qw.env.tasks[seed.task_id]) and len(affine.calls) == count
        assert qw.sources.live(QUANT_TID, affine.slot).source_kind == QuantSourceKind.TEXT_SEED

    async def test_a_round_task_replacement_past_the_count_is_the_normal_task(self, qw, affine, monkeypatch):  # noqa: F811
        """replace_tournament_task applies the same count as the seed path: the Affine task that takes the slot past it is
        replaced by the slot's normal task on its text seed, alerted and recorded, never recreated as Affine."""
        alert = AsyncMock()
        monkeypatch.setattr(seed_tasks, "alert_seed_issue", alert)
        seed = await _fail_affine_seed_prep(qw, affine, t_cst.AFFINE_QUANT_FALLBACK_PREP_FAILURES - 1)
        original = qw.env.tasks[seed.task_id]
        original.status = TaskStatus.PREP_TASK_FAILURE
        _ReplaceHarness(qw, monkeypatch, original)
        monkeypatch.setattr(task_creator, "create_new_task_of_same_type", _real_same_type)  # the harness fakes it
        recreate = AsyncMock()
        monkeypatch.setattr(task_creator, "recreate_affine_quant_task", recreate)

        new_id = await task_creator.replace_tournament_task(
            str(original.task_id), QUANT_TID, f"{QUANT_TID}_round_003", f"{QUANT_TID}_round_003_group_001", None, qw.config
        )

        recreate.assert_not_awaited()
        new = qw.env.tasks[new_id]
        assert not is_affine_quant_task(new) and new.status == TaskStatus.AWAITING_UPSTREAM
        live = qw.sources.live(QUANT_TID, affine.slot)
        assert live.quant_task_id == new.task_id and live.source_kind == QuantSourceKind.TEXT_SEED
        assert live.source_role == QUANT_SLOT_SPECS[affine.slot].text_role and live.source_model_repo is None
        assert next(row for row in qw.sources.sources if row.quant_task_id == original.task_id).superseded
        assert alert.await_args.args[0].endswith(":affine_prep_fallback")
        assert qw.sources.affine_fallbacks == {(QUANT_TID, affine.slot): seed_tasks.AFFINE_FALLBACK_PREP_FAILURES}

    async def test_fewer_prep_failures_keep_the_affine_task(self, qw, affine, monkeypatch):  # noqa: F811
        monkeypatch.setattr(seed_tasks, "alert_seed_issue", AsyncMock())

        seed = await _fail_affine_seed_prep(qw, affine, t_cst.AFFINE_QUANT_FALLBACK_PREP_FAILURES - 1)

        assert t_cst.AFFINE_QUANT_FALLBACK_PREP_FAILURES < t_cst.SEED_MAX_REPLACEMENTS + 1
        assert is_affine_quant_task(qw.env.tasks[seed.task_id]) and qw.sources.affine_fallbacks == {}
        seed_tasks.alert_seed_issue.assert_not_awaited()


async def _seeds_from_before_the_deploy(qw, monkeypatch) -> dict:  # noqa: F811
    """Seeds created by a validator without the Affine task: the tournament's Affine slot holds its normal task."""
    real = seed_tasks.affine_slot_in_play
    monkeypatch.setattr(seed_tasks, "affine_slot_in_play", lambda slot, tournament_id, live: False)
    seeds = await qw.create_seeds()
    monkeypatch.setattr(seed_tasks, "affine_slot_in_play", real)
    return seeds


class TestASlotFromBeforeTheDeployStaysNormal:
    async def test_its_replacement_is_its_normal_task(self, qw, affine, monkeypatch):  # noqa: F811
        seeds = await _seeds_from_before_the_deploy(qw, monkeypatch)
        old = qw.env.tasks[seeds[affine.role].task_id]
        assert not is_affine_quant_task(old)
        old.status = TaskStatus.PREP_TASK_FAILURE

        new_seed = await seed_tasks.replace_seed(seeds[affine.role], "prep failed", qw.config)

        assert not is_affine_quant_task(qw.env.tasks[new_seed.task_id]) and affine.calls == []
        assert qw.sources.live(QUANT_TID, affine.slot).source_kind == QuantSourceKind.TEXT_SEED

    async def test_its_retry_is_its_normal_task(self, qw, affine, monkeypatch):  # noqa: F811
        await _seeds_from_before_the_deploy(qw, monkeypatch)
        old = qw.quant_seed(affine.role)
        qw.env.tasks[old.task_id].status = TaskStatus.PREP_TASK_FAILURE
        old.status = SeedStatus.REPLACED  # retired with no live attempt; its source row still holds the slot

        monkeypatch.setattr(seed_tasks.tournament_sql, "get_tournament_rounds", AsyncMock(return_value=[]))
        await seed_tasks._retry_missing_boss_round_seeds(QUANT_TID, qw.config)

        new = qw.quant_seed(affine.role)
        assert new.attempt == old.attempt + 1 and not is_affine_quant_task(qw.env.tasks[new.task_id])
        assert affine.calls == [] and qw.sources.live(QUANT_TID, affine.slot).source_kind == QuantSourceKind.TEXT_SEED

    async def test_a_failed_role_plays_its_normal_task_without_the_boss(self, qw, affine, monkeypatch):  # noqa: F811
        seeds = await _seeds_from_before_the_deploy(qw, monkeypatch)
        for row in qw.env.store.rows:
            if row.task_id == seeds[affine.role].task_id:
                row.status = SeedStatus.FAILED

        task = await task_creator._create_round_task_without_boss(_ROUND_3, QUANT_TID, qw.config)

        assert not is_affine_quant_task(task) and task.task_id in qw.registered and affine.calls == []
        assert qw.sources.live(QUANT_TID, affine.slot).source_kind == QuantSourceKind.TEXT_SEED

    async def test_it_stays_normal_when_a_failed_replacement_left_it_no_live_source_row(self, qw, affine, monkeypatch):  # noqa: F811
        """A replacement whose seed insert failed deletes its task and source row, leaving only the superseded text-seed
        row: the slot held its normal task, so the retry is its normal task, not an Affine one."""
        await _seeds_from_before_the_deploy(qw, monkeypatch)
        old = qw.quant_seed(affine.role)
        qw.env.tasks[old.task_id].status = TaskStatus.PREP_TASK_FAILURE
        old.status = SeedStatus.REPLACED
        qw.sources.live(QUANT_TID, affine.slot).superseded = True
        assert qw.sources.live(QUANT_TID, affine.slot) is None

        monkeypatch.setattr(seed_tasks.tournament_sql, "get_tournament_rounds", AsyncMock(return_value=[]))
        await seed_tasks._retry_missing_boss_round_seeds(QUANT_TID, qw.config)

        new = qw.quant_seed(affine.role)
        assert new.attempt == old.attempt + 1 and not is_affine_quant_task(qw.env.tasks[new.task_id])
        assert affine.calls == [] and qw.sources.live(QUANT_TID, affine.slot).source_kind == QuantSourceKind.TEXT_SEED


class TestTheAgeLookupDoesNotHideTheDrawError:
    async def test_the_draw_error_is_raised(self, qw, unavailable, monkeypatch):  # noqa: F811
        monkeypatch.setattr(seed_tasks, "_tournament_created_at", AsyncMock(side_effect=ValueError("Tournament not found")))

        with pytest.raises(ValueError, match="commit"):
            await seed_tasks.draw_affine_or_fall_back(unavailable.role, QUANT_TID, qw.config)


_real_same_type = task_creator.create_new_task_of_same_type


class TestSameType:
    async def test_an_affine_task_is_recreated_as_affine_not_refused_as_unchained(self, monkeypatch):
        task = SimpleNamespace(
            task_id=uuid4(), task_type=TaskType.QUANTFIXEDTASK, dataset_type=affine_quant_dataset_type(), upstream_task_id=None
        )
        recreate = AsyncMock(return_value="fresh")
        monkeypatch.setattr(task_creator, "recreate_affine_quant_task", recreate)

        assert await _real_same_type(task, SimpleNamespace()) == "fresh"
        recreate.assert_awaited_once()


# -------------------------------------------------------------------------------------------- source row and SQL


class TestSourceRow:
    async def test_an_affine_source_is_inserted_with_its_kind_and_no_text_seed(self):
        source = QuantTaskSource(
            quant_task_id=uuid4(),
            quant_tournament_id=QUANT_TID,
            slot=QuantSourceSlot.BOSS_R3_FIXED,
            source_kind=QuantSourceKind.AFFINE,
            source_model_repo=KING_REPO,
        )
        row = _task_source_row(
            quant_task_id=source.quant_task_id,
            slot="boss_r3_fixed",
            source_kind="affine",
            source_tournament_id=None,
            source_role=None,
            source_task_id=None,
            source_model_repo=KING_REPO,
        )
        conn = _Conn(fetchrow=[row])

        result = await sources_sql.insert_quant_task_source(source, _Db(conn))

        ((_, insert, args),) = conn.calls
        assert "source_kind" in _flat(insert) and "$10" in insert
        assert args[3:6] == (None, None, None) and args[6] == KING_REPO and args[9] == "affine"
        assert result.source.source_kind == QuantSourceKind.AFFINE and result.source.source_role is None

    async def test_every_read_selects_the_kind(self):
        conn = _Conn(fetchrow=[_task_source_row(source_kind="text_seed")])

        row = await sources_sql.get_quant_task_source(uuid4(), _Db(conn))

        assert "source_kind" in conn.calls[0][1] and row.source_kind == QuantSourceKind.TEXT_SEED

    def test_a_row_without_a_kind_is_a_text_seed_row(self):
        row = QuantTaskSource(**{k: v for k, v in _task_source_row().items()})
        assert row.source_kind == QuantSourceKind.TEXT_SEED

    async def test_only_affine_grpo_tasks_count_against_a_builds_prep_failures(self):
        conn = _Conn(fetchval=[1])

        assert await affine_grpo_sql.count_affine_grpo_build_prep_failures(7, 3, _Db(conn)) == 1

        ((_, query, args),) = conn.calls
        assert "t.task_type = $3" in query and "make_interval(days => $4)" in query
        assert args == (7, TaskStatus.PREP_TASK_FAILURE.value, TaskType.GRPOTASK.value, 3)


class TestMigration:
    def setup_method(self):
        self.up, self.down = MIGRATION.read_text().split("-- migrate:down")
        self.flat = _flat(self.up)

    def test_the_kind_column_and_its_named_check(self):
        assert "ADD COLUMN IF NOT EXISTS source_kind TEXT NOT NULL DEFAULT 'text_seed'" in self.flat
        check = re.search(r"ADD CONSTRAINT quant_task_sources_source_kind_check CHECK \(source_kind IN \((.*?)\)\)", self.flat)
        # general is admitted by the later 20261221120000_quant_task_sources_general.sql.
        assert check and set(re.findall(r"'(\w+)'", check.group(1))) == {"text_seed", "affine"}

    def test_the_text_seed_columns_are_nullable_but_required_for_text_seed_rows(self):
        for column in ("source_tournament_id", "source_role", "source_task_id"):
            assert f"ALTER COLUMN {column} DROP NOT NULL" in self.flat
        assert "ADD CONSTRAINT quant_task_sources_text_seed_has_source CHECK" in self.flat
        assert "source_task_id IS NOT NULL" in self.flat

    def test_down_drops_the_constraints_and_the_column(self):
        flat = _flat(self.down)
        assert "DROP CONSTRAINT IF EXISTS quant_task_sources_text_seed_has_source" in flat
        assert "DROP CONSTRAINT IF EXISTS quant_task_sources_source_kind_check" in flat
        assert "DROP COLUMN IF EXISTS source_kind" in flat

    def test_the_general_migrations_run_after_them(self):
        names = sorted(p.name for p in MIGRATION.parent.glob("*.sql"))
        assert names.index(FALLBACK_MIGRATION.name) == names.index(MIGRATION.name) + 1
        for general in ("20261227120000_quant_general_draws.sql", "20261227130000_quant_task_sources_general.sql"):
            assert names.index(general) > names.index(FALLBACK_MIGRATION.name)

    def test_the_fallbacks_table_has_one_row_per_tournament_and_slot(self):
        up, down = FALLBACK_MIGRATION.read_text().split("-- migrate:down")
        flat = _flat(up)
        assert "CREATE TABLE IF NOT EXISTS quant_affine_fallbacks" in flat
        assert "PRIMARY KEY (quant_tournament_id, slot)" in flat
        check = re.search(r"reason TEXT NOT NULL CHECK \(reason IN \((.*?)\)\)", flat)
        assert check and set(re.findall(r"'(\w+)'", check.group(1))) == {
            seed_tasks.AFFINE_FALLBACK_PREP_FAILURES,
            seed_tasks.AFFINE_FALLBACK_DRAW_FAILURES,
        }
        assert "DROP TABLE IF EXISTS quant_affine_fallbacks" in _flat(down)


class TestFallbackRecord:
    async def test_a_fallback_is_inserted_once_per_tournament_and_slot(self):
        conn = _Conn()

        await sources_sql.record_affine_fallback(QUANT_TID, QuantSourceSlot.BOSS_R3_FIXED, "prep_failures", _Db(conn))

        ((kind, query, args),) = conn.calls
        assert kind == "execute" and "INSERT INTO quant_affine_fallbacks" in _flat(query)
        assert "ON CONFLICT (quant_tournament_id, slot) DO NOTHING" in _flat(query)
        assert args == (QUANT_TID, "boss_r3_fixed", "prep_failures")

    @pytest.mark.parametrize("found, fell_back", [(1, True), (None, False)])
    async def test_a_slot_fell_back_when_it_has_a_row(self, found, fell_back):
        conn = _Conn(fetchval=[found])

        assert await sources_sql.affine_slot_fell_back(QUANT_TID, QuantSourceSlot.BOSS_R3_FIXED, _Db(conn)) is fell_back
        assert conn.calls[0][2] == (QUANT_TID, "boss_r3_fixed")


# --------------------------------------------------------------------------------------------- the interface


class TestInterface:
    def test_a_quant_task_with_grpo_columns_is_affine_and_round_trips(self):
        task = QuantFixedRawTask(
            task_id=uuid4(),
            is_organic=False,
            status=TaskStatus.PENDING,
            model_id=KING_REPO,
            ds="affine-grpo:x",
            account_id=uuid4(),
            hours_to_complete=3.0,
            created_at=datetime(2027, 1, 4),
            dataset_type=affine_quant_dataset_type(),
            quant_spec=LAUNCH_QUANT_FORMATS[0].spec(),
        )

        assert is_affine_quant_task(task)
        again = QuantFixedRawTask.model_validate(task.model_dump())
        assert isinstance(again.dataset_type, GrpoDatasetType) and is_affine_quant_task(again)
        assert again.dataset_type.system_prompt and again.dataset_type.reward_functions

    def test_other_tasks_are_not_affine(self):
        assert not is_affine_quant_task(SimpleNamespace(task_type=TaskType.GRPOTASK, dataset_type=affine_quant_dataset_type()))
        assert not is_affine_quant_task(SimpleNamespace(task_type=TaskType.QUANTFIXEDTASK, dataset_type=None))

    def test_the_train_request_carries_grpo_columns(self):
        field = TrainRequestQuant.model_fields["dataset_type"]
        assert GrpoDatasetType in field.annotation.__args__
