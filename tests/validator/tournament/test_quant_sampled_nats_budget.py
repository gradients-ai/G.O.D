"""Each freeform compression task of a nats tournament takes a drawn budget: its rule, the draw and its creation paths."""

import math
import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

from core.models.dataset_models import InstructTextDatasetType
from core.models.quant_models import QuantEvalGpu
from core.models.quant_models import QuantPenaltyUnit
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.scoring.constants import QUANT_NATS_BUDGET_CHOICES
from validator.scoring.models import MinerResultsText
from validator.scoring.quant_ranking import freeform_passed
from validator.scoring.quant_ranking import rank_quant_results
from validator.tasks.models import InstructTextRawTask
from validator.tasks.models import QuantFreeformRawTask
from validator.tasks.models import freeform_penalty_policy
from validator.tasks.models import nats_penalty_for_budget
from validator.tasks.synthetics import scheduler
from validator.tournament.models import QUANT_SLOT_SPECS
from validator.tournament.models import QuantSourceSlot
from validator.tournament.quant_kind_draw import quant_slot_draw
from validator.tournament.quant_nats_budget import slot_nats_budget
from validator.tournament.quant_nats_budget import zero_budget_slot


GPU = QuantEvalGpu(name="NVIDIA H100 80GB HBM3", sm_count=132, sku="H100 SXM")
TOURNAMENT_IDS = [f"tourn_{i:04d}" for i in range(400)]
# A set of free slots as a kind draw might give them (quant_kind_draw passes the slots it made free).
FREE_SLOTS = (QuantSourceSlot.R3, QuantSourceSlot.BOSS_R2_FREEFORM, QuantSourceSlot.BOSS_CONTINUOUS_FREEFORM)


def _nats_task(budget: float) -> QuantFreeformRawTask:
    penalty = nats_penalty_for_budget(budget)
    return QuantFreeformRawTask(
        is_organic=False,
        task_id=uuid.uuid4(),
        status="looking_for_nodes",
        model_id="org/model",
        ds="org/dataset",
        account_id=uuid.uuid4(),
        hours_to_complete=2.0,
        training_data="s3://bucket/train.json",
        created_at=datetime(2026, 12, 21),
        dataset_type=InstructTextDatasetType(field_instruction="i", field_output="o"),
        penalty_unit=QuantPenaltyUnit.NATS,
        penalty_knee=penalty.knee,
        penalty_curvature=penalty.curvature,
        bar_cap=penalty.cap,
    )


def _row(hotkey: str, extra: float, artifact_bytes: int, reference: float = 1.5) -> MinerResultsText:
    return MinerResultsText(
        hotkey=hotkey,
        test_loss=reference + extra,
        synth_loss=reference + extra,
        is_finetune=True,
        task_type=TaskType.QUANTFREEFORMTASK,
        artifact_bytes=artifact_bytes,
        decoder_bytes=0,
        reference_loss=reference,
        eval_gpu=GPU,
    )


class TestRuleForABudget:
    @pytest.mark.parametrize("budget, cap", [(0.0, 0.01), (0.01, 0.02), (0.02, 0.04), (0.03, 0.06), (0.04, 0.08), (0.05, 0.10)])
    def test_out_line_is_twice_the_budget_or_0_01_at_zero(self, budget, cap) -> None:
        assert nats_penalty_for_budget(budget).cap == pytest.approx(cap)

    @pytest.mark.parametrize("budget", QUANT_NATS_BUDGET_CHOICES)
    def test_the_out_line_always_costs_the_same(self, budget) -> None:
        policy = freeform_penalty_policy(_nats_task(budget))
        assert policy.knee == budget
        assert math.exp(policy.ln_penalty(policy.cap)) == pytest.approx(math.exp(4.0), rel=1e-6)
        assert policy.ln_penalty(policy.cap + 1e-9) is None

    def test_the_0_04_budget_is_todays_rule(self) -> None:
        penalty = nats_penalty_for_budget(0.04)
        assert (penalty.knee, penalty.curvature, penalty.cap) == (0.04, 2500.0, 0.08)

    def test_a_negative_budget_is_refused(self) -> None:
        with pytest.raises(ValueError):
            nats_penalty_for_budget(-0.01)


class TestZeroBudgetScoring:
    def test_a_lossless_entry_passes_and_one_over_0_01_is_out(self) -> None:
        policy = freeform_penalty_policy(_nats_task(0.0))
        assert freeform_passed(_row("lossless", 0.0, 1000), policy)
        assert freeform_passed(_row("noise", 0.0005, 1000), policy)
        assert not freeform_passed(_row("lossy", 0.011, 1000), policy)

    def test_a_small_lossy_entry_ranks_after_a_bigger_lossless_one(self) -> None:
        policy = freeform_penalty_policy(_nats_task(0.0))
        ranked = rank_quant_results([_row("small_lossy", 0.011, 500), _row("big_lossless", 0.0, 1000)], policy)
        assert [row.hotkey for row in ranked] == ["big_lossless", "small_lossy"]


class TestDraw:
    @pytest.mark.parametrize("tournament_id", TOURNAMENT_IDS)
    def test_every_tournament_has_a_zero_and_only_listed_budgets(self, tournament_id) -> None:
        budgets = {slot: slot_nats_budget(tournament_id, slot, FREE_SLOTS) for slot in FREE_SLOTS}
        assert budgets[zero_budget_slot(tournament_id, FREE_SLOTS)] == 0.0
        assert set(budgets.values()) <= set(QUANT_NATS_BUDGET_CHOICES)

    def test_the_draw_is_stable(self) -> None:
        first = [slot_nats_budget(tid, slot, FREE_SLOTS) for tid in TOURNAMENT_IDS for slot in FREE_SLOTS]
        again = [slot_nats_budget(tid, slot, FREE_SLOTS) for tid in TOURNAMENT_IDS for slot in FREE_SLOTS]
        assert first == again

    def test_the_zero_moves_between_slots_and_every_budget_is_drawn(self) -> None:
        assert {zero_budget_slot(tid, FREE_SLOTS) for tid in TOURNAMENT_IDS} == set(FREE_SLOTS)
        drawn = {slot_nats_budget(tid, slot, FREE_SLOTS) for tid in TOURNAMENT_IDS for slot in FREE_SLOTS}
        assert drawn == set(QUANT_NATS_BUDGET_CHOICES)

    @pytest.mark.parametrize("slot", [s for s in QuantSourceSlot if s not in FREE_SLOTS])
    def test_a_non_freeform_slot_has_no_budget(self, slot) -> None:
        assert slot_nats_budget("tourn_0001", slot, FREE_SLOTS) is None


def _instruct_task() -> InstructTextRawTask:
    return InstructTextRawTask(
        task_id=uuid.uuid4(),
        model_id="org/boss-instruct-base",
        ds="org/boss-instruct-ds",
        field_system="sys",
        field_instruction="instruction",
        field_input="input",
        field_output="output",
        format="{instruction} {input}",
        no_input_format="{instruction}",
        status=TaskStatus.SUCCESS.value,
        is_organic=False,
        account_id=uuid.uuid4(),
        hours_to_complete=6.0,
        created_at=datetime(2026, 1, 1),
        model_params_count=3_000_000_000,
    )


@pytest.fixture
def scheduler_seams(monkeypatch):
    async def _with_id(task, psql_db):
        task.task_id = uuid.uuid4()
        return task

    monkeypatch.setattr(scheduler, "add_task", AsyncMock(side_effect=_with_id))
    monkeypatch.setattr(scheduler, "get_model_num_params", lambda model_id: 1_500_000_000)


def _tournament_created(monkeypatch, created_at: datetime) -> None:
    monkeypatch.setattr(
        scheduler.tournament_sql, "get_tournament_with_created_at", AsyncMock(return_value=(MagicMock(), created_at))
    )


class TestCreation:
    @pytest.mark.parametrize("budget", QUANT_NATS_BUDGET_CHOICES)
    async def test_a_nats_task_pins_its_budgets_rule_and_a_replacement_keeps_it(
        self, scheduler_seams, monkeypatch, budget
    ) -> None:
        _tournament_created(monkeypatch, datetime(2026, 12, 21))
        task = await scheduler.create_chained_quant_task(
            MagicMock(),
            TaskType.QUANTFREEFORMTASK,
            _instruct_task(),
            quant_format=None,
            tournament_id="tourn",
            nats_budget=budget,
        )
        expected = nats_penalty_for_budget(budget)
        replacement = await scheduler.recreate_chained_quant_task(MagicMock(), task)
        for created in (task, replacement):
            assert created.penalty_unit == QuantPenaltyUnit.NATS
            assert (created.penalty_knee, created.penalty_curvature, created.bar_cap) == (
                expected.knee,
                expected.curvature,
                expected.cap,
            )

    async def test_a_ratio_tournament_ignores_the_budget(self, scheduler_seams, monkeypatch) -> None:
        _tournament_created(monkeypatch, datetime(2026, 12, 7))
        task = await scheduler.create_chained_quant_task(
            MagicMock(),
            TaskType.QUANTFREEFORMTASK,
            _instruct_task(),
            quant_format=None,
            tournament_id="tourn",
            nats_budget=0.0,
        )
        assert task.penalty_unit == QuantPenaltyUnit.RATIO
        assert (task.penalty_knee, task.penalty_curvature, task.bar_cap) == (0.04, 2500.0, 0.08)

    async def test_a_nats_task_without_a_budget_keeps_the_default_rule(self, scheduler_seams, monkeypatch) -> None:
        _tournament_created(monkeypatch, datetime(2026, 12, 21))
        task = await scheduler.create_chained_quant_task(
            MagicMock(), TaskType.QUANTFREEFORMTASK, _instruct_task(), quant_format=None, tournament_id="tourn"
        )
        assert (task.penalty_knee, task.penalty_curvature, task.bar_cap) == (0.04, 2500.0, 0.08)


class TestTournamentPaths:
    async def test_the_round_compression_seed_takes_its_slot_budget(self, monkeypatch) -> None:
        from validator.tournament import seed_tasks

        calls = []

        async def fake_chained(config, task_type, upstream, **kwargs):
            calls.append(kwargs.get("nats_budget"))
            return SimpleNamespace(task_id=uuid.uuid4())

        monkeypatch.setattr(seed_tasks, "create_chained_quant_task", fake_chained)
        upstream = _instruct_task()
        monkeypatch.setattr(seed_tasks.task_sql, "get_task", AsyncMock(return_value=upstream))
        text_seed = SimpleNamespace(task_id=upstream.task_id, role=QUANT_SLOT_SPECS[QuantSourceSlot.R1].text_role)
        role = QUANT_SLOT_SPECS[QuantSourceSlot.R1].quant_seed_role
        await seed_tasks.draw_compression_task(role, "tourn_0021", text_seed, MagicMock())
        # tourn_0021 drew round 1 free with a non-zero budget.
        assert calls == [quant_slot_draw("tourn_0021", QuantSourceSlot.R1).nats_budget] and calls[0]

    async def test_the_continuous_compression_seed_takes_its_slot_budget(self, monkeypatch) -> None:
        from validator.tasks.models import ChatRawTask
        from validator.tournament import seed_tasks

        calls = []

        async def fake_continuous(config, task_type, upstream, **kwargs):
            calls.append(kwargs.get("nats_budget"))
            return SimpleNamespace(task_id=uuid.uuid4())

        monkeypatch.setattr(seed_tasks, "create_chained_continuous_quant_task", fake_continuous)
        upstream = MagicMock(spec=ChatRawTask)
        upstream.task_id = uuid.uuid4()
        upstream.model_id = "org/text-model"
        monkeypatch.setattr(seed_tasks.task_sql, "get_task", AsyncMock(return_value=upstream))
        monkeypatch.setattr(seed_tasks, "get_continuous_sft_task_chunk", AsyncMock(return_value=SimpleNamespace(train_index=3)))
        slot = QuantSourceSlot.BOSS_CONTINUOUS_FREEFORM
        text_seed = SimpleNamespace(task_id=upstream.task_id, role=QUANT_SLOT_SPECS[slot].text_role)
        await seed_tasks.draw_compression_task(QUANT_SLOT_SPECS[slot].quant_seed_role, "tourn_0000", text_seed, MagicMock())
        # tourn_0000 drew this slot free with a non-zero budget.
        assert calls == [quant_slot_draw("tourn_0000", slot).nats_budget] and calls[0]

    async def test_the_round_task_without_its_seed_takes_the_slot_budget(self, monkeypatch) -> None:
        from validator.tournament import task_creator

        calls = []
        created_id = uuid.uuid4()

        async def fake_chained(config, task_type, upstream, **kwargs):
            calls.append(kwargs.get("nats_budget"))
            return SimpleNamespace(task_id=created_id)

        monkeypatch.setattr(task_creator, "create_chained_quant_task", fake_chained)
        monkeypatch.setattr(task_creator.quant_sources, "bind_quant_source_tournament", AsyncMock(return_value=MagicMock()))
        monkeypatch.setattr(task_creator.quant_sources_sql, "get_live_quant_task_source", AsyncMock(return_value=None))
        monkeypatch.setattr(
            task_creator.quant_sources, "slot_text_seed", AsyncMock(return_value=SimpleNamespace(task_id=uuid.uuid4()))
        )
        monkeypatch.setattr(task_creator.task_sql, "get_task", AsyncMock(return_value=_instruct_task()))
        monkeypatch.setattr(task_creator.quant_sources, "new_task_source", MagicMock())
        monkeypatch.setattr(
            task_creator.quant_sources,
            "record_new_quant_task",
            AsyncMock(return_value=SimpleNamespace(quant_task_id=created_id)),
        )
        monkeypatch.setattr(task_creator.tournament_sql, "get_tournament_task_by_task_id", AsyncMock(return_value=MagicMock()))
        round_data = SimpleNamespace(round_id="tourn_0021_round_001", round_number=1)
        await task_creator._create_round_task_without_boss(round_data, "tourn_0021", MagicMock())
        assert calls == [quant_slot_draw("tourn_0021", QuantSourceSlot.R1).nats_budget] and calls[0]


class TestFablePoints:
    def test_known_draws_never_move(self) -> None:
        # Pinned: a change here moves the budget of tasks in running tournaments.
        assert [slot_nats_budget("tourn_a", slot, FREE_SLOTS) for slot in FREE_SLOTS] == [0.0, 0.05, 0.05]
        assert [slot_nats_budget("tourn_b", slot, FREE_SLOTS) for slot in FREE_SLOTS] == [0.02, 0.03, 0.0]

    def test_zero_budget_penalty_inside_the_cap(self) -> None:
        policy = freeform_penalty_policy(_nats_task(0.0))
        assert policy.ln_penalty(0.0) == 0.0
        assert policy.ln_penalty(0.0005) == pytest.approx(0.01)
        assert policy.ln_penalty(0.01) == pytest.approx(4.0)

    def test_zero_budget_target_publishes_a_valid_rule(self) -> None:
        from validator.scoring.models import QuantSkuReference
        from validator.tournament import orchestrator

        task = _nats_task(0.0)
        reference = QuantSkuReference(
            task_id=task.task_id,
            hotkey="",
            sku="h100-sxm",
            model="org/bf16",
            loss=1.5,
            per_example_losses=[1.5],
            eval_set_fingerprint="fp",
            eval_gpu=GPU,
        )
        target = orchestrator.quant_target_from_reference(task, reference)
        assert (target.budget_nats, target.cap_nats) == (0.0, 0.01)
        assert target.knee == 1.0
        assert target.cap_loss == pytest.approx(1.51)

    async def test_a_nats_tournament_from_before_the_draw_keeps_the_default_rule(self, scheduler_seams, monkeypatch) -> None:
        _tournament_created(monkeypatch, datetime(2026, 12, 14, 12))
        task = await scheduler.create_chained_quant_task(
            MagicMock(),
            TaskType.QUANTFREEFORMTASK,
            _instruct_task(),
            quant_format=None,
            tournament_id="tourn",
            nats_budget=0.0,
        )
        assert task.penalty_unit == QuantPenaltyUnit.NATS
        assert (task.penalty_knee, task.penalty_curvature, task.bar_cap) == (0.04, 2500.0, 0.08)
