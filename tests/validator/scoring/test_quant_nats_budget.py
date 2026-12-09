"""The freeform penalty in nats per token: scoring, the published target and the unit gate on a tournament's creation date."""

import math
import uuid
from datetime import datetime
from datetime import timezone

import pytest

from core.models.dataset_models import InstructTextDatasetType
from core.models.payload_models import TrainRequestQuant
from core.models.quant_models import QuantCalibrationReference
from core.models.quant_models import QuantCalibrationRequest
from core.models.quant_models import QuantEvalGpu
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantFreeformPenalty
from core.models.quant_models import QuantPenaltyUnit
from core.models.quant_models import QuantTarget
from core.models.task_models import TaskType
from validator.scoring.constants import QUANT_NATS_BUDGET_EFFECTIVE_FROM
from validator.scoring.models import MinerResultsText
from validator.scoring.models import QuantSkuReference
from validator.scoring.quant_ranking import effective_bytes
from validator.scoring.quant_ranking import quant_rank_key
from validator.scoring.quant_ranking import rank_quant_results
from validator.tasks.models import QuantFreeformRawTask
from validator.tasks.models import freeform_penalty_policy
from validator.tasks.models import quant_penalty_unit_for
from validator.tournament import orchestrator


CALIBRATION = QuantCalibrationRequest(
    examples_url="https://minio.example/cal.jsonl",
    eval_set_fingerprint="fp",
    n_examples=3,
    reference=QuantCalibrationReference(model="m", loss=1.0, per_example_losses=[1.0], sku="h100-sxm"),
)
GPU = QuantEvalGpu(name="NVIDIA H100 80GB HBM3", sm_count=132, sku="H100 SXM")
NATS = QuantFreeformPenalty(knee=0.04, curvature=2500.0, cap=0.08, unit=QuantPenaltyUnit.NATS)
RATIO = QuantFreeformPenalty(knee=1.04, curvature=2500.0, cap=1.08)


def _row(hotkey: str, loss: float, reference: float, artifact_bytes: int = 1000) -> MinerResultsText:
    return MinerResultsText(
        hotkey=hotkey,
        test_loss=loss,
        synth_loss=loss,
        is_finetune=True,
        task_type=TaskType.QUANTFREEFORMTASK,
        artifact_bytes=artifact_bytes,
        decoder_bytes=0,
        reference_loss=reference,
        eval_gpu=GPU,
    )


def _task(unit: QuantPenaltyUnit, **overrides) -> QuantFreeformRawTask:
    return QuantFreeformRawTask(
        is_organic=False,
        task_id=uuid.uuid4(),
        status="looking_for_nodes",
        model_id="org/model",
        ds="org/dataset",
        account_id=uuid.uuid4(),
        hours_to_complete=2.0,
        training_data="s3://bucket/train.json",
        created_at=datetime(2026, 12, 14),
        dataset_type=InstructTextDatasetType(field_instruction="i", field_output="o"),
        penalty_unit=unit,
        **overrides,
    )


def _target(task: QuantFreeformRawTask, reference_loss: float) -> QuantTarget:
    reference = QuantSkuReference(
        task_id=task.task_id,
        hotkey="",
        sku="h100-sxm",
        model="org/bf16",
        loss=reference_loss,
        per_example_losses=[reference_loss],
        eval_set_fingerprint="fp",
        eval_gpu=GPU,
    )
    return orchestrator.quant_target_from_reference(task, reference)


class TestPolicy:
    @pytest.mark.parametrize(
        "extra, multiplier", [(0.04, 1.0), (0.05, 1.284), (0.06, 2.718), (0.07, 9.488), (0.08, 54.6)]
    )
    def test_multiplier_table(self, extra, multiplier) -> None:
        assert math.exp(NATS.ln_penalty(extra)) == pytest.approx(multiplier, rel=1e-3)

    def test_just_over_the_cap_is_out(self) -> None:
        assert NATS.ln_penalty(0.08 + 1e-9) is None

    def test_levels_and_absolute_losses(self) -> None:
        assert NATS.level(1.9, 1.8) == pytest.approx(0.1)
        assert RATIO.level(1.9, 2.0) == pytest.approx(0.95)
        assert NATS.cap_loss(1.8) == pytest.approx(1.88) and NATS.knee_loss(1.8) == pytest.approx(1.84)
        assert RATIO.cap_loss(2.0) == 1.08 * 2.0

    def test_zero_budget_is_a_valid_policy(self) -> None:
        zero = QuantFreeformPenalty(knee=0.0, curvature=2500.0, cap=0.05, unit=QuantPenaltyUnit.NATS)
        assert zero.ln_penalty_under_cap(0.01) == pytest.approx(2500.0 * 0.01**2)
        assert zero.ln_penalty_under_cap(-0.3) == 0.0
        assert zero.knee_loss(1.0) == 1.0

    def test_task_policy_reads_the_tasks_own_values(self) -> None:
        task = _task(QuantPenaltyUnit.NATS, bar_cap=0.05, penalty_knee=0.02, penalty_curvature=900.0)
        expected = QuantFreeformPenalty(knee=0.02, curvature=900.0, cap=0.05, unit=QuantPenaltyUnit.NATS)
        assert freeform_penalty_policy(task) == expected

    def test_zero_budget_task(self) -> None:
        task = _task(QuantPenaltyUnit.NATS, bar_cap=0.05, penalty_knee=0.0)
        policy = freeform_penalty_policy(task)
        assert policy.knee == 0.0 and not policy.is_cliff

    def test_nats_cliff_task(self) -> None:
        task = _task(QuantPenaltyUnit.NATS, bar_cap=0.05, penalty_knee=None, penalty_curvature=None)
        assert freeform_penalty_policy(task) == QuantFreeformPenalty.cliff(0.05, unit=QuantPenaltyUnit.NATS)


class TestScoringUnits:
    def test_reference_one_scores_identically_under_both_rules(self) -> None:
        for loss in (0.99, 1.0, 1.04, 1.05, 1.07, 1.08, 1.09):
            row = _row("a", loss, 1.0)
            # Same verdict and the same effective size; only the tie-break level is in the rule's own unit.
            assert quant_rank_key(row, NATS)[0] == quant_rank_key(row, RATIO)[0]
            if loss <= 1.08:
                assert quant_rank_key(row, NATS)[1] == pytest.approx(quant_rank_key(row, RATIO)[1], rel=1e-9)
                assert effective_bytes(row, NATS) == pytest.approx(effective_bytes(row, RATIO), rel=1e-9)

    def test_low_reference_gives_room_a_ratio_rule_would_not(self) -> None:
        # Reference 0.6: +0.03 nats is r = 1.05, past the ratio knee (x1.28) but inside the nats budget.
        row = _row("a", 0.63, 0.6)
        assert effective_bytes(row, NATS) == 1000.0
        assert effective_bytes(row, RATIO) == pytest.approx(1000.0 * math.exp(2500 * (1.05 - 1.04) ** 2))

    def test_high_reference_is_tighter_than_a_ratio_rule(self) -> None:
        # Reference 1.8: +0.07 nats is r = 1.039, free under the ratio rule, x9.5 under the nats rule.
        row = _row("a", 1.87, 1.8)
        assert effective_bytes(row, RATIO) == pytest.approx(1000.0)
        assert effective_bytes(row, NATS) == pytest.approx(1000.0 * 9.488, rel=1e-3)

    def test_over_cap_orders_by_extra_nats_after_every_under_cap_entry(self) -> None:
        reference = 1.8
        rows = [
            _row("out_far", reference + 0.2, reference, artifact_bytes=1),
            _row("in_big", reference + 0.0, reference, artifact_bytes=10**9),
            _row("out_close", reference + 0.09, reference, artifact_bytes=5),
        ]
        assert [r.hotkey for r in rank_quant_results(rows, NATS)] == ["in_big", "out_close", "out_far"]

    def test_cap_is_reference_plus_cap(self) -> None:
        assert quant_rank_key(_row("a", 1.88, 1.8), NATS)[0] == 0.0
        assert quant_rank_key(_row("a", 1.881, 1.8), NATS)[0] == 1.0

    def test_ratio_task_policy_is_unchanged(self) -> None:
        task = _task(QuantPenaltyUnit.RATIO)
        assert freeform_penalty_policy(task) == QuantFreeformPenalty(knee=1.04, curvature=2500.0, cap=1.08)
        assert quant_rank_key(_row("a", 2.1, 2.0), freeform_penalty_policy(task)) == quant_rank_key(_row("a", 2.1, 2.0), RATIO)


class TestDerivedTarget:
    @pytest.mark.parametrize("reference", [0.1, 0.6, 1.0, 1.8, 2.7])
    @pytest.mark.parametrize("budget", [0.0, 0.01, 0.04, 0.05])
    def test_legacy_fields_reproduce_the_nats_penalty(self, reference, budget) -> None:
        task = _task(QuantPenaltyUnit.NATS, bar_cap=0.08, penalty_knee=budget, penalty_curvature=2500.0)
        target = _target(task, reference)
        assert target.penalty_unit == QuantPenaltyUnit.NATS
        assert (target.budget_nats, target.cap_nats, target.penalty_curvature_nats) == (budget, 0.08, 2500.0)
        assert target.knee_loss == pytest.approx(reference + budget, abs=1e-12)
        assert target.cap_loss == pytest.approx(reference + 0.08, abs=1e-12)
        for extra in (-0.1, 0.0, budget, budget + 0.013, 0.08):
            loss = reference + extra
            ratio_form = target.penalty_curvature * max(0.0, loss / reference - target.knee) ** 2
            nats_form = 2500.0 * max(0.0, extra - budget) ** 2
            assert ratio_form == pytest.approx(nats_form, rel=1e-9, abs=1e-12)
        assert target.cap * reference == pytest.approx(target.cap_loss, abs=1e-12)
        assert target.bar_cap * reference == pytest.approx(budget, abs=1e-12)
        assert target.bar == target.knee_loss

    def test_ratio_task_target_is_unchanged_and_states_no_nats(self) -> None:
        target = _target(_task(QuantPenaltyUnit.RATIO), 2.0)
        assert (target.bar_cap, target.knee, target.penalty_curvature, target.cap) == (0.04, 1.04, 2500.0, 1.08)
        assert target.penalty_unit == QuantPenaltyUnit.RATIO
        assert target.budget_nats is None and target.cap_nats is None and target.penalty_curvature_nats is None

    def test_target_penalty_property_is_the_nats_policy(self) -> None:
        target = _target(_task(QuantPenaltyUnit.NATS), 1.5)
        assert target.penalty == NATS

    def test_nats_fields_are_all_or_nothing(self) -> None:
        with pytest.raises(ValueError, match="requires budget_nats"):
            QuantTarget(reference_model="m", reference_loss=1.0, reference_sku="s", penalty_unit=QuantPenaltyUnit.NATS)
        with pytest.raises(ValueError, match="only on a nats target"):
            QuantTarget(reference_model="m", reference_loss=1.0, reference_sku="s", budget_nats=0.04)

    def test_fixed_target_carries_no_penalty_unit(self) -> None:
        with pytest.raises(ValueError, match="must not set"):
            TrainRequestQuant(
                model="m",
                task_id="t",
                hours_to_complete=1.0,
                dataset="d",
                dataset_type=InstructTextDatasetType(field_instruction="i", field_output="o"),
                file_format="s3",
                task_type=TaskType.QUANTFIXEDTASK,
                quant_spec=QuantFormat.W4A16_SYM_G128.spec(),
                calibration=CALIBRATION,
                quant_target=QuantTarget(
                    reference_model="m", reference_loss=1.0, reference_sku="s", penalty_unit=QuantPenaltyUnit.RATIO
                ),
            )


class TestUnitGate:
    def test_before_the_effective_date_is_ratio(self) -> None:
        assert quant_penalty_unit_for(datetime(2026, 12, 13, tzinfo=timezone.utc)) == QuantPenaltyUnit.RATIO
        assert quant_penalty_unit_for(datetime(2026, 12, 13, 23, 59, 59)) == QuantPenaltyUnit.RATIO

    def test_on_and_after_the_effective_date_is_nats(self) -> None:
        assert quant_penalty_unit_for(QUANT_NATS_BUDGET_EFFECTIVE_FROM) == QuantPenaltyUnit.NATS
        assert quant_penalty_unit_for(datetime(2026, 12, 14)) == QuantPenaltyUnit.NATS
        assert quant_penalty_unit_for(datetime(2027, 1, 1, tzinfo=timezone.utc)) == QuantPenaltyUnit.NATS

    def test_a_task_defaults_to_ratio(self) -> None:
        assert QuantFreeformRawTask.model_fields["penalty_unit"].default == QuantPenaltyUnit.RATIO
