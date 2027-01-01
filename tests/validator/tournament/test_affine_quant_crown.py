"""Affine compression tasks in the tournament: the boss crown on stored 1 - pass rate values, the bf16 king's reference
(cached under every entry SKU, no calibration reference) and training readiness."""

import asyncio
import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from core.models.dataset_models import GrpoDatasetType
from core.models.dataset_models import InstructTextDatasetType
from core.models.quant_models import QuantEvalGpu
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantPenaltyUnit
from core.models.quant_models import QuantReferenceScore
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.db.sql.submissions_and_scoring import StoredLosses
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.models import MinerResultsText
from validator.scoring.models import QuantSkuReference
from validator.tasks.models import QuantFixedRawTask
from validator.tasks.models import QuantFreeformRawTask
from validator.tasks.models import nats_penalty_for_budget
from validator.tasks.rewards.math_answer import math_answer_reward_function
from validator.tournament import orchestrator
from validator.tournament import quant_reference_prepass as prepass
from validator.tournament.crown import HeadToHeadOutcome
from validator.tournament.quant_reference import reference_skus
from validator.tournament.round_results import quant_task_head_to_head
from validator.tournament.task_reads import TaskReads
from validator.tournament.thresholds import sku_aligned_losses


SXM = QuantEvalGpu(name="NVIDIA H100 80GB HBM3", sm_count=132, sku="H100 SXM")
PCIE = QuantEvalGpu(name="NVIDIA H100 PCIe", sm_count=114, sku="H100 PCIe")
A100 = QuantEvalGpu(name="NVIDIA A100-SXM4-80GB", sm_count=108, sku="A100 SXM")
AFFINE_TYPE = GrpoDatasetType(field_prompt="prompt", extra_column="extra", reward_functions=[math_answer_reward_function(1.0)])
KING = "gradients-io-tournaments/affine-king"
CHALLENGER = "5Challenger"
N_PROMPTS = 200


def _fields(dataset_type=AFFINE_TYPE) -> dict:
    return {
        "task_id": uuid.uuid4(),
        "is_organic": False,
        "status": TaskStatus.TRAINING,
        "model_id": KING,
        "ds": "affine",
        "account_id": uuid.uuid4(),
        "hours_to_complete": 6.0,
        "created_at": datetime(2027, 1, 4),
        "test_data": "https://bucket/test.json",
        "calibration_data": "https://bucket/calibration.json",
        "dataset_type": dataset_type,
    }


def _fixed_task(dataset_type=AFFINE_TYPE) -> QuantFixedRawTask:
    return QuantFixedRawTask(**_fields(dataset_type), quant_spec=QuantFormat.W4A16_SYM_G128.spec())


def _free_task() -> QuantFreeformRawTask:
    penalty = nats_penalty_for_budget(0.03)
    return QuantFreeformRawTask(
        **_fields(),
        penalty_unit=QuantPenaltyUnit.NATS,
        penalty_knee=penalty.knee,
        penalty_curvature=penalty.curvature,
        bar_cap=penalty.cap,
    )


def _per_prompt(pass_rates: list[float]) -> list[float]:
    return [1.0 - rate for rate in pass_rates]


def _vector(rng, mean_pass: float) -> list[float]:
    """Per-prompt 1 - mean of 4 graded samples; prompts the model always solves are 0.0."""
    return _per_prompt([rng.binomial(4, mean_pass) / 4 for _ in range(N_PROMPTS)])


def _king_reference(task, sku: str, vector: list[float]) -> QuantSkuReference:
    return QuantSkuReference(
        task_id=task.task_id,
        sku=sku,
        model=KING,
        loss=float(np.mean(vector)),
        per_example_losses=vector,
        eval_set_fingerprint="fp",
        eval_gpu=SXM,
    )


def _row(hotkey, vector, task_type, gpu, reference_loss, **fields) -> MinerResultsText:
    loss = float(np.mean(vector))
    return MinerResultsText(
        hotkey=hotkey,
        test_loss=loss,
        synth_loss=loss,
        is_finetune=True,
        task_type=task_type,
        reference_loss=reference_loss,
        eval_gpu=gpu,
        **fields,
    )


def _reads(task, boss: MinerResultsText, challenger: MinerResultsText, vectors: dict) -> TaskReads:
    king = _king_reference(task, "H100 SXM", vectors["king"])
    references = {("", sku): king.model_copy(update={"sku": sku}) for sku in reference_skus(task, SXM)}
    return TaskReads(
        results=[boss, challenger],
        statuses={},
        losses={hotkey: StoredLosses(losses=vectors[hotkey], fingerprint="fp") for hotkey in (boss.hotkey, challenger.hotkey)},
        eval_gpus={boss.hotkey: boss.eval_gpu, challenger.hotkey: challenger.eval_gpu},
        references=references,
    )


def _fixed_case(challenger_pass: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    task = _fixed_task()
    vectors = {"king": _vector(rng, 0.7), EMISSION_BURN_HOTKEY: _vector(rng, 0.6)}
    # The challenger answers what the boss answers, and more: a paired improvement prompt by prompt.
    boss_pass = [1.0 - loss for loss in vectors[EMISSION_BURN_HOTKEY]]
    lift = challenger_pass - float(np.mean(boss_pass))
    vectors[CHALLENGER] = _per_prompt([min(1.0, rate + (0.25 if rng.random() < lift * 4 else 0.0)) for rate in boss_pass])
    king_loss = float(np.mean(vectors["king"]))
    boss = _row(EMISSION_BURN_HOTKEY, vectors[EMISSION_BURN_HOTKEY], TaskType.QUANTFIXEDTASK, SXM, king_loss)
    challenger = _row(CHALLENGER, vectors[CHALLENGER], TaskType.QUANTFIXEDTASK, PCIE, king_loss)
    return task, _reads(task, boss, challenger, vectors)


@pytest.mark.asyncio
async def test_a_fixed_challenger_with_a_clearly_higher_pass_rate_on_another_sku_takes_the_task():
    task, reads = _fixed_case(challenger_pass=0.68)

    head_to_head = await quant_task_head_to_head(str(task.task_id), "boss round affine", task, CHALLENGER, None, reads)

    assert head_to_head.outcome == HeadToHeadOutcome.WIN, head_to_head.reason
    assert head_to_head.paired is not None
    # Lower is better: the challenger's normalised 1 - pass rate is under the boss's.
    assert head_to_head.challenger_score < head_to_head.boss_score


@pytest.mark.asyncio
async def test_a_fixed_challenger_no_better_than_the_boss_does_not_take_the_task():
    task, reads = _fixed_case(challenger_pass=0.6)

    head_to_head = await quant_task_head_to_head(str(task.task_id), "boss round affine", task, CHALLENGER, None, reads)

    assert head_to_head.outcome != HeadToHeadOutcome.WIN


@pytest.mark.asyncio
async def test_a_king_that_passes_every_prompt_still_crowns_a_clearly_better_fixed_challenger():
    task = _fixed_task()
    rng = np.random.default_rng(1)
    boss_pass = [rng.binomial(4, 0.8) / 4 for _ in range(N_PROMPTS)]
    challenger_pass = [min(1.0, rate + 0.25) if rng.random() < 0.5 else rate for rate in boss_pass]
    vectors = {"king": [0.0] * N_PROMPTS, EMISSION_BURN_HOTKEY: _per_prompt(boss_pass), CHALLENGER: _per_prompt(challenger_pass)}
    boss = _row(EMISSION_BURN_HOTKEY, vectors[EMISSION_BURN_HOTKEY], TaskType.QUANTFIXEDTASK, SXM, 0.0)
    challenger = _row(CHALLENGER, vectors[CHALLENGER], TaskType.QUANTFIXEDTASK, PCIE, 0.0)

    head_to_head = await quant_task_head_to_head(
        str(task.task_id), "boss round affine", task, CHALLENGER, None, _reads(task, boss, challenger, vectors)
    )

    assert head_to_head.outcome == HeadToHeadOutcome.WIN, head_to_head.reason
    assert np.isfinite(head_to_head.boss_score) and head_to_head.challenger_score < head_to_head.boss_score


@pytest.mark.asyncio
async def test_a_king_that_passes_every_prompt_does_not_crown_an_equal_fixed_challenger():
    task = _fixed_task()
    vector = _per_prompt([0.75] * N_PROMPTS)
    vectors = {"king": [0.0] * N_PROMPTS, EMISSION_BURN_HOTKEY: vector, CHALLENGER: list(vector)}
    boss = _row(EMISSION_BURN_HOTKEY, vector, TaskType.QUANTFIXEDTASK, SXM, 0.0)
    challenger = _row(CHALLENGER, vector, TaskType.QUANTFIXEDTASK, PCIE, 0.0)

    head_to_head = await quant_task_head_to_head(
        str(task.task_id), "boss round affine", task, CHALLENGER, None, _reads(task, boss, challenger, vectors)
    )

    assert head_to_head.outcome != HeadToHeadOutcome.WIN


def _free_row(hotkey, pass_rate, total_bytes, passed_bar, gpu=SXM) -> MinerResultsText:
    loss = 1.0 - pass_rate
    return MinerResultsText(
        hotkey=hotkey,
        test_loss=loss,
        synth_loss=loss,
        is_finetune=True,
        task_type=TaskType.QUANTFREEFORMTASK,
        reference_loss=0.3,
        eval_gpu=gpu,
        artifact_bytes=total_bytes,
        decoder_bytes=0,
        passed_bar=passed_bar,
        freeform_penalty=0.0 if passed_bar else None,
    )


@pytest.mark.parametrize(
    ("challenger_bytes", "challenger_qualifies", "outcome"),
    [
        (950, True, HeadToHeadOutcome.WIN),  # 5% fewer bytes, within the budget
        (990, True, None),  # 1% fewer: under the byte margin
        (500, False, HeadToHeadOutcome.BEYOND),  # far smaller, but below the king by more than the budget
    ],
)
@pytest.mark.asyncio
async def test_a_free_challenger_needs_the_byte_margin_and_must_qualify(challenger_bytes, challenger_qualifies, outcome):
    task = _free_task()
    boss = _free_row(EMISSION_BURN_HOTKEY, 0.69, 1000, True)
    challenger = _free_row(CHALLENGER, 0.68 if challenger_qualifies else 0.5, challenger_bytes, challenger_qualifies, PCIE)
    vectors = {"king": [0.3] * 4, EMISSION_BURN_HOTKEY: [0.31] * 4, CHALLENGER: [0.32] * 4}

    head_to_head = await quant_task_head_to_head(
        str(task.task_id), "boss round affine", task, CHALLENGER, None, _reads(task, boss, challenger, vectors)
    )

    if outcome is None:
        assert head_to_head.outcome != HeadToHeadOutcome.WIN
    else:
        assert head_to_head.outcome == outcome


def test_an_affine_reference_stands_for_every_entry_sku_and_a_text_one_for_its_own():
    assert reference_skus(_fixed_task(), SXM) == ["H100 SXM", "H100 PCIe"]
    assert reference_skus(_fixed_task(), PCIE) == ["H100 PCIe", "H100 SXM"]
    assert reference_skus(_fixed_task(), A100) == ["A100 SXM"]
    text_task = _fixed_task(dataset_type=InstructTextDatasetType(field_instruction="i", field_output="o"))
    assert reference_skus(text_task, SXM) == ["H100 SXM"]


@pytest.mark.asyncio
async def test_one_reference_cached_under_both_skus_leaves_the_vector_unchanged():
    task = _fixed_task()
    king = [0.0, 0.25, 1.0]
    references = {("", sku): _king_reference(task, sku, king) for sku in ("H100 SXM", "H100 PCIe")}
    losses = [0.0, 0.5, 0.75]

    aligned = await sku_aligned_losses(
        TaskType.QUANTFIXEDTASK,
        str(task.task_id),
        "boss",
        "challenger",
        losses,
        None,
        eval_gpus={"boss": SXM, "challenger": PCIE},
        references=references,
    )

    # Aligning by x * ref / ref would drop every prompt the king always solves (reference 0).
    assert aligned == losses


def test_an_affine_task_has_no_calibration_reference_to_measure():
    assert prepass.has_calibration_set(_fixed_task()) is False
    text_task = _fixed_task(dataset_type=InstructTextDatasetType(field_instruction="i", field_output="o"))
    assert prepass.has_calibration_set(text_task) is True


@pytest.mark.asyncio
async def test_the_prepass_grades_the_king_once_and_caches_it_for_both_entry_skus(monkeypatch):
    task = _fixed_task()
    stored, calls = [], []

    async def evaluate(**kwargs):
        calls.append(kwargs)
        reference = QuantReferenceScore(
            model=KING, eval_loss=0.3, per_example_losses=[0.25, 0.35], eval_set_fingerprint="fp", eval_gpu=SXM
        )
        result = SimpleNamespace(quant_reference=reference, quant_failure=None, quant_calibration_reference=None)
        return SimpleNamespace(results={KING: result})

    async def add(reference, _db):
        stored.append(reference)
        return reference

    monkeypatch.setattr(prepass, "run_evaluation_basilica_quant", evaluate)
    monkeypatch.setattr(prepass, "add_quant_sku_reference", add)
    monkeypatch.setattr(prepass, "get_quant_sku_references", AsyncMock(return_value={}))
    monkeypatch.setattr(prepass, "get_quant_calibration_references", AsyncMock(return_value={}))
    monkeypatch.setattr(prepass, "quant_reference_model", AsyncMock(return_value=KING))
    monkeypatch.setattr(prepass.task_sql, "get_tasks_with_status", AsyncMock(side_effect=[[task], []]))
    monkeypatch.setattr(prepass.gpu_cost_sql, "start_cost_run", AsyncMock())
    monkeypatch.setattr(prepass.gpu_cost_sql, "finish_cost_run", AsyncMock())
    comparable = AsyncMock(return_value=["other-task"])
    monkeypatch.setattr(prepass, "_comparable_task_ids", comparable)
    monkeypatch.setattr(prepass, "stop_live_deployments_named", AsyncMock(return_value=set()))

    await prepass.measure_missing_quant_references(SimpleNamespace(psql_db=None))
    # A graded measurement runs in the background; the cycle does not wait for it.
    await asyncio.gather(*set(prepass._BACKGROUND.values()))

    (call,) = calls
    assert call["dataset_type"] == AFFINE_TYPE and call["reference_only"] is True
    assert call["num_gpus"] == 2
    assert call["calibration_dataset"] is None
    assert [(row.sku, row.loss, row.hotkey) for row in stored] == [("H100 SXM", 0.3, ""), ("H100 PCIe", 0.3, "")]
    comparable.assert_not_awaited()


@pytest.mark.asyncio
async def test_training_waits_for_the_kings_reference_only(monkeypatch):
    task = _fixed_task()
    stored = {}
    monkeypatch.setattr(orchestrator, "get_quant_sku_references", AsyncMock(side_effect=lambda *_: dict(stored)))
    calibration = AsyncMock(return_value=False)
    monkeypatch.setattr(orchestrator, "_calibration_reference_ready", calibration)
    config = SimpleNamespace(psql_db=None)

    assert await orchestrator._reference_ready(task, "5Miner", config) is False
    stored[("", "H100 SXM")] = object()
    assert await orchestrator._reference_ready(task, "5Miner", config) is True
    calibration.assert_not_awaited()


def test_model_prep_never_rejects_an_affine_task_on_near_duplicates():
    """Like the Affine GRPO task: a replacement is the same build, so rejecting it would only loop."""
    stats = SimpleNamespace(dataset=SimpleNamespace(near_duplicate_rate=0.9))

    assert orchestrator._exceeds_near_duplicate_threshold(_fixed_task(), stats) is False
    assert orchestrator._exceeds_near_duplicate_threshold(_free_task(), stats) is False
    text_task = _fixed_task(dataset_type=InstructTextDatasetType(field_instruction="i", field_output="o"))
    assert orchestrator._exceeds_near_duplicate_threshold(text_task, stats) is True
