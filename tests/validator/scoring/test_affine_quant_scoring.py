"""Affine compression tasks in scoring: the rule in affine_quant_ranking, its use by finalize, and the 2-GPU grade-mode
dispatch. Stored values follow the quant convention: test_loss = 1 - pass rate, reference_loss = 1 - the bf16 model's."""

import json
import math
import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

import validator.evaluation.constants as vcst
from core.constants import docker as docker_cst
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.dataset_models import InstructTextDatasetType
from core.models.payload_models import DockerEvaluationResults
from core.models.payload_models import EvaluationResultText
from core.models.quant_models import PASS_RATE_TEST_CONFIDENCE
from core.models.quant_models import QuantEvalGpu
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantFreeformRule
from core.models.quant_models import QuantGgufFormat
from core.models.quant_models import QuantPenaltyUnit
from core.models.task_models import TaskType
from validator.db.sql.submissions_and_scoring import StoredLosses
from validator.evaluation import docker_evaluation
from validator.lifecycle.tasks import compute_required_gpus
from validator.scoring import affine_quant_ranking as affine
from validator.scoring import tasks as scoring_tasks
from validator.scoring.models import MinerResultsText
from validator.scoring.models import QuantSkuReference
from validator.scoring.quant_ranking import QuantReferenceUnavailable
from validator.scoring.tasks import calculate_miner_ranking_and_scores
from validator.tasks.models import QuantFixedRawTask
from validator.tasks.models import QuantFreeformRawTask
from validator.tasks.models import freeform_penalty_policy
from validator.tasks.models import is_affine_quant_task
from validator.tasks.models import nats_penalty_for_budget
from validator.tasks.rewards.math_answer import math_answer_reward_function
from validator.tournament.crown import freeform_head_to_head
from validator.tournament.models import HeadToHeadOutcome


SXM = QuantEvalGpu(name="NVIDIA H100 80GB HBM3", sm_count=132, sku="H100 SXM")
AFFINE_TYPE = GrpoDatasetType(
    field_prompt="prompt", extra_column="extra", reward_functions=[math_answer_reward_function(1.0)], system_prompt="Solve."
)
N_QUESTIONS = 500
SAMPLES = 4


def _question_rates(seed: int = 0) -> np.ndarray:
    """Per-question pass probabilities of the bf16 reference, about 70% on average."""
    return np.random.default_rng(seed).beta(2.1, 0.9, size=N_QUESTIONS)


def _losses(rates: np.ndarray, seed: int) -> list[float]:
    """1 - each question's mean score over SAMPLES graded samples, as the evaluator stores it."""
    passes = np.random.default_rng(seed).binomial(SAMPLES, np.clip(rates, 0.0, 1.0)) / SAMPLES
    return [float(1.0 - value) for value in passes]


RATES = _question_rates()
KING_VECTOR = _losses(RATES, seed=1)
KING_LOSS = float(np.mean(KING_VECTOR))


def _entry(drop: float, seed: int) -> list[float]:
    """An entry whose per-question pass probability is the reference's minus drop, sampled on its own."""
    return _losses(RATES - drop, seed=seed)


def _fields(dataset_type=AFFINE_TYPE) -> dict:
    return {
        "task_id": uuid.uuid4(),
        "is_organic": False,
        "status": "evaluating",
        "model_id": "gradients-io-tournaments/affine-king",
        "ds": "affine",
        "account_id": uuid.uuid4(),
        "hours_to_complete": 6.0,
        "created_at": datetime(2027, 1, 4),
        "test_data": "https://bucket/test.json",
        "dataset_type": dataset_type,
    }


def _free_task(budget: float = 0.03, dataset_type=AFFINE_TYPE) -> QuantFreeformRawTask:
    penalty = nats_penalty_for_budget(budget)
    return QuantFreeformRawTask(
        **_fields(dataset_type),
        penalty_unit=QuantPenaltyUnit.NATS,
        penalty_knee=penalty.knee,
        penalty_curvature=penalty.curvature,
        bar_cap=penalty.cap,
    )


def _fixed_task(dataset_type=AFFINE_TYPE) -> QuantFixedRawTask:
    return QuantFixedRawTask(**_fields(dataset_type), quant_spec=QuantFormat.W4A16_SYM_G128.spec())


def _row(hotkey, pass_rate, task_type, total_bytes=None):
    return MinerResultsText(
        hotkey=hotkey,
        test_loss=1.0 - pass_rate,
        synth_loss=1.0 - pass_rate,
        is_finetune=True,
        task_type=task_type,
        artifact_bytes=total_bytes,
        decoder_bytes=0 if total_bytes is not None else None,
        reference_loss=KING_LOSS,
        eval_gpu=SXM,
    )


def _free_row(hotkey, vector, total_bytes, reference=KING_VECTOR):
    """A free Affine row as finalize builds it: its stored per-question losses and its reference's."""
    return MinerResultsText(
        hotkey=hotkey,
        test_loss=float(np.mean(vector)),
        synth_loss=float(np.mean(vector)),
        is_finetune=True,
        task_type=TaskType.QUANTFREEFORMTASK,
        artifact_bytes=total_bytes,
        decoder_bytes=0,
        reference_loss=float(np.mean(reference)),
        eval_gpu=SXM,
        per_example_losses=vector,
        reference_per_example_losses=reference,
    )


def test_an_affine_task_is_a_quant_task_with_a_grpo_dataset_type():
    assert is_affine_quant_task(_free_task()) and is_affine_quant_task(_fixed_task())
    instruct = InstructTextDatasetType(field_instruction="i", field_output="o")
    assert not is_affine_quant_task(_free_task(dataset_type=instruct))


@pytest.mark.parametrize(("budget", "drop"), [(0.03, 0.03), (0.05, 0.05), (0.0, affine.AFFINE_QUANT_MIN_PASS_RATE_DROP)])
def test_the_drawn_budget_is_read_as_pass_rate_points(budget, drop):
    task = _free_task(budget)

    assert affine.allowed_pass_rate_drop(task) == pytest.approx(drop)
    policy = affine.freeform_policy(task)
    assert (policy.unit, policy.is_cliff) == (QuantPenaltyUnit.PASS_RATE, True)
    assert policy.cap == pytest.approx(drop)


def test_a_text_freeform_task_keeps_its_own_penalty():
    task = _free_task(dataset_type=InstructTextDatasetType(field_instruction="i", field_output="o"))

    assert affine.freeform_policy(task) == freeform_penalty_policy(task)


def test_free_entries_qualify_unless_clearly_worse_and_then_rank_on_fewest_bytes():
    policy = affine.freeform_policy(_free_task(budget=0.03))
    rows = [
        _free_row("small-but-broken", _entry(0.15, seed=2), 1_000),  # 15 points below the reference
        _free_row("big", _entry(-0.03, seed=3), 5_000),  # better than the reference
        _free_row("medium", _entry(0.02, seed=4), 3_000),  # 2 points below: within the budget
    ]

    ranked = sorted(calculate_miner_ranking_and_scores(rows, policy=policy), key=lambda row: row.rank)

    assert [row.hotkey for row in ranked] == ["medium", "big", "small-but-broken"]
    assert [row.passed_bar for row in ranked] == [True, True, False]
    # Qualifying entries carry no byte penalty.
    assert ranked[0].freeform_penalty == 0.0


def test_with_a_budget_of_zero_an_entry_within_noise_of_the_reference_qualifies():
    policy = affine.freeform_policy(_free_task(budget=0.0))
    # The reference model sampled again: a little below the reference run by chance, which the flat line would refuse.
    resampled = _entry(0.0, seed=7)
    assert np.mean(resampled) - KING_LOSS > 0.01  # more than a point below the reference run
    rows = [_free_row("same-model", resampled, 2_000), _free_row("clearly-worse", _entry(0.10, seed=6), 1_000)]

    ranked = sorted(calculate_miner_ranking_and_scores(rows, policy=policy), key=lambda row: row.rank)

    assert [(row.hotkey, row.passed_bar) for row in ranked] == [("same-model", True), ("clearly-worse", False)]


def test_an_entry_better_than_the_reference_qualifies_at_any_budget():
    for budget in (0.0, 0.05):
        policy = affine.freeform_policy(_free_task(budget=budget))
        (row,) = calculate_miner_ranking_and_scores([_free_row("better", _entry(-0.05, seed=14), 1_000)], policy=policy)
        assert row.passed_bar is True


def test_the_bound_is_the_seeded_paired_bootstrap_upper_bound_of_the_mean_gain():
    entry = _entry(0.02, seed=8)
    bound = affine.mean_gain_upper_bound(entry, KING_VECTOR)

    assert bound == affine.mean_gain_upper_bound(entry, KING_VECTOR)  # seeded: every validator agrees
    gains = np.asarray(KING_VECTOR) - np.asarray(entry)  # entry pass_i - reference pass_i
    assert gains.mean() < bound < gains.mean() + 4 * gains.std() / np.sqrt(N_QUESTIONS)
    assert affine.AFFINE_FREE_QUALIFY_CONFIDENCE == PASS_RATE_TEST_CONFIDENCE == 0.99
    # Out only when the bound is below minus the allowed drop.
    assert affine.affine_free_qualifies(entry, KING_VECTOR, -bound + 1e-6) is True
    assert affine.affine_free_qualifies(entry, KING_VECTOR, -bound - 1e-6) is False


@pytest.mark.parametrize(
    ("entry", "reference"),
    [(None, KING_VECTOR), (KING_VECTOR, None), (KING_VECTOR[:-1], KING_VECTOR), (KING_VECTOR, [])],
    ids=["no-entry-vector", "no-reference-vector", "lengths-differ", "empty-reference"],
)
def test_a_free_row_whose_vectors_do_not_pair_has_no_reference_yet(entry, reference):
    policy = affine.freeform_policy(_free_task(budget=0.03))
    row = _free_row("unpaired", KING_VECTOR, 1_000).model_copy(
        update={"per_example_losses": entry, "reference_per_example_losses": reference}
    )

    with pytest.raises(QuantReferenceUnavailable, match="cannot be paired"):
        calculate_miner_ranking_and_scores([row], policy=policy)


def test_the_crown_reads_the_verdict_the_ranking_persisted():
    policy = affine.freeform_policy(_free_task(budget=0.0))
    ranked = {
        row.hotkey: row
        for row in calculate_miner_ranking_and_scores(
            [
                _free_row("boss", _entry(0.0, seed=9), 10_000),
                _free_row("lean-but-worse", _entry(0.12, seed=10), 5_000),
                _free_row("lean", _entry(0.0, seed=11), 9_000),
            ],
            policy=policy,
        )
    }
    assert [ranked[h].passed_bar for h in ("boss", "lean-but-worse", "lean")] == [True, False, True]

    # A challenger the ranking left out never takes the task, however few its bytes; one it qualified wins on bytes.
    worse = freeform_head_to_head("t", "free", ranked["boss"], ranked["lean-but-worse"])
    assert worse.outcome == HeadToHeadOutcome.BEYOND
    lean = freeform_head_to_head("t", "free", ranked["boss"], ranked["lean"])
    assert lean.outcome == HeadToHeadOutcome.WIN


def test_fixed_entries_rank_higher_pass_rate_first():
    rows = [_row("low", 0.55, TaskType.QUANTFIXEDTASK), _row("high", 0.69, TaskType.QUANTFIXEDTASK)]

    ranked = sorted(calculate_miner_ranking_and_scores(rows), key=lambda row: row.rank)

    assert [row.hotkey for row in ranked] == ["high", "low"]
    # adjusted_loss is r = (1 - pass rate) / (1 - king's pass rate).
    assert ranked[0].adjusted_loss == pytest.approx(0.31 / KING_LOSS)


def _perfect_king(row: MinerResultsText) -> MinerResultsText:
    return row.model_copy(update={"reference_loss": 0.0})


def test_a_king_that_passes_every_prompt_still_ranks_fixed_entries_higher_pass_rate_first():
    rows = [_perfect_king(_row("low", 0.90, TaskType.QUANTFIXEDTASK)), _perfect_king(_row("high", 0.98, TaskType.QUANTFIXEDTASK))]

    ranked = sorted(calculate_miner_ranking_and_scores(rows), key=lambda row: row.rank)

    assert [row.hotkey for row in ranked] == ["high", "low"]
    assert all(math.isfinite(row.adjusted_loss) for row in ranked)
    # The relative margin between entries is kept by the floored denominator.
    assert ranked[1].adjusted_loss / ranked[0].adjusted_loss == pytest.approx(0.10 / 0.02)


def test_a_reference_that_passes_every_prompt_still_judges_free_entries_on_the_paired_test():
    policy = affine.freeform_policy(_free_task(budget=0.03))
    perfect = [0.0] * N_QUESTIONS
    near = [0.25 if i % 20 == 0 else 0.0 for i in range(N_QUESTIONS)]  # 1.25 points below
    far = [0.5 if i % 4 == 0 else 0.0 for i in range(N_QUESTIONS)]  # 12.5 points below
    rows = [_free_row("in", near, 1_000, reference=perfect), _free_row("out", far, 500, reference=perfect)]

    ranked = sorted(calculate_miner_ranking_and_scores(rows, policy=policy), key=lambda row: row.rank)

    assert [(row.hotkey, row.passed_bar) for row in ranked] == [("in", True), ("out", False)]


def test_a_free_affine_rule_is_published_as_a_pass_rate_drop():
    rule = QuantFreeformRule.of(affine.freeform_policy(_free_task(budget=0.03)))

    assert rule.penalty_unit == QuantPenaltyUnit.PASS_RATE
    assert rule.allowed_pass_rate_drop == pytest.approx(0.03)
    assert rule.pass_rate_test_confidence == affine.AFFINE_FREE_QUALIFY_CONFIDENCE
    assert (rule.budget_nats, rule.cap_nats, rule.knee, rule.cap) == (None, None, None, None)


def test_an_over_the_line_free_affine_entry_is_labelled_in_pass_rate():
    policy = affine.freeform_policy(_free_task(budget=0.03))
    rows = [_free_row("in", _entry(0.01, seed=12), 1_000), _free_row("out", _entry(0.2, seed=13), 500)]

    ranked = {row.hotkey: row for row in calculate_miner_ranking_and_scores(rows, policy=policy)}

    assert scoring_tasks._ranking_type_for(ranked["out"], "x", policy) == scoring_tasks.FREEFORM_OVER_CAP_PASS_RATE_RANKING_TYPE


@pytest.mark.asyncio
async def test_finalize_ranks_a_free_affine_task_under_its_own_policy(monkeypatch):
    task = _free_task(budget=0.03)
    seen = {}
    monkeypatch.setattr(scoring_tasks, "get_task_node_losses", AsyncMock(return_value=[]))
    monkeypatch.setattr(scoring_tasks, "get_quant_sku_references", AsyncMock(return_value={}))
    monkeypatch.setattr(scoring_tasks, "_result_from_persisted_row", lambda *args: None)
    monkeypatch.setattr(scoring_tasks, "get_per_example_losses_for_task", AsyncMock(return_value={}))
    monkeypatch.setattr(scoring_tasks, "_update_scores", AsyncMock())

    def rank(results, policy=None):
        seen["policy"] = policy
        return results

    monkeypatch.setattr(scoring_tasks, "calculate_miner_ranking_and_scores", rank)

    await scoring_tasks.finalize_task_scores_from_raw_losses(task, [], SimpleNamespace(psql_db=None))

    assert seen["policy"] == affine.affine_free_policy(task)


def test_an_affine_evaluation_gets_two_gpus():
    assert compute_required_gpus(_fixed_task()) == vcst.GRPO_EVAL_GPU_COUNT == 2
    assert compute_required_gpus(_free_task()) == 2


@pytest.mark.asyncio
async def test_affine_submissions_are_dispatched_in_grade_mode_on_two_gpus(monkeypatch):
    task = _free_task()
    calls = []

    async def fake_run(**kwargs):
        calls.append(kwargs)
        return DockerEvaluationResults(
            results={repo: EvaluationResultText(is_finetune=True, eval_loss=0.31) for repo in kwargs["models"]}
        )

    monkeypatch.setattr(scoring_tasks, "run_evaluation_basilica_quant", fake_run)
    monkeypatch.setattr(scoring_tasks, "get_quant_sku_references", AsyncMock(return_value={}))
    monkeypatch.setattr(scoring_tasks, "quant_reference_model", AsyncMock(return_value=task.model_id))
    monkeypatch.setattr(scoring_tasks, "add_quant_sku_reference", AsyncMock())
    urls = {"org/a": {"index.json": "https://s3/i"}}

    results = await scoring_tasks._evaluate_quant_submissions(
        task, ["org/a"], {}, 1, SimpleNamespace(psql_db=None), urls, {"org/a": "a"}
    )

    (call,) = calls
    assert call["num_gpus"] == 2
    assert call["dataset_type"] == AFFINE_TYPE
    assert call["decoded_model_urls"] == urls
    assert results["org/a"].eval_loss == 0.31


async def _dispatch(monkeypatch, reference_only=False, num_gpus=1, quant_spec=None, quant_format=None):
    captured = {}

    async def state(*_args, **_kwargs):
        return {}, {"org/a": "a"}

    async def remote(**kwargs):
        captured.update(kwargs)
        return {"org/a": {"org/a": {"is_finetune": True, "eval_loss": 0.31}}}

    monkeypatch.setattr(docker_evaluation, "load_eval_pair_state_for_models", state)
    monkeypatch.setattr(docker_evaluation, "run_remote_eval_repos", remote)
    task_id = uuid.uuid4()
    await docker_evaluation.run_evaluation_basilica_quant(
        dataset="https://bucket/test.json",
        models=["org/a"],
        original_model="org/king",
        dataset_type=AFFINE_TYPE,
        file_format=FileFormat.S3,
        num_gpus=num_gpus,
        quant_spec=quant_spec,
        quant_format=quant_format,
        task_id=task_id,
        psql_db=object(),
        reference_only=reference_only,
    )
    return captured, task_id


@pytest.mark.asyncio
async def test_the_dispatcher_runs_grade_mode_on_two_h100s(monkeypatch):
    captured, task_id = await _dispatch(monkeypatch)

    env = captured["build_env_for_repo"]("org/a")
    assert env[docker_cst.QUANT_GRADE_MODE_ENV] == "1"
    assert env[docker_cst.GRPO_EVAL_SEED_KEY_ENV] == str(task_id)
    assert json.loads(env["DATASET_TYPE"]) == json.loads(AFFINE_TYPE.model_dump_json())
    assert captured["gpu_count"] == 2
    assert captured["gpu_models"] == vcst.QUANT_EVAL_GPU_MODELS
    assert captured["image"] == docker_cst.VALIDATOR_DOCKER_IMAGE_QUANT
    assert captured["max_duration_seconds"] == vcst.AFFINE_QUANT_EVAL_MAX_DURATION_SECONDS
    # A submission's eval is backed by its evaluations row: it keeps the ordinary deployment name.
    assert captured["deployment_name_prefix"] is None


@pytest.mark.asyncio
async def test_a_gguf_affine_task_is_dispatched_in_grade_mode_with_its_file_type(monkeypatch):
    # The Affine slot draws GGUF too: the evaluator decodes the file to bf16 and generates in vLLM (evaluators/quant_grade.py).
    gguf = QuantGgufFormat.GGUF_Q4_K_M
    captured, task_id = await _dispatch(monkeypatch, quant_spec=gguf.spec(), quant_format=gguf)

    env = captured["build_env_for_repo"]("org/a")
    assert env[docker_cst.QUANT_GRADE_MODE_ENV] == "1"
    assert json.loads(env[docker_cst.QUANT_SPEC_ENV]) == {"kind": "gguf", "file_type": "Q4_K_M"}
    assert env[docker_cst.QUANT_FORMAT_ENV] == gguf.value
    assert captured["gpu_count"] == 2
    assert captured["image"] == docker_cst.VALIDATOR_DOCKER_IMAGE_QUANT


@pytest.mark.asyncio
async def test_a_grade_mode_reference_stays_on_h100s(monkeypatch):
    captured, task_id = await _dispatch(monkeypatch, reference_only=True)

    env = captured["build_env_for_repo"]("org/a")
    assert env[docker_cst.QUANT_REFERENCE_ONLY_ENV] == "1"
    assert captured["gpu_models"] == vcst.QUANT_EVAL_GPU_MODELS
    assert captured["runpod_instance_types"] == vcst.QUANT_EVAL_RUNPOD_INSTANCE_TYPES
    # No row backs it and it runs for hours: the name gives it the reconciler's long orphan grace.
    assert captured["deployment_name_prefix"] == vcst.long_reference_name_prefix(task_id)


@pytest.mark.asyncio
async def test_a_grade_mode_run_takes_no_calibration_set():
    with pytest.raises(ValueError, match="grade mode"):
        await docker_evaluation.run_evaluation_basilica_quant(
            dataset="https://bucket/test.json",
            models=["org/a"],
            original_model="org/a",
            dataset_type=AFFINE_TYPE,
            file_format=FileFormat.S3,
            num_gpus=2,
            quant_spec=None,
            quant_format=None,
            task_id=None,
            psql_db=None,
            reference_only=True,
            calibration_dataset="https://bucket/calibration.json",
        )


def _finalize_seams(monkeypatch, entry_fingerprint="fp"):
    task = _free_task(budget=0.0)
    reference = QuantSkuReference(
        task_id=task.task_id,
        sku=SXM.reference_key,
        model=task.model_id,
        loss=KING_LOSS,
        per_example_losses=KING_VECTOR,
        eval_set_fingerprint="fp",
        eval_gpu=SXM,
    )
    entries = {"same-model": _entry(0.0, seed=7), "clearly-worse": _entry(0.10, seed=6)}
    rows = [
        {
            "hotkey": hotkey,
            "test_loss": float(np.mean(vector)),
            "synth_loss": float(np.mean(vector)),
            "artifact_bytes": 1_000,
            "decoder_bytes": 0,
            "eval_gpu": SXM.model_dump(),
        }
        for hotkey, vector in entries.items()
    ]
    stored = {hotkey: StoredLosses(losses=vector, fingerprint=entry_fingerprint) for hotkey, vector in entries.items()}
    monkeypatch.setattr(scoring_tasks, "get_task_node_losses", AsyncMock(return_value=rows))
    monkeypatch.setattr(
        scoring_tasks, "get_quant_sku_references", AsyncMock(return_value={("", SXM.reference_key): reference})
    )
    monkeypatch.setattr(scoring_tasks, "get_per_example_losses_for_task", AsyncMock(return_value=stored))
    monkeypatch.setattr(scoring_tasks, "_update_scores", AsyncMock())
    return task, list(entries)


@pytest.mark.asyncio
async def test_finalize_judges_free_entries_on_their_stored_vectors_against_the_reference(monkeypatch):
    task, hotkeys = _finalize_seams(monkeypatch)

    results = await scoring_tasks.finalize_task_scores_from_raw_losses(task, hotkeys, SimpleNamespace(psql_db=None))

    assert {row.hotkey: row.passed_bar for row in results} == {"same-model": True, "clearly-worse": False}


@pytest.mark.asyncio
async def test_finalize_treats_vectors_on_another_question_set_as_no_reference(monkeypatch):
    task, hotkeys = _finalize_seams(monkeypatch, entry_fingerprint="other")

    with pytest.raises(QuantReferenceUnavailable, match="question set"):
        await scoring_tasks.finalize_task_scores_from_raw_losses(task, hotkeys, SimpleNamespace(psql_db=None))


def test_a_free_row_kept_out_by_its_reason_without_a_vector_is_not_qualified_and_not_a_missing_reference():
    policy = affine.freeform_policy(_free_task(budget=0.03))
    duplicate = _free_row("duplicate", KING_VECTOR, 1_000).model_copy(
        update={"score_reason": "Duplicated submission", "per_example_losses": None}
    )
    ranked = {
        row.hotkey: row
        for row in calculate_miner_ranking_and_scores([_free_row("ok", _entry(0.0, seed=15), 2_000), duplicate], policy=policy)
    }

    assert ranked["duplicate"].passed_bar is False and ranked["duplicate"].rank is None
    assert ranked["ok"].passed_bar is True and ranked["ok"].rank == 1


@pytest.mark.asyncio
async def test_finalize_pairs_a_row_with_a_kept_reason_and_never_blames_the_reference_for_it(monkeypatch):
    task, hotkeys = _finalize_seams(monkeypatch)
    rows = await scoring_tasks.get_task_node_losses(task.task_id, None)
    rows[1]["score_reason"] = "Duplicated submission"  # clearly-worse, kept out of the ranking
    monkeypatch.setattr(scoring_tasks, "get_task_node_losses", AsyncMock(return_value=rows))

    results = {row.hotkey: row for row in await scoring_tasks.finalize_task_scores_from_raw_losses(
        task, hotkeys, SimpleNamespace(psql_db=None)
    )}

    assert results["clearly-worse"].per_example_losses is not None and results["clearly-worse"].passed_bar is False
    assert results["same-model"].passed_bar is True


@pytest.mark.asyncio
async def test_finalize_drops_a_kept_reason_rows_vector_from_another_question_set(monkeypatch):
    task, hotkeys = _finalize_seams(monkeypatch, entry_fingerprint="other")
    rows = await scoring_tasks.get_task_node_losses(task.task_id, None)
    for row in rows:
        row["score_reason"] = "Duplicated submission"
    monkeypatch.setattr(scoring_tasks, "get_task_node_losses", AsyncMock(return_value=rows))

    results = await scoring_tasks.finalize_task_scores_from_raw_losses(task, hotkeys, SimpleNamespace(psql_db=None))

    assert all(row.passed_bar is False for row in results)
