"""The Affine task's two score parts (affine_score, ifeval_prompt_strict) go from the evaluator's IFEval report onto the
miner result and into task_nodes beside the combined test_loss; every other task carries none."""

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import validator.evaluation.constants as vcst
import validator.infrastructure.service_constants as service_cst
from core.models.grpo_eval_models import GrpoEvalReport
from core.models.grpo_eval_models import GrpoGenerationSettings
from core.models.grpo_eval_models import GrpoIfevalReport
from core.models.payload_models import EvaluationResultText
from core.models.task_models import TaskType
from validator.scoring import tasks as scoring_tasks
from validator.scoring.models import MinerResultsText


REPO_A = f"{service_cst.RAYONLABS_HF_USERNAME}/repo-a"
REPO_B = f"{service_cst.RAYONLABS_HF_USERNAME}/repo-b"
CONFIG = SimpleNamespace(psql_db="db")


def _report(ifeval: GrpoIfevalReport | None) -> GrpoEvalReport:
    return GrpoEvalReport(
        n_prompts=4,
        samples_per_prompt=2,
        capped_rate=0.0,
        generation=GrpoGenerationSettings(
            samples_per_prompt=2,
            temperature=0.7,
            top_p=0.95,
            top_k=20,
            max_new_tokens=512,
            enable_thinking=False,
            skip_special_tokens=True,
            seed_rule="fixed",
        ),
        ifeval=ifeval,
    )


def _ifeval(affine: float, strict: float) -> GrpoIfevalReport:
    return GrpoIfevalReport(
        affine_score=affine,
        ifeval_prompt_strict=strict,
        ifeval_prompt_loose=strict,
        ifeval_instruction_strict=strict,
        ifeval_instruction_loose=strict,
        ifeval_adjustment=vcst.IFEVAL_WEIGHT * strict,
        ifeval_weight=vcst.IFEVAL_WEIGHT,
        n_prompts=3,
        data_sha256=vcst.IFEVAL_DATA_SHA256,
        grader_version=vcst.IFEVAL_GRADER_VERSION,
    )


def _grpo_task() -> SimpleNamespace:
    return SimpleNamespace(task_id=uuid.uuid4(), task_type=TaskType.GRPOTASK, is_organic=False)


@pytest.fixture
def pool(monkeypatch):
    """A GRPO pool of two miners: A's result carries the IFEval part (an Affine task), B's carries none."""
    results = {
        REPO_A: EvaluationResultText(is_finetune=True, eval_loss=0.9, grpo=_report(_ifeval(0.6, 0.6))),
        REPO_B: EvaluationResultText(is_finetune=True, eval_loss=0.4, grpo=_report(None)),
    }

    class FakeHfApi:
        def __init__(self, token=None):
            pass

        def repo_info(self, repo, timeout):
            return None

    monkeypatch.setattr(
        scoring_tasks, "get_expected_repo_name", AsyncMock(side_effect=lambda _t, hk, _db: {"A": "repo-a", "B": "repo-b"}[hk])
    )
    monkeypatch.setattr(scoring_tasks, "HfApi", FakeHfApi)
    monkeypatch.setattr(scoring_tasks, "_evaluate_submissions", AsyncMock(return_value=results))
    monkeypatch.setattr(scoring_tasks, "_new_submission", lambda task, hotkey, repo: None)
    return results


async def test_the_affine_result_carries_both_parts_and_the_other_none(pool) -> None:
    miners = [SimpleNamespace(hotkey="A"), SimpleNamespace(hotkey="B")]

    results = {r.hotkey: r for r in await scoring_tasks.process_miners_pool(miners, _grpo_task(), CONFIG, 1)}

    assert (results["A"].test_loss, results["A"].affine_score, results["A"].ifeval_prompt_strict) == (0.9, 0.6, 0.6)
    assert (results["B"].test_loss, results["B"].affine_score, results["B"].ifeval_prompt_strict) == (0.4, None, None)


def _recorder(monkeypatch) -> dict[str, dict]:
    writes: dict[str, dict] = {}

    async def set_task_node_losses(task_id, hotkey, test_loss, synth_loss, psql_db, **kwargs):
        writes[hotkey] = {"test_loss": test_loss, **kwargs}

    monkeypatch.setattr(scoring_tasks, "set_task_node_losses", set_task_node_losses)
    monkeypatch.setattr(scoring_tasks, "is_paired_comparison_task", AsyncMock(return_value=False))
    monkeypatch.setattr(scoring_tasks.tournament_sql, "get_tournament_task_by_task_id", AsyncMock(return_value=None))
    return writes


def _miner_result(hotkey: str, **parts) -> MinerResultsText:
    return MinerResultsText(hotkey=hotkey, test_loss=0.9, synth_loss=0.9, is_finetune=True, task_type=TaskType.GRPOTASK, **parts)


async def test_the_raw_write_stores_the_parts_beside_test_loss(monkeypatch) -> None:
    writes = _recorder(monkeypatch)

    await scoring_tasks._persist_raw_task_results(
        _grpo_task(),
        [_miner_result("A", affine_score=0.6, ifeval_prompt_strict=0.6), _miner_result("B")],
        "db",
    )

    assert (writes["A"]["test_loss"], writes["A"]["affine_score"], writes["A"]["ifeval_prompt_strict"]) == (0.9, 0.6, 0.6)
    assert (writes["B"]["affine_score"], writes["B"]["ifeval_prompt_strict"]) == (None, None)
