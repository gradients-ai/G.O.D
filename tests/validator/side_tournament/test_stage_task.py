"""stage_task.create_side_stage_task: the round task of a side tournament cascade stage.

Every stage (IF, maths, code) is a GrpoRawTask on AFFINE_GRPO_MODEL_ID from the stage's frozen file set, graded by that
stage's reward function, OWN_PREVIOUS_ROUND, with the file set's source_ref as ds. Maths keeps the Affine build's rollouts
and SFT columns and Affine's system prompt and never reads the live Affine build; IF and code have neither. A stage set
that is not configured, or is not the pool's, stores nothing. Stage tasks stay on 2xH100 and are absolutely scored.
"""

from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from core.constants.environments import TrainingStartPoint
from core.models.dataset_models import GrpoDatasetType
from core.models.task_models import TaskType
from validator.side_tournament import stage_data
from validator.side_tournament import stage_task
from validator.side_tournament import stages
from validator.tasks.models import grpo_requires_absolute_scoring
from validator.tasks.models import is_absolutely_scored_grpo
from validator.tasks.rewards.answer_rules import uses_answer_rules_reward
from validator.tasks.rewards.code_tests import uses_code_tests_reward
from validator.tasks.rewards.if_checks import uses_if_constraints_reward
from validator.tasks.rewards.stage_rules import math_rules_reward_function
from validator.tasks.synthetics import constants as synth_cst
from validator.tasks.synthetics import scheduler
from validator.tournament import constants as t_cst
from validator.tournament import gpu_requirements
from validator.tournament.gpu_requirements import GpuRequirement


SHA = "a" * 64


def _files(stage: str) -> stage_data.StageFiles:
    dataset = stages.StageDataset(
        stage=stages.as_stage(stage),
        version="v1",
        prefix=f"side/datasets/{stage}/v1/",
        manifest_sha256=SHA,
        questions_file=stages.spec(stage).dataset_questions_file,
    )
    return stage_data.StageFiles(dataset, f"https://s3/{stage}?sig=x", SHA)


@pytest.fixture
def seams(monkeypatch):
    async def add_task(task, psql_db):
        task.task_id = uuid4()
        return task

    add = AsyncMock(side_effect=add_task)
    affine = AsyncMock(side_effect=AssertionError("no live Affine build"))
    monkeypatch.setattr(stage_task, "add_task", add)
    monkeypatch.setattr(scheduler, "create_affine_grpo_task", affine)
    files = {"if": _files("if"), "maths": _files("maths"), "code": _files("code")}

    async def stage_files(stage):
        return files[stages.as_stage(stage).value]

    monkeypatch.setattr(stage_data, "stage_files", stage_files)
    return MagicMock(add=add, affine=affine, files=files)


async def test_maths_is_a_task_on_the_frozen_build_copy_with_its_rollouts_sft_and_system_prompt(seams):
    task = await stage_task.create_side_stage_task(MagicMock(), "maths", 2.0, source_ref="side-maths:v1")

    seams.affine.assert_not_called()
    seams.add.assert_awaited_once()
    assert task.task_type == TaskType.GRPOTASK
    assert task.model_id == t_cst.AFFINE_GRPO_MODEL_ID
    assert task.training_start_point == TrainingStartPoint.OWN_PREVIOUS_ROUND
    assert task.field_rollouts == "rollouts" and task.field_sft == "sft"
    assert task.system_prompt == synth_cst.AFFINE_GRPO_SYSTEM_PROMPT
    assert task.ds == "side-maths:v1"
    assert task.training_data == task.test_data == seams.files["maths"].url  # one file: prep cuts both from it
    assert task.hours_to_complete == 2.0
    # section 12: the maths stage's grader with the ruled share's rules on top (plain rows graded as math_boxed_answer_reward)
    assert [r.reward_func for r in task.reward_functions] == [math_rules_reward_function().reward_func]
    assert is_absolutely_scored_grpo(task)


@pytest.mark.parametrize(
    "stage, uses",
    [("if", uses_answer_rules_reward), ("code", uses_code_tests_reward)],
)
async def test_if_and_code_tasks_are_grpo_tasks_on_the_affine_model_with_the_stage_reward(seams, stage, uses):
    task = await stage_task.create_side_stage_task(MagicMock(), stages.as_stage(stage), 2.0, source_ref=f"side-{stage}:v1")

    seams.affine.assert_not_called()
    seams.add.assert_awaited_once()
    assert task.task_type == TaskType.GRPOTASK
    assert task.model_id == t_cst.AFFINE_GRPO_MODEL_ID
    assert task.training_start_point == TrainingStartPoint.OWN_PREVIOUS_ROUND
    assert task.field_rollouts is None and task.field_sft is None
    assert task.ds == f"side-{stage}:v1"
    assert task.training_data == task.test_data == seams.files[stage].url
    assert task.hours_to_complete == 2.0
    assert len(task.reward_functions) == 1 and uses(task.reward_functions)
    others = [uses_code_tests_reward] if stage == "if" else [uses_if_constraints_reward, uses_answer_rules_reward]
    assert not any(other(task.reward_functions) for other in others)
    assert is_absolutely_scored_grpo(task)  # a per-question vector per model, like the maths round


async def test_a_pool_of_another_question_set_stores_nothing(seams):
    with pytest.raises(ValueError, match="side-if:v0"):
        await stage_task.create_side_stage_task(MagicMock(), "if", 2.0, source_ref="side-if:v0")
    seams.add.assert_not_called()


async def test_a_stage_without_a_configured_question_set_holds(monkeypatch):
    add = AsyncMock()
    monkeypatch.setattr(stage_task, "add_task", add)
    monkeypatch.delenv("SIDE_DATASET_VERSION_CODE", raising=False)
    monkeypatch.delenv("SIDE_DATASET_MANIFEST_SHA256_CODE", raising=False)
    import dataclasses

    monkeypatch.setitem(
        stages.STAGES,
        stages.Stage.CODE,
        dataclasses.replace(stages.STAGES[stages.Stage.CODE], dataset_version=None, dataset_manifest_sha256=None),
    )
    with pytest.raises(stages.StageDatasetNotConfigured, match="SIDE_DATASET_VERSION_CODE"):
        await stage_task.create_side_stage_task(MagicMock(), "code", 2.0)
    add.assert_not_called()


@pytest.mark.parametrize("hours", [2.0, 0.25])
def test_stage_round_tasks_stay_on_2xh100(monkeypatch, hours):
    monkeypatch.setattr(gpu_requirements, "get_model_num_params", MagicMock(side_effect=AssertionError("no param fetch")))
    requirement = gpu_requirements.get_tournament_gpu_requirement(
        TaskType.GRPOTASK,
        model_params_count=0,
        model_id=t_cst.AFFINE_GRPO_MODEL_ID,
        training_start_point=TrainingStartPoint.OWN_PREVIOUS_ROUND,
        hours_to_complete=hours,
    )
    assert requirement == GpuRequirement.H100_2X


def test_a_grpo_task_without_a_stage_reward_or_rollouts_is_not_absolutely_scored():
    assert not grpo_requires_absolute_scoring(GrpoDatasetType())
