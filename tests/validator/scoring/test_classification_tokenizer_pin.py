"""A classification lineage task is evaluated with its seed's tokenizer, not its carried base's: the eval env of every repo
carries CONTINUOUS_SFT_TOKENIZER_REPO set to the lineage seed. An ordinary instruct task's env does not carry it.

The instruct evaluator (validator.evaluation.evaluators.instruct_text.evaluate_repo) serves both InstructText and ChatTemplate
dataset types and reads the variable for either, so the pin reaches the tokenizer of an instruct task too."""

import uuid

import pytest

import core.constants as core_cst
import core.constants.docker as docker_cst
from core.constants.environments import TrainingStartPoint
from core.models.dataset_models import InstructTextDatasetType
from core.models.task_models import TaskType
from validator.evaluation import docker_evaluation
from validator.scoring import tasks as scoring_tasks
from validator.tasks.models import InstructTextRawTask
from validator.tournament import classification as cls_cst


LINEAGE, SEED = cls_cst.round_three_lineage()
CARRIED_WINNER = "miner/last-weeks-winner"
SUBMISSION = "miner/submission"


class _Dispatched(Exception):
    pass


def _task(ds: str, model_id: str, start: TrainingStartPoint | None) -> InstructTextRawTask:
    return InstructTextRawTask.model_construct(
        task_id=uuid.uuid4(),
        model_id=model_id,
        augmented_model_id=None,
        ds=ds,
        task_type=TaskType.INSTRUCTTEXTTASK,
        training_start_point=start,
        test_data="https://s3/test.json",
        use_kl=False,
        kl_coef=None,
    )


@pytest.fixture
def eval_env(monkeypatch):
    """The env the Basilica text eval would start SUBMISSION's container with."""
    captured = {}

    async def no_pair_state(coro_factory, op_name):
        return {}, {}

    async def run_remote_eval_repos(*, build_env_for_repo, **kwargs):
        captured.update(build_env_for_repo(SUBMISSION))
        captured["model_name"] = kwargs["model_name"]
        raise _Dispatched

    monkeypatch.setattr(docker_evaluation, "_db_read_with_retry", no_pair_state)
    monkeypatch.setattr(docker_evaluation, "create_basilica_eval_runner_source", lambda command, path: "source")
    monkeypatch.setattr(docker_evaluation, "run_remote_eval_repos", run_remote_eval_repos)
    return captured


async def _evaluate(task: InstructTextRawTask) -> None:
    with pytest.raises(_Dispatched):
        await scoring_tasks._evaluate_submissions(task, [SUBMISSION], 1, dataset_type=InstructTextDatasetType(), config=None)


async def test_a_classification_task_pins_the_lineage_seed_tokenizer(eval_env):
    task = _task(cls_cst.classification_ds(LINEAGE, "c3"), CARRIED_WINNER, TrainingStartPoint.CONTINUOUS_SFT)

    await _evaluate(task)

    assert eval_env[docker_cst.CONTINUOUS_SFT_TOKENIZER_REPO_ENV] == SEED
    assert eval_env["ORIGINAL_MODEL"] == CARRIED_WINNER  # the carried base is still the model scored against


async def test_an_ordinary_instruct_task_pins_no_tokenizer(eval_env):
    await _evaluate(_task("some/dataset", "org/base-model", None))

    assert docker_cst.CONTINUOUS_SFT_TOKENIZER_REPO_ENV not in eval_env
    assert eval_env["ORIGINAL_MODEL"] == "org/base-model"


def test_the_instruct_evaluator_reads_the_pin():
    # evaluators.instruct_text imports torch and axolotl, which the test env need not have: check the source instead.
    import inspect
    import pathlib

    source = pathlib.Path(inspect.getfile(docker_evaluation)).with_name("evaluators") / "instruct_text.py"
    text = source.read_text()
    assert "os.environ.get(core_cst.CONTINUOUS_SFT_TOKENIZER_REPO_ENV) or evaluation_args.original_model" in text
    # The evaluator reads the name through core.constants, the validator sets it through core.constants.docker.
    assert core_cst.CONTINUOUS_SFT_TOKENIZER_REPO_ENV == docker_cst.CONTINUOUS_SFT_TOKENIZER_REPO_ENV
