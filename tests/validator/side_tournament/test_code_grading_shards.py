"""A code-stage sharded eval (the final, the LCB gate) through the split dispatch: each shard's pod generates from its
prompts alone, the code grader grades it, and the shards combine into the vector the rounds, gates and final read.
The pod, the object store and the grader are fakes; evaluation/test_code_grading.py covers each part."""

import json
import uuid
from datetime import datetime
from datetime import timezone

import pytest

import core.constants.docker as docker_cst
from core.models.dataset_models import GrpoDatasetType
from validator.evaluation import code_grader
from validator.evaluation import code_grading
from validator.evaluation import docker_evaluation
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.grpo_generation import rows_from_records
from validator.evaluation.grpo_scoring import grpo_eval_set_fingerprint
from validator.side_tournament import sharded_eval
from validator.side_tournament.evals import ShardCombineError
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN
from validator.tasks.models import GrpoRawTask
from validator.tasks.rewards.code_tests import code_tests_reward_function


REPO = "org/finalist"
IDS = [f"code:{i}" for i in range(5)]
RECORDS = [
    {
        STANDARD_GRPO_PROMPT_COLUMN: f"Problem {qid}",
        STANDARD_GRPO_EXTRA_COLUMN: json.dumps({"task_id": qid, "tests": [{"input": "1", "output": str(i)}]}),
    }
    for i, qid in enumerate(IDS)
]
PLAN = [IDS[:3], IDS[3:]]


def _task() -> GrpoRawTask:
    return GrpoRawTask(
        task_id=uuid.uuid4(),
        is_organic=False,
        status="evaluating",
        model_id="org/base",
        ds="side/code",
        account_id=uuid.UUID(int=0),
        hours_to_complete=0,
        created_at=datetime.now(timezone.utc),
        field_prompt=STANDARD_GRPO_PROMPT_COLUMN,
        extra_column=STANDARD_GRPO_EXTRA_COLUMN,
        reward_functions=[code_tests_reward_function()],
    )


class Grader:
    """Scores question i's samples as right when its index is even; records what it was given."""

    cpus = 8

    def __init__(self, fail_shard: int | None = None):
        self.jobs = []
        self.fail_shard = fail_shard

    async def grade(self, job):
        self.jobs.append(job)
        if self.fail_shard is not None and len(self.jobs) - 1 == self.fail_shard:
            return code_grading.CodeGradingOutput(evaluation_error="isolation check failed")
        qids = [json.loads(row.extra)["task_id"] for row in job.rows]
        losses = [0.0 if int(qid.split(":")[1]) % 2 == 0 else 1.0 for qid in qids]
        settings = job.generation.settings
        return code_grading.CodeGradingOutput(
            result={
                "is_finetune": True,
                "eval_loss": 1 - sum(losses) / len(losses),
                "per_example_losses": losses,
                "eval_set_fingerprint": grpo_eval_set_fingerprint(
                    job.dataset_type.reward_functions, settings, None, job.generation.chat_template_sha256, job.rows
                ),
                "final_raw_rewards": {},
                "final_weighted_rewards": {},
                "weights": {},
                "grpo": {
                    "n_prompts": len(job.rows),
                    "samples_per_prompt": settings.samples_per_prompt,
                    "capped_rate": 0.0,
                    "capped_while_thinking_rate": 0.0,
                    "generation": settings.model_dump(),
                },
            }
        )


async def _run(monkeypatch, grader):
    uploaded_shards: dict[str, list[dict]] = {}
    pod_envs = []

    async def upload_shard(shard, records):
        url = f"https://bucket.example/shard{shard}.json"
        uploaded_shards[url] = records
        return url

    async def fetch(url):
        return json.dumps(uploaded_shards[url])

    prompt_files = {}

    async def upload_prompts(records):
        url = f"https://bucket.example/prompts{len(prompt_files)}.json"
        prompt_files[url] = records
        return url

    async def fake_remote(**kwargs):
        env = kwargs["build_env_for_repo"](REPO)
        pod_envs.append(env)
        pod_type = GrpoDatasetType.model_validate_json(env["DATASET_TYPE"])
        rows = rows_from_records(prompt_files[env["DATASET_URL"]], pod_type)
        outcome = GrpoGenerationOutput(
            is_finetune=True,
            chat_template_sha256="t" * 64,
            prompt_opens_reasoning=[False] * len(rows),
            samples=[[GrpoSample(text="</think>code", capped=False)] * generation_settings().samples_per_prompt] * len(rows),
        )
        seed_key = env[docker_cst.GRPO_EVAL_SEED_KEY_ENV]
        entry = grpo_absolute.generate_repo(REPO, "org/base", rows, pod_type, seed_key, lambda job: outcome)
        return {REPO: {REPO: entry}}

    async def fake_state(*_args, **_kwargs):
        return {}, {}

    async def revision(_repo):
        return "a" * 40

    monkeypatch.setattr(docker_evaluation, "load_eval_pair_state_for_models", fake_state)
    monkeypatch.setattr(docker_evaluation, "run_remote_eval_repos", fake_remote)
    monkeypatch.setattr(docker_evaluation, "code_grading_runner", lambda: grader)
    monkeypatch.setattr(code_grader, "fetch_test_file", fetch)
    monkeypatch.setattr(code_grader, "upload_generation_file", upload_prompts)
    combined = await sharded_eval.run_sharded_grpo_eval(
        _task(), REPO, PLAN, RECORDS, seed_key="final:t1", upload=upload_shard, resolve_revision=revision
    )
    return combined, pod_envs, prompt_files


@pytest.mark.asyncio
async def test_a_code_stage_sharded_eval_combines_from_the_graders_vectors(monkeypatch):
    grader = Grader()

    combined, pod_envs, prompt_files = await _run(monkeypatch, grader)

    assert combined.question_ids == IDS
    assert combined.scores == [1.0, 0.0, 1.0, 0.0, 1.0]
    # No pod saw a test: every file it read holds prompts alone.
    assert all(set(record) == {STANDARD_GRPO_PROMPT_COLUMN} for records in prompt_files.values() for record in records)
    assert all(env[docker_cst.GRPO_GENERATE_ONLY_ENV] == "1" for env in pod_envs)
    # The grader got each shard's full rows, tests included, with the shard's own seed key.
    assert sorted(len(job.rows) for job in grader.jobs) == [2, 3]
    assert all("tests" in json.loads(row.extra) for job in grader.jobs for row in job.rows)
    assert {job.generation.seed_key for job in grader.jobs} == {"final:t1:shard0", "final:t1:shard1"}


@pytest.mark.asyncio
async def test_a_shard_the_grader_could_not_grade_fails_the_combine_not_the_miner(monkeypatch):
    with pytest.raises(ShardCombineError):
        await _run(monkeypatch, Grader(fail_shard=1))
