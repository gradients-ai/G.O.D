"""W1-b case 4 (and case 3's prompt-only file): nothing between the generate-only pod and the code grader can be forged.

Each forged generation is refused by check_generation (CodeGenerationError), which the dispatcher (code_grader.grade_entry)
and the grading container (evaluators/code_grading.grade_job) turn into an evaluation error, never a score.
"""

import asyncio
import base64
import gzip
import json
from pathlib import Path

import pytest

from core.models.dataset_models import GrpoDatasetType
from ops.tools.side_tournament import build_code_dataset as build
from validator.evaluation import code_grader
from validator.evaluation import code_grading
from validator.evaluation.errors import EvaluationInfraError
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.grpo_generation import rows_from_records
from validator.tasks.rewards.code_tests import code_tests_reward_function


REPO = "org/repo"
SEED_KEY = "task-1"
FENCE = chr(96) * 3
K = generation_settings().samples_per_prompt


def _dataset_type() -> GrpoDatasetType:
    return GrpoDatasetType(field_prompt="prompt", extra_column="extra_data", reward_functions=[code_tests_reward_function()])


def _records(n: int, tag: str = "q") -> list[dict]:
    return [
        {
            "prompt": f"Problem {tag}{i}: print twice the number.",
            "extra_data": json.dumps({"task_id": f"{tag}{i}", "tests": [{"input": f"{i}\n", "output": f"{2 * i}\n"}]}),
        }
        for i in range(n)
    ]


def _rows(records):
    return rows_from_records(records, _dataset_type())


class _Generate:
    def __init__(self, outcome):
        self.outcome = outcome

    def __call__(self, job):
        return self.outcome


def _generation(rows, repo=REPO) -> code_grading.CodeGeneration:
    samples = [
        [GrpoSample(text=f"{FENCE}python\nprint(2 * int(input()))\n{FENCE}", capped=False) for _ in range(K)] for _ in rows
    ]
    outcome = GrpoGenerationOutput(
        is_finetune=True, chat_template_sha256="c" * 64, prompt_opens_reasoning=[False] * len(rows), samples=samples
    )
    entry = grpo_absolute.generate_repo(repo, "org/base", rows, _dataset_type(), SEED_KEY, _Generate(outcome))
    return code_grading.decode_generation(entry)


def _entry(payload: bytes) -> dict:
    return {code_grading.CODE_GENERATION_RESULT_KEY: base64.b64encode(gzip.compress(payload)).decode("ascii")}


@pytest.fixture
def honest():
    rows = _rows(_records(3))
    generation = _generation(rows)
    code_grading.check_generation(generation, REPO, rows)  # the honest generation passes
    code_grading.check_generation(generation, REPO, rows, expected_settings=generation_settings())
    return rows, generation


def _refused(generation, rows, repo=REPO, match=None, **kwargs):
    with pytest.raises(code_grading.CodeGenerationError, match=match):
        code_grading.check_generation(generation, repo, rows, **kwargs)


def test_extra_rows_are_refused(honest):
    rows, generation = honest
    extra = generation.model_copy(update={"samples": generation.samples + [generation.samples[0]]})
    _refused(extra, rows, match="test rows")


def test_missing_rows_are_refused(honest):
    rows, generation = honest
    _refused(generation.model_copy(update={"samples": generation.samples[:2]}), rows, match="test rows")
    _refused(generation, rows[:2], match="test rows")


def test_reordered_rows_are_refused(honest):
    rows, generation = honest
    _refused(generation, list(reversed(rows)), match="test rows")
    swapped = generation.model_copy(update={"samples": [generation.samples[1], generation.samples[0], generation.samples[2]]})
    _refused(swapped, rows, match="wrong seed")


def test_foreign_question_ids_are_refused(honest):
    _, generation = honest
    _refused(generation, _rows(_records(3, tag="other")), match="test rows")


@pytest.mark.parametrize("count", [K - 1, K + 1])
def test_fewer_or_more_samples_than_k_are_refused(honest, count):
    rows, generation = honest
    row = (generation.samples[0] * 2)[:count]
    _refused(generation.model_copy(update={"samples": [row, *generation.samples[1:]]}), rows, match=f"{count} samples")


def test_a_generation_claiming_another_k_is_refused_against_the_settings_asked_for(honest):
    """One sample per row, with settings that say one: consistent in itself, so only the caller's settings catch it."""
    rows, generation = honest
    one = generation.model_copy(
        update={
            "settings": generation.settings.model_copy(update={"samples_per_prompt": 1}),
            "samples": [samples[:1] for samples in generation.samples],
        }
    )
    _refused(one, rows, match="settings asked for", expected_settings=generation_settings())
    code_grading.check_generation(one, REPO, rows)  # without the caller's settings it is not caught (see the report)


def test_another_repos_generation_is_refused(honest):
    rows, generation = honest
    _refused(generation, rows, repo="org/other", match="not org/other")


def test_non_string_completions_are_refused(honest):
    _, generation = honest
    data = json.loads(generation.model_dump_json())
    for bad in (123, None, ["print(1)"], {"text": "x"}):
        data["samples"][0][0]["answer"] = bad
        with pytest.raises(code_grading.CodeGenerationError):
            code_grading.decode_generation(_entry(json.dumps(data).encode()))


def test_a_completion_over_the_size_cap_is_refused(honest):
    rows, generation = honest
    big = generation.samples[0][0].model_copy(update={"answer": "x" * (code_grading.MAX_ANSWER_CHARS + 1)})
    _refused(generation.model_copy(update={"samples": [[big, *generation.samples[0][1:]], *generation.samples[1:]]}), rows)
    many_tokens = generation.samples[0][0].model_copy(update={"n_tokens": generation.settings.max_new_tokens + 1})
    forged = generation.model_copy(update={"samples": [[many_tokens, *generation.samples[0][1:]], *generation.samples[1:]]})
    _refused(forged, rows, match="size cap")


def test_a_generation_that_inflates_past_the_bound_is_refused(monkeypatch, honest):
    _, generation = honest
    monkeypatch.setattr(code_grading, "MAX_GENERATION_BYTES", 1000)
    with pytest.raises(code_grading.CodeGenerationError, match="inflates"):
        code_grading.decode_generation(code_grading.encode_generation(generation))
    with pytest.raises(code_grading.CodeGenerationError):
        code_grading.decode_generation(_entry(b" " * 5000))


def test_the_reasoning_flags_must_be_one_per_row(honest):
    rows, generation = honest
    _refused(generation.model_copy(update={"prompt_opens_reasoning": [False]}), rows, match="reasoning flags")


def test_a_forged_generation_is_an_evaluation_error_at_the_dispatcher(honest):
    rows, generation = honest

    class NeverRuns:
        cpus = 4

        async def grade(self, job):
            raise AssertionError("a forged generation reached the grader")

    forged = code_grading.encode_generation(generation.model_copy(update={"samples": generation.samples[:2]}))
    result = asyncio.run(code_grader.grade_entry(REPO, forged, rows, _dataset_type(), NeverRuns()))
    assert isinstance(result, EvaluationInfraError)


# --- case 3: the prompt-only file the dispatcher uploads for the pod -----------------------------------------------


def _question_rows() -> list[dict]:
    """questions.jsonl rows as the set builder writes them (build_code_dataset.finalize + question_row)."""
    statement = (
        "Given n, print the sum 1 + 2 + ... + n.\n\n-----Input-----\n\nOne integer n.\n\n-----Output-----\n\nThe sum.\n\n"
        "-----Examples-----\nInput\n3\nOutput\n6\n"
    )
    tests = [{"input": "3\n", "output": "6\n"}] + [{"input": f"{n}\n", "output": f"{n * (n + 1) // 2}\n"} for n in range(10, 17)]
    problem = build.Problem(source="taco_verified", source_id="1", statement=statement, tests=tests, solutions=["print(1)"])
    record = build.finalize(problem, build.BuildConfig())
    assert isinstance(record, dict) and any(t["sample"] for t in record["tests"])
    return [build.question_row(record, record["id"], 1, True)]


def test_the_prompt_only_file_has_no_extra_tests_or_sample_key(monkeypatch, tmp_path):
    rows = _question_rows()
    hidden = [t for t in json.loads(rows[0]["extra"])["tests"] if not t["sample"]]
    dataset_type = GrpoDatasetType(field_prompt="prompt", extra_column="extra", reward_functions=[code_tests_reward_function()])
    written: list[str] = []

    async def fetch(url):
        return "\n".join(json.dumps(row) for row in rows)

    async def upload(path, bucket, name):
        written.append(Path(path).read_text())
        return '"https://bucket/prompt-only.json"'

    import validator.tasks.details as details

    monkeypatch.setattr(code_grader, "fetch_test_file", fetch)
    monkeypatch.setattr(details, "upload_file_to_minio", upload)
    plan = asyncio.run(code_grader.plan_code_generation("https://bucket/test.jsonl", dataset_type))

    assert plan.dataset_url == "https://bucket/prompt-only.json" and plan.dataset_type.extra_column is None
    records = json.loads(written[0])
    assert [set(record) for record in records] == [{"prompt"}]
    assert all(key not in written[0] for key in ('"extra"', '"tests"', '"sample"', '"output"'))
    prompt_ws = build.norm_ws(records[0]["prompt"])
    assert not any(build.is_sample(t, prompt_ws) for t in hidden)  # no hidden test's input+output pair is in the prompt
    assert json.loads(plan.rows[0].extra)["tests"]  # the grader keeps the full rows
