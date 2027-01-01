"""Code tasks, split in two: generation on the GPU pod, grading outside it. No torch, vLLM or docker here.

A task graded by the code tests reward runs the models' programs, and a Runpod pod cannot cut their network (no
`unshare`, no NET_ADMIN), so the pod only generates. The dispatcher (docker_evaluation, local_evaluation) gives it the
test rows' prompts alone (generation_records: no extra column, so no tests and no expected outputs) and
GRPO_GENERATE_ONLY=1; the pod's entry for each repo is then its CodeGeneration (encode_generation), or the same
failure string or evaluation-error entry a graded run would give. The dispatcher then sends each generation, with the
full test rows, to the code grader (code_grader.py), which grades it in a `--network none` container
(evaluators/code_grading.py) into the same GrpoEvalSuccess the pod would have written: same scoring
(grpo_absolute.score_generation), same eval-set fingerprint (computed on the full rows, with the chat template hash the
pod reported).

A generation keeps what grading reads of each sample: its answer (the text after the last </think>, or the whole text;
"" for a sample that scores 0 unread), whether it closed its reasoning, the cap, loop and time-limit flags, its token
count and its seed. The reasoning itself is not kept.
"""

import base64
import gzip
import hashlib
import json
import math

from pydantic import BaseModel

import validator.evaluation.constants as vcst
from core.models.dataset_models import GrpoDatasetType
from core.models.grpo_eval_models import GrpoGenerationSettings
from validator.evaluation.grpo_generation import GrpoEvalRow
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import answer_text
from validator.evaluation.grpo_generation import sample_seed
from validator.tasks.rewards.code_tests import SAMPLE_BUDGET_S


# Results-file key of a repo's generation on a generate-only run: {CODE_GENERATION_RESULT_KEY: base64 of gzipped JSON}.
CODE_GENERATION_RESULT_KEY = "code_generation"


class CodeGenerationError(ValueError):
    """A generation that cannot be graded: unreadable, or not of these rows, this repo or these seeds."""


class GeneratedSample(BaseModel):
    answer: str
    closed_reasoning: bool
    capped: bool
    looped: bool = False
    unfinished: bool = False
    n_tokens: int = 0
    seed: int

    def as_sample(self) -> GrpoSample:
        """A GrpoSample grading reads as it reads the original: the same answer_text and the same close-tag test."""
        text = vcst.GRPO_REASONING_CLOSE_TAG + self.answer if self.closed_reasoning else self.answer
        return GrpoSample(text=text, capped=self.capped, looped=self.looped, unfinished=self.unfinished, n_tokens=self.n_tokens)


class CodeGeneration(BaseModel):
    """One repo's samples of every test row, samples[i][j] sample j of row i, and what the result reports of the run."""

    repo: str
    seed_key: str
    is_finetune: bool
    chat_template_sha256: str
    prompts_sha256: str
    settings: GrpoGenerationSettings
    prompt_opens_reasoning: list[bool]
    samples: list[list[GeneratedSample]]

    def as_output(self) -> GrpoGenerationOutput:
        return GrpoGenerationOutput(
            is_finetune=self.is_finetune,
            chat_template_sha256=self.chat_template_sha256,
            prompt_opens_reasoning=self.prompt_opens_reasoning,
            samples=[[sample.as_sample() for sample in row] for row in self.samples],
        )


class CodeGradingJob(BaseModel):
    """What the grading container reads on stdin: the full rows (tests included), never written to its disk."""

    repo: str
    dataset_type: GrpoDatasetType
    rows: list[GrpoEvalRow]
    generation: CodeGeneration
    cpus: int
    grading_timeout_seconds: float


class CodeGradingOutput(BaseModel):
    """What the grading container writes on stdout: the repo's GrpoEvalSuccess dump, or why it could not grade."""

    result: dict | None = None
    evaluation_error: str | None = None


def prompts_sha256(prompts: list[str]) -> str:
    """sha256 over the prompts in row order, each length-prefixed: binds a generation to its rows."""
    digest = hashlib.sha256()
    for prompt in prompts:
        encoded = prompt.encode("utf-8")
        digest.update(f"{len(encoded)}:".encode())
        digest.update(encoded)
    return digest.hexdigest()


def generation_from_output(
    repo: str, seed_key: str, settings: GrpoGenerationSettings, prompts: list[str], outcome: GrpoGenerationOutput
) -> CodeGeneration:
    samples = [
        [
            GeneratedSample(
                answer="" if sample.scores_zero else answer_text(sample.text),
                closed_reasoning=vcst.GRPO_REASONING_CLOSE_TAG in sample.text,
                capped=sample.capped,
                looped=sample.looped,
                unfinished=sample.unfinished,
                n_tokens=sample.n_tokens,
                seed=sample_seed(seed_key, row_index, sample_index),
            )
            for sample_index, sample in enumerate(row)
        ]
        for row_index, row in enumerate(outcome.samples)
    ]
    return CodeGeneration(
        repo=repo,
        seed_key=seed_key,
        is_finetune=outcome.is_finetune,
        chat_template_sha256=outcome.chat_template_sha256,
        prompts_sha256=prompts_sha256(prompts),
        settings=settings,
        prompt_opens_reasoning=outcome.prompt_opens_reasoning,
        samples=samples,
    )


def encode_generation(generation: CodeGeneration) -> dict:
    """The repo's results-file entry."""
    packed = gzip.compress(generation.model_dump_json().encode("utf-8"))
    return {CODE_GENERATION_RESULT_KEY: base64.b64encode(packed).decode("ascii")}


def is_generation_entry(entry: object) -> bool:
    return isinstance(entry, dict) and CODE_GENERATION_RESULT_KEY in entry


def decode_generation(entry: dict) -> CodeGeneration:
    try:
        packed = base64.b64decode(entry[CODE_GENERATION_RESULT_KEY], validate=True)
        return CodeGeneration.model_validate_json(gzip.decompress(packed))
    except (KeyError, TypeError, ValueError, OSError, EOFError) as e:
        raise CodeGenerationError(f"unreadable code generation: {type(e).__name__}: {e}") from e


def check_generation(generation: CodeGeneration, repo: str, rows: list[GrpoEvalRow]) -> None:
    """CodeGenerationError unless the generation is repo's, on these rows in this order, with every sample's seed the
    seed rule gives and the settings' sample count on every row."""
    if generation.repo != repo:
        raise CodeGenerationError(f"the generation is of {generation.repo}, not {repo}")
    if len(generation.samples) != len(rows) or generation.prompts_sha256 != prompts_sha256([row.prompt for row in rows]):
        raise CodeGenerationError(f"the generation of {repo} is not of these {len(rows)} test rows")
    expected = generation.settings.samples_per_prompt
    for row_index, samples in enumerate(generation.samples):
        if len(samples) != expected:
            raise CodeGenerationError(f"row {row_index} of {repo} has {len(samples)} samples, not {expected}")
        for sample_index, sample in enumerate(samples):
            if sample.seed != sample_seed(generation.seed_key, row_index, sample_index):
                raise CodeGenerationError(f"sample {sample_index} of row {row_index} of {repo} has the wrong seed")


def generation_records(rows: list[GrpoEvalRow], dataset_type: GrpoDatasetType) -> tuple[list[dict], GrpoDatasetType]:
    """The test file the pod generates from, and the dataset type it reads it with: each row's prompt alone, no extra
    column (the tests, expected outputs included, never reach the pod)."""
    records = [{dataset_type.field_prompt: row.prompt} for row in rows]
    return records, dataset_type.model_copy(update={"extra_column": None})


def grading_timeout_seconds(n_samples: int, cpus: int) -> float:
    """The bound on grading n_samples with cpus CPUs (CODE_GRADING_HEADROOM over the worst case, at least
    GRPO_EVAL_GRADING_TIMEOUT_SECONDS)."""
    worst = n_samples * SAMPLE_BUDGET_S * vcst.CODE_GRADING_HEADROOM / max(1, cpus)
    return float(max(vcst.GRPO_EVAL_GRADING_TIMEOUT_SECONDS, math.ceil(worst)))


def records_from_text(text: str) -> list[dict]:
    """A test file's records, read as grpo_generation.load_rows reads them (a JSON array or JSONL)."""
    stripped = text.lstrip()
    if stripped.startswith("["):
        records = json.loads(stripped)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError("the test file is not a list of records")
    return records
