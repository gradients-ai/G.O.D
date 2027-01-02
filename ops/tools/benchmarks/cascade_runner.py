"""The Cascade crown benchmark runner: generation only, on a GPU box the validator does not control (a rented Lium node,
or an operator's box).

Usage (on the box, from a G.O.D checkout with the GRPO evaluator's requirements installed,
ops/docker/requirements/grpo-evaluator.txt, and the repo installed with --no-deps):

    python -m ops.tools.benchmarks.cascade_runner --job job.json --out out/

The job (CrownJob, written by validator/side_tournament/lium.py) names each model to run (repo, pinned hub
revision, and the expected hash of every weight file) and each benchmark's prompts, sampling seed key, samples per item
and decoding (the job's settings, with the benchmark's own decoding fields over them: JobBenchmark.decoding). For every
model the runner downloads exactly those files at that revision, refuses to run when any file's hash differs from the
job's (WeightsMismatch: LFS files by sha256, the others by their git blob sha1, as the hub lists them), renders the
prompts with the original model's tokenizer and generates with the GRPO eval path's own engine
(validator/evaluation/evaluators/single_grpo_absolute.generate_on_gpus: one vLLM engine per GPU, the eval path's seeds
and loop rule), with the samples per item and decoding of each benchmark (every request carries its benchmark's
settings, so one engine load per model serves them all; the engines' context is the longest prompt plus token cap of any
of its benchmarks). Nothing is graded here: the validator grades the outputs itself and never reads a score from the
box. There is no time limit (generation_timeout_s None, the job's
default): every sample runs to its end (the token cap, max_new_tokens, is the benchmark's rule); a job that sets
generation_timeout_s stops its generation there, its unfinished samples scored 0 as on the eval path.

Output (what the validator collects from the node, or what an operator uploads to the content-service bucket next to
the job file, validator/side_tournament/lium.py bucket_prefix; settings in docs/miner_cascade.md "Benchmark settings"):

    out/results.json   one file: job_sha256, the manifest (per model the verified file hashes, the GPUs, the vLLM version)
                       and the raw generations, "<model index>/<benchmark>" -> a validator.evaluation.code_grading
                       CodeGeneration (per item and sample the answer after the reasoning, the cap/loop/time-limit flags,
                       the seed)
    out/DONE           written last, once results.json is complete
    out/FAILED         instead of DONE: why the run stopped (e.g. a weights hash mismatch)
    out/progress/      while it generates: one file per engine, "<samples finished> <samples> <tokens>" (rewritten at each
                       engine progress log); the validator sums the first numbers as the run's progress counter, and
                       alerts the operators (never stops the run) when it does not move for a long time

No access keys live here. The validator runs it on the Lium node with no token (public models only); run by hand, a
gated model's download reads HUGGINGFACE_TOKEN (or HF_TOKEN) from the environment.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator

from core.models.grpo_eval_models import GrpoGenerationSettings


JOB_VERSION = 1
RESULTS_FILE = "results.json"
DONE_FILE = "DONE"
FAILED_FILE = "FAILED"
PROGRESS_DIR = "progress"
HF_TOKEN_ENV = "HUGGINGFACE_TOKEN"
HASH_CHUNK_BYTES = 8 << 20
# The generation settings a benchmark may set for itself (JobBenchmark.decoding); the rest are the job's.
DECODING_FIELDS = ("temperature", "top_p", "top_k", "max_new_tokens")


class WeightsMismatch(RuntimeError):
    """A downloaded file is missing or its hash is not the one the validator expects."""


class FileHash(BaseModel):
    """What the hub lists for one file at the pinned revision: sha256 of an LFS file, else the git blob sha1."""

    sha256: str | None = None
    git_sha1: str | None = None
    size: int | None = None


class JobModel(BaseModel):
    label: str  # the validator's name for the model's vectors (gates.model_label), the generation's repo
    repo: str
    revision: str
    files: dict[str, FileHash]  # file name -> expected hash: config.json, the safetensors and their index
    benchmarks: list[str]  # the benchmarks to generate for this model


class JobBenchmark(BaseModel):
    name: str
    seed_key: str
    samples_per_item: int = Field(..., ge=1)
    question_ids: list[str]
    prompts: list[str]
    system_prompt: str | None = None
    # This benchmark's decoding where it is not the job's settings (DECODING_FIELDS only), e.g. {"max_new_tokens": 65536}.
    decoding: dict[str, float | int] = Field(default_factory=dict)

    @field_validator("decoding")
    @classmethod
    def _known_fields(cls, value: dict[str, float | int]) -> dict[str, float | int]:
        unknown = sorted(set(value) - set(DECODING_FIELDS))
        if unknown:
            raise ValueError(f"a benchmark cannot set {unknown}; only {list(DECODING_FIELDS)}")
        return value


class CrownJob(BaseModel):
    version: int = JOB_VERSION
    tournament_id: str
    original_model: str  # whose tokenizer renders the prompts and whose stop tokens end a sample, as on the eval path
    settings: GrpoGenerationSettings  # the eval path's decoding; samples_per_prompt is set per benchmark
    generation_timeout_s: float | None = None  # None: no time limit (the validator's jobs)
    models: list[JobModel]
    benchmarks: list[JobBenchmark]

    def benchmark(self, name: str) -> JobBenchmark:
        return next(item for item in self.benchmarks if item.name == name)

    def settings_for(self, name: str) -> GrpoGenerationSettings:
        """The benchmark's settings: the job's, with its samples per item and its own decoding fields."""
        bench = self.benchmark(name)
        return GrpoGenerationSettings.model_validate(
            {**self.settings.model_dump(), **bench.decoding, "samples_per_prompt": bench.samples_per_item}
        )


def job_sha256(job: CrownJob) -> str:
    return hashlib.sha256(job.model_dump_json().encode("utf-8")).hexdigest()


def output_name(model_index: int, benchmark: str) -> str:
    """The key of a model's raw outputs on a benchmark in the results file's generations."""
    return f"{model_index}/{benchmark}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """The git object id of a file's content (what the hub lists as a non-LFS file's blob id)."""
    digest = hashlib.sha1()
    digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_weights(model_dir: Path, files: dict[str, FileHash]) -> dict[str, str]:
    """{file: the hash checked} when every expected file is in model_dir with its expected hash; WeightsMismatch else."""
    if not files:
        raise WeightsMismatch("the job lists no weight files")
    checked = {}
    for name, expected in sorted(files.items()):
        path = model_dir / name
        if not path.is_file():
            raise WeightsMismatch(f"{name} was not downloaded")
        if expected.size is not None and path.stat().st_size != expected.size:
            raise WeightsMismatch(f"{name} is {path.stat().st_size} bytes, not {expected.size}")
        if expected.sha256:
            actual = file_sha256(path)
            if actual != expected.sha256:
                raise WeightsMismatch(f"{name} has sha256 {actual[:16]}, not {expected.sha256[:16]}")
            checked[name] = f"sha256:{actual}"
        elif expected.git_sha1:
            actual = git_blob_sha1(path)
            if actual != expected.git_sha1:
                raise WeightsMismatch(f"{name} has git sha1 {actual[:16]}, not {expected.git_sha1[:16]}")
            checked[name] = f"git_sha1:{actual}"
        else:
            raise WeightsMismatch(f"the job gives no hash for {name}")
    return checked


def download_model(model: JobModel, model_dir: Path, token: str | None) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(model.repo, revision=model.revision, allow_patterns=sorted(model.files), local_dir=model_dir, token=token)


def build_requests(job: CrownJob, model: JobModel, rendered: dict[str, list]) -> tuple[list, dict[str, tuple[int, int]]]:
    """Every request of the model's benchmarks in one list (one engine load per model), and per benchmark the (first row,
    row count) of its rows in it. Each request's seed is the one the eval path's seed rule gives for its benchmark's seed
    key and its row within the benchmark, and it carries its benchmark's settings (settings_for); only row_index is
    offset, so the engines' row dealing stays per row."""
    from validator.evaluation.grpo_generation import generation_requests

    requests, spans, offset = [], {}, 0
    for name in model.benchmarks:
        bench = job.benchmark(name)
        settings = job.settings_for(name)
        local = generation_requests(rendered[name], bench.seed_key, bench.samples_per_item)
        requests.extend(
            request.model_copy(update={"row_index": request.row_index + offset, "settings": settings}) for request in local
        )
        spans[name] = (offset, len(bench.prompts))
        offset += len(bench.prompts)
    return requests, spans


def max_model_len(job: CrownJob, model: JobModel, rendered: dict[str, list]) -> int:
    """The engines' context: the most any of the model's benchmarks needs (its longest prompt plus its token cap)."""
    return max(
        max(len(prompt.token_ids) for prompt in rendered[name]) + job.settings_for(name).max_new_tokens
        for name in model.benchmarks
    )


def split_generation(job: CrownJob, model: JobModel, name: str, rendered: list, samples: list, chat_template: str):
    """The model's CodeGeneration on one benchmark from its slice of the samples (row-major, as the requests)."""
    from validator.evaluation.code_grading import generation_from_output
    from validator.evaluation.grpo_generation import GrpoGenerationOutput
    from validator.evaluation.grpo_generation import group_samples

    bench = job.benchmark(name)
    output = GrpoGenerationOutput(
        is_finetune=model.repo != job.original_model,
        chat_template_sha256=chat_template,
        prompt_opens_reasoning=[prompt.opens_reasoning for prompt in rendered],
        samples=group_samples(samples, len(bench.prompts), bench.samples_per_item),
    )
    return generation_from_output(model.label, bench.seed_key, job.settings_for(name), bench.prompts, output)


# (model dir, original model, max model len, requests, settings, stop token ids, deadline) -> one GrpoSample per request,
# in request order. The default runs single_grpo_absolute's engines; tests pass a fake.
Generate = Callable[..., list]


def default_generate(model_dir, original_model, max_model_len, requests, settings, stop_token_ids, deadline_unix):
    from validator.evaluation.evaluators.single_grpo_absolute import generate_on_gpus
    from validator.evaluation.grpo_generation import GrpoGenerationJob
    from validator.evaluation.grpo_generation import GrpoShardFailure

    job = GrpoGenerationJob(
        repo=str(model_dir),
        original_model=original_model,
        prompts=[],
        seed_key="",
        settings=settings,
        deadline_unix=deadline_unix,
    )
    outcome = generate_on_gpus(str(model_dir), original_model, max_model_len, requests, job, stop_token_ids)
    if isinstance(outcome, GrpoShardFailure):
        raise RuntimeError(f"generation failed ({outcome.stage.value}): {outcome.error}")
    return outcome


def _tokenizer(original_model: str, token: str | None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(original_model, trust_remote_code=False, token=token)


def _stop_token_ids(original_model: str, token: str | None) -> list[int]:
    from validator.evaluation.grpo_vllm import original_stop_token_ids

    return original_stop_token_ids(original_model, token)


def _environment() -> dict:
    info: dict = {}
    try:
        import vllm

        info["vllm"] = vllm.__version__
    except Exception:  # noqa: BLE001 - informational only
        pass
    try:
        import torch

        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001 - informational only
        pass
    return info


def run_job(
    job: CrownJob,
    out_dir: Path,
    work_dir: Path,
    generate: Generate = default_generate,
    download: Callable[[JobModel, Path, str | None], None] = download_model,
    tokenizer_loader: Callable = _tokenizer,
    stop_tokens: Callable = _stop_token_ids,
    token: str | None = None,
) -> dict:
    """Generate every model's outputs and write them, with the manifest, to out_dir/results.json; raises WeightsMismatch
    before any generation of a model whose files are not the expected ones. Returns the results file's content."""
    from validator.evaluation.grpo_generation import chat_template_sha256
    from validator.evaluation.grpo_generation import render_prompt

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = tokenizer_loader(job.original_model, token)
    stop_token_ids = stop_tokens(job.original_model, token)
    template = chat_template_sha256(tokenizer)
    rendered = {
        bench.name: [render_prompt(tokenizer, prompt, bench.system_prompt) for prompt in bench.prompts]
        for bench in job.benchmarks
    }
    deadline = None if job.generation_timeout_s is None else time.time() + job.generation_timeout_s
    manifest = {"job_sha256": job_sha256(job), "models": [], "environment": _environment()}
    generations: dict[str, dict] = {}
    for index, model in enumerate(job.models):
        model_dir = work_dir / f"model{index}"
        download(model, model_dir, token)
        checked = verify_weights(model_dir, model.files)
        requests, spans = build_requests(job, model, rendered)
        samples = generate(
            model_dir, job.original_model, max_model_len(job, model, rendered), requests, job.settings, stop_token_ids, deadline
        )
        if len(samples) != len(requests):
            raise RuntimeError(f"{len(samples)} samples for {len(requests)} requests")
        cursor = 0
        for name in model.benchmarks:
            _, rows = spans[name]
            count = rows * job.benchmark(name).samples_per_item
            generation = split_generation(job, model, name, rendered[name], samples[cursor : cursor + count], template)
            cursor += count
            generations[output_name(index, name)] = generation.model_dump(mode="json")
        manifest["models"].append({"label": model.label, "repo": model.repo, "revision": model.revision, "files": checked})
    results = {"job_sha256": manifest["job_sha256"], "manifest": manifest, "generations": generations}
    (out_dir / RESULTS_FILE).write_text(json.dumps(results))
    (out_dir / DONE_FILE).write_text(manifest["job_sha256"])
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the Cascade crown benchmark outputs of a job (no grading).")
    parser.add_argument("--job", required=True, type=Path, help="the job file the validator wrote (CrownJob JSON)")
    parser.add_argument("--out", required=True, type=Path, help="output directory (see the module docstring)")
    parser.add_argument("--work", type=Path, default=None, help="where the weights are downloaded (default: <out>/../work)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for marker in (DONE_FILE, FAILED_FILE, RESULTS_FILE):
        (args.out / marker).unlink(missing_ok=True)
    from validator.evaluation.constants import GRPO_VLLM_PROGRESS_DIR_ENV

    progress = args.out / PROGRESS_DIR
    progress.mkdir(exist_ok=True)
    for stale in progress.iterdir():
        stale.unlink(missing_ok=True)
    os.environ[GRPO_VLLM_PROGRESS_DIR_ENV] = str(progress)  # the engines write their progress there (grpo_vllm._Progress)
    try:
        job = CrownJob.model_validate_json(args.job.read_text())
        work = args.work or args.out.parent / "work"
        run_job(job, args.out, work, token=os.environ.get(HF_TOKEN_ENV) or os.environ.get("HF_TOKEN"))
    except Exception as error:  # noqa: BLE001 - reported to the validator through FAILED
        (args.out / FAILED_FILE).write_text(f"{type(error).__name__}: {error}"[:4000])
        print(f"cascade_runner failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
