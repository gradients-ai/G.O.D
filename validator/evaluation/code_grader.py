"""The code grader: where a code task's generations are graded, outside the GPU pod (code_grading.py has the split).

A CodeGradingRunner takes a CodeGradingJob and returns its CodeGradingOutput, or raises. The one implementation,
DockerNetworkNoneRunner, starts evaluators/code_grading.py in a `docker run --network none` container on the host the
env names (validator/evaluation/constants.py, CODE_GRADER_*: a docker daemon, local or over ssh, and the CPUs each
container gets), with the job on stdin, so the test rows are never written on that host. code_grading_runner() is None
while no grader is configured; tests replace it.

grade_entry turns a repo's pod entry into what the pod would have written: a generation is graded into its
GrpoEvalSuccess dump, a failure string or evaluation-error entry passes as it is, and anything else, or any grading
failure, is an EvaluationInfraError: an evaluation error, never a miner's zero.
"""

import asyncio
import collections
import json
import os
import shlex
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from dataclasses import field
from typing import Protocol

import httpx

import core.constants.docker as docker_cst
import validator.evaluation.constants as vcst
from core.logging import get_logger
from core.models.dataset_models import GrpoDatasetType
from validator.evaluation.code_grading import CodeGenerationError
from validator.evaluation.code_grading import CodeGradingJob
from validator.evaluation.code_grading import CodeGradingOutput
from validator.evaluation.code_grading import check_generation
from validator.evaluation.code_grading import decode_generation
from validator.evaluation.code_grading import generation_records
from validator.evaluation.code_grading import grading_timeout_seconds
from validator.evaluation.code_grading import is_generation_entry
from validator.evaluation.code_grading import records_from_text
from validator.evaluation.errors import EvaluationInfraError
from validator.evaluation.errors import as_infra_error
from validator.evaluation.grpo_generation import GrpoEvalRow
from validator.evaluation.grpo_generation import rows_from_records
from validator.evaluation.grpo_scoring import GrpoEvalSuccess
from validator.evaluation.result_processing import is_evaluation_error_result
from validator.tasks.rewards.code_tests import REQUIRE_ISOLATION_ENV as CODE_REQUIRE_ISOLATION_ENV


logger = get_logger(__name__)

GRADER_COMMAND = ["python", "-m", "validator.evaluation.evaluators.code_grading"]
_STDERR_TAIL_CHARS = 4000


class CodeGraderNotConfigured(EvaluationInfraError):
    """No code grader is configured (SIDE_CODE_GRADER_BACKEND unset) or its configuration is invalid."""


class CodeGradingRunner(Protocol):
    cpus: int

    async def _stop(self, process: asyncio.subprocess.Process, name: str) -> None:
        """Kill the docker client and remove its container, which a killed client leaves running."""
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
        await self._remove(name)

    async def grade(self, job: CodeGradingJob) -> CodeGradingOutput: ...


def default_memory(cpus: int) -> str:
    """The grading container's memory limit when SIDE_CODE_GRADER_MEMORY is unset (constants.py, CODE_GRADER_MEMORY_*)."""
    return f"{vcst.CODE_GRADER_MEMORY_BASE_GB + vcst.CODE_GRADER_MEMORY_PER_CPU_GB * cpus}g"


# Containers this process runs at once on the grader host (each takes the host's CPUs it was given): one bound for the
# whole process, whatever event loop or thread asks (the side tournament grades each answers file piece on a loop of its
# own, several files at once), keyed by the configured concurrency. The slots are handed out first come, first served:
# a job that gives a slot back and asks again queues behind the jobs already waiting, so the files graded at once take
# turns job by job and one entrant's file never keeps the grader from the others.
class _Ticket:
    def __init__(self):
        self.granted = False
        self.event = threading.Event()


class FairSlots:
    """A bounded semaphore whose waiters are served in the order they asked (threading's is not), for any thread."""

    def __init__(self, count: int):
        self._count = count
        self._free = count
        self._lock = threading.Lock()
        self._queue: collections.deque[_Ticket] = collections.deque()

    def acquire(self, blocking: bool = True, timeout: float | None = None) -> bool:
        """As threading.Semaphore.acquire, in turn: a free slot is taken at once only when no one is waiting for one."""
        ticket = self.enqueue()
        if ticket.granted:
            return True
        if not blocking:
            return self.cancel(ticket)
        ticket.event.wait(timeout)
        return self.cancel(ticket)

    def enqueue(self) -> _Ticket:
        """A place in the queue; granted at once when a slot is free and no one waits before it."""
        ticket = _Ticket()
        with self._lock:
            if self._free > 0 and not self._queue:
                self._free -= 1
                ticket.granted = True
            else:
                self._queue.append(ticket)
        return ticket

    def cancel(self, ticket: _Ticket) -> bool:
        """Leave the queue: True when the ticket had been granted meanwhile (its slot is then the caller's to release)."""
        with self._lock:
            if ticket.granted:
                return True
            self._queue.remove(ticket)
            return False

    def release(self) -> None:
        with self._lock:
            if self._queue:
                ticket = self._queue.popleft()
                ticket.granted = True
                ticket.event.set()
                return
            if self._free >= self._count:
                raise ValueError("FairSlots released too many times")
            self._free += 1


_SLOTS: dict[int, FairSlots] = {}
_SLOTS_LOCK = threading.Lock()


def _slots(concurrency: int) -> FairSlots:
    concurrency = max(1, concurrency)
    with _SLOTS_LOCK:
        if concurrency not in _SLOTS:
            _SLOTS[concurrency] = FairSlots(concurrency)
        return _SLOTS[concurrency]


# How long the waiting thread blocks at a time before it looks whether its waiter gave up.
_SLOT_POLL_SECONDS = 0.25


class _HostSlot:
    """`async with _HostSlot(slots)`: hold one of the process-wide slots, waited for in turn in a thread so the loop runs
    on.

    The thread never blocks for good: it waits with a short timeout in a loop and stops once the waiter is abandoned.
    Whether a slot was handed to the waiter is decided under the slots' lock (FairSlots.cancel), so a waiter cancelled at
    any point (before its turn, after it but before the waiter resumed, or with the event loop closed right after) leaves
    no slot held: the abandoned waiter gives back a slot it was handed, and once it left the queue none is handed to it."""

    def __init__(self, slots: FairSlots, poll_seconds: float = _SLOT_POLL_SECONDS):
        self._slots = slots
        self._poll_seconds = poll_seconds

    async def __aenter__(self) -> None:
        ticket = self._slots.enqueue()
        if ticket.granted:
            return
        abandoned = threading.Event()

        def wait() -> None:
            while not ticket.event.wait(self._poll_seconds):
                if abandoned.is_set():
                    return

        try:
            await asyncio.to_thread(wait)
            if not ticket.granted:  # cannot happen: the event is set only with the grant
                raise RuntimeError("the grading slot wait ended without a slot")
        except BaseException:
            abandoned.set()
            if self._slots.cancel(ticket):
                self._slots.release()
            raise

    async def __aexit__(self, *exc) -> None:
        self._slots.release()


@dataclass
class DockerNetworkNoneRunner:
    """Grades in `docker run --network none` on docker_host (None: the local daemon): root in the container (so code_tests
    runs every program as a uid of its own), every capability dropped but the three that drop and kill need, no new
    privileges, an init to reap orphans, a pid limit, cpus CPUs, a memory limit (memory, or one from the CPUs), a
    read-only root filesystem with a sized tmpfs /tmp, an open-file limit and System V IPC off (constants.py,
    CODE_GRADER_*)."""

    cpus: int
    image: str = docker_cst.GRPO_EVALUATOR_DOCKER_IMAGE
    docker_host: str | None = None
    memory: str | None = None
    concurrency: int = 1
    docker_binary: str = "docker"
    start_slack_seconds: float = vcst.CODE_GRADING_START_SLACK_SECONDS
    # Extra environment of the docker CLI (tests); DOCKER_HOST comes from docker_host.
    cli_env: dict[str, str] = field(default_factory=dict)

    def container_flags(self) -> list[str]:
        """The `docker run` flags of a grading container (the red team runs its programs under the same ones)."""
        flags = [
            "--network", "none",
            "--user", "0:0",
            "--cap-drop", "ALL", "--cap-add", "SETUID", "--cap-add", "SETGID", "--cap-add", "KILL",
            "--security-opt", "no-new-privileges",
            "--init",
            "--pids-limit", str(vcst.CODE_GRADER_PIDS_LIMIT),
            "--cpus", str(self.cpus),
            "--memory", self.memory or default_memory(self.cpus),
            "--read-only",
            "--tmpfs", vcst.CODE_GRADER_TMPFS,
            "--ulimit", f"nofile={vcst.CODE_GRADER_NOFILE}:{vcst.CODE_GRADER_NOFILE}",
            "--ipc", "private",
        ]  # fmt: skip
        for sysctl in vcst.CODE_GRADER_SYSCTLS:
            flags += ["--sysctl", sysctl]
        return [*flags, "--env", f"{CODE_REQUIRE_ISOLATION_ENV}=1"]

    def run_command(self, name: str) -> list[str]:
        return [self.docker_binary, "run", "--rm", "-i", "--name", name, *self.container_flags(), self.image, *GRADER_COMMAND]

    def _env(self) -> dict[str, str]:
        env = {**os.environ, **self.cli_env}
        if self.docker_host:
            env["DOCKER_HOST"] = self.docker_host
        return env

    async def _remove(self, name: str) -> None:
        try:
            process = await asyncio.create_subprocess_exec(
                self.docker_binary, "rm", "-f", name,
                env=self._env(), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )  # fmt: skip
            await asyncio.wait_for(process.wait(), timeout=120)
        except (OSError, asyncio.TimeoutError) as e:
            logger.error(f"Code grader: could not remove container {name}: {e}")

    async def _stop(self, process: asyncio.subprocess.Process, name: str) -> None:
        """Kill the docker client and remove its container, which a killed client leaves running."""
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
        await self._remove(name)

    async def grade(self, job: CodeGradingJob) -> CodeGradingOutput:
        name = f"code-grade-{uuid.uuid4().hex[:16]}"
        timeout = job.grading_timeout_seconds + self.start_slack_seconds
        payload = job.model_dump_json().encode("utf-8")
        async with _HostSlot(_slots(self.concurrency)):
            held_from = time.monotonic()
            logger.info(
                f"Code grader: grading {job.repo} in {name} on {self.docker_host or 'the local daemon'} "
                f"({self.cpus} CPUs, bound {job.grading_timeout_seconds:.0f} s)"
            )
            try:
                process = await asyncio.create_subprocess_exec(
                    *self.run_command(name),
                    env=self._env(),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as e:
                raise EvaluationInfraError(f"Code grader: cannot start {shlex.quote(self.docker_binary)}: {e}") from e
            try:
                stdout, stderr = await asyncio.wait_for(process.communicate(payload), timeout=timeout)
            except asyncio.TimeoutError:
                await self._stop(process, name)
                raise EvaluationInfraError(f"Code grader: grading {job.repo} ran past {timeout:.0f} s; container removed")
            except BaseException:
                await self._stop(process, name)
                raise
            held_seconds = time.monotonic() - held_from
        tail = stderr.decode("utf-8", "replace")[-_STDERR_TAIL_CHARS:]
        if process.returncode != 0:
            raise EvaluationInfraError(f"Code grader: container for {job.repo} exited {process.returncode}: {tail}")
        try:
            output = CodeGradingOutput.model_validate_json(stdout)
        except ValueError as e:
            raise EvaluationInfraError(f"Code grader: unreadable output for {job.repo}: {e}; stderr: {tail}") from e
        return output.model_copy(update={"held_seconds": held_seconds})


def default_concurrency() -> int:
    """Grading containers at once when SIDE_CODE_GRADER_CONCURRENCY is unset: the final's field (stages.FINAL_FIELD), so
    the code evaluations of the final's models (the test set, never miners' answers files) are graded at the same time,
    one container each."""
    from validator.side_tournament import stages

    return stages.FINAL_FIELD


def configured_concurrency(environ: dict[str, str] | None = None) -> int:
    """SIDE_CODE_GRADER_CONCURRENCY, else default_concurrency(). CodeGraderNotConfigured when it is not an integer >= 1."""
    environ = os.environ if environ is None else environ
    raw = (environ.get(vcst.CODE_GRADER_CONCURRENCY_ENV) or "").strip()
    try:
        concurrency = int(raw) if raw else default_concurrency()
    except ValueError as e:
        raise CodeGraderNotConfigured(f"{vcst.CODE_GRADER_CONCURRENCY_ENV} is an integer: {e}") from e
    if concurrency < 1:
        raise CodeGraderNotConfigured(f"{vcst.CODE_GRADER_CONCURRENCY_ENV} must be at least 1")
    return concurrency


def runner_from_env(environ: dict[str, str] | None = None) -> CodeGradingRunner | None:
    """The configured runner, or None when SIDE_CODE_GRADER_BACKEND is unset. CodeGraderNotConfigured for a bad setting."""
    environ = os.environ if environ is None else environ
    backend = (environ.get(vcst.CODE_GRADER_BACKEND_ENV) or "").strip().lower()
    if not backend:
        return None
    if backend != vcst.CODE_GRADER_DOCKER_BACKEND:
        raise CodeGraderNotConfigured(f"{vcst.CODE_GRADER_BACKEND_ENV}={backend!r}: only {vcst.CODE_GRADER_DOCKER_BACKEND!r}")
    try:
        cpus = int(environ.get(vcst.CODE_GRADER_CPUS_ENV, ""))
    except ValueError as e:
        raise CodeGraderNotConfigured(f"{vcst.CODE_GRADER_CPUS_ENV} is an integer: {e}") from e
    if cpus < 1:
        raise CodeGraderNotConfigured(f"{vcst.CODE_GRADER_CPUS_ENV} must be at least 1")
    concurrency = configured_concurrency(environ)
    return DockerNetworkNoneRunner(
        cpus=cpus,
        image=environ.get(vcst.CODE_GRADER_IMAGE_ENV) or docker_cst.GRPO_EVALUATOR_DOCKER_IMAGE,
        docker_host=environ.get(vcst.CODE_GRADER_DOCKER_HOST_ENV) or None,
        memory=environ.get(vcst.CODE_GRADER_MEMORY_ENV) or None,
        concurrency=concurrency,
    )


def code_grading_runner() -> CodeGradingRunner:
    """The configured runner; CodeGraderNotConfigured when there is none (a code task then never starts a pod)."""
    runner = runner_from_env()
    if runner is None:
        raise CodeGraderNotConfigured(f"code tasks need a code grader and {vcst.CODE_GRADER_BACKEND_ENV} is unset")
    return runner


async def grade_entry(
    repo: str, entry: object, rows: list[GrpoEvalRow], dataset_type: GrpoDatasetType, runner: CodeGradingRunner
) -> object:
    """A repo's entry from a generate-only pod, as the graded pod would have written it (see the module docstring)."""
    if isinstance(entry, (str, BaseException)) or is_evaluation_error_result(entry):
        return entry
    if not is_generation_entry(entry):
        return EvaluationInfraError(f"The generate-only evaluator returned no generation for {repo}")
    try:
        generation = decode_generation(entry)
        check_generation(generation, repo, rows)
    except CodeGenerationError as e:
        return EvaluationInfraError(f"Code grading of {repo}: {e}")
    n_samples = sum(len(samples) for samples in generation.samples)
    job = CodeGradingJob(
        repo=repo,
        dataset_type=dataset_type,
        rows=rows,
        generation=generation,
        cpus=runner.cpus,
        grading_timeout_seconds=grading_timeout_seconds(n_samples, runner.cpus),
    )
    try:
        output = await runner.grade(job)
    except Exception as e:
        logger.error(f"Code grading of {repo} failed (evaluation error, not the miner's): {e}")
        return as_infra_error(e, f"Code grading of {repo} failed")
    if output.evaluation_error is not None or output.result is None:
        return EvaluationInfraError(f"Code grader could not grade {repo}: {output.evaluation_error or 'no result'}")
    try:
        return GrpoEvalSuccess.model_validate(output.result).model_dump()
    except ValueError as e:
        return EvaluationInfraError(f"Code grader returned an unreadable result for {repo}: {e}")


async def fetch_test_file(url: str) -> str:
    """The test file's text (presigned url: never logged, nor put in an error: httpx's messages hold the url)."""
    try:
        async with httpx.AsyncClient(timeout=300) as client:
            response = await client.get(url)
            response.raise_for_status()
    except httpx.HTTPStatusError as e:
        raise EvaluationInfraError(f"The test file could not be fetched: HTTP {e.response.status_code}") from None
    except httpx.HTTPError as e:
        raise EvaluationInfraError(f"The test file could not be fetched: {type(e).__name__}") from None
    return response.text


async def upload_generation_file(records: list[dict]) -> str:
    """Upload the prompt-only test file the pod generates from; its presigned url."""
    from core.constants.credentials import BUCKET_NAME
    from validator.tasks.details import upload_file_to_minio

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(records, handle, ensure_ascii=False)
        path = handle.name
    try:
        url = await upload_file_to_minio(path, BUCKET_NAME, f"code_generation/{uuid.uuid4().hex}.json")
    finally:
        os.remove(path)
    if not url:
        raise EvaluationInfraError("The prompt-only test file did not upload")
    return url.strip('"')


@dataclass
class CodeGenerationPlan:
    """A code task's eval, split: the full rows the grader reads, and the prompt-only file and type the pod reads."""

    rows: list[GrpoEvalRow]
    dataset_url: str
    dataset_type: GrpoDatasetType


async def plan_code_generation(dataset_url: str, dataset_type: GrpoDatasetType) -> CodeGenerationPlan:
    """Fetch the test file, read its rows as the evaluator would, upload the prompt-only file. Raises on any failure."""
    rows = rows_from_records(records_from_text(await fetch_test_file(dataset_url)), dataset_type)
    if not rows:
        raise ValueError("the test file has no rows")
    records, pod_dataset_type = generation_records(rows, dataset_type)
    return CodeGenerationPlan(rows=rows, dataset_url=await upload_generation_file(records), dataset_type=pod_dataset_type)


def _entry_key(repo: str, raw_result: dict) -> str | None:
    """Where the repo's entry is in its deployment's results file, as docker_evaluation collects it."""
    if repo in raw_result:
        return repo
    candidates = [key for key in raw_result if key != "model_params_count"]
    return candidates[0] if len(candidates) == 1 else None


async def grade_pod_results(
    models: list[str],
    repo_results: dict,
    rows: list[GrpoEvalRow],
    dataset_type: GrpoDatasetType,
    runner: CodeGradingRunner,
) -> None:
    """Replace each repo's entry in repo_results (repo -> its deployment's results file) with grade_entry's, in place."""
    targets = []
    for repo in models:
        raw_result = repo_results.get(repo)
        if isinstance(raw_result, dict):
            key = _entry_key(repo, raw_result)
            if key is not None:
                targets.append((raw_result, key, repo))
    graded = await asyncio.gather(
        *(grade_entry(repo, raw_result[key], rows, dataset_type, runner) for raw_result, key, repo in targets)
    )
    for (raw_result, key, _repo), entry in zip(targets, graded):
        raw_result[key] = entry
