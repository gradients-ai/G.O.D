"""The code grader's entrypoint: grades one repo's generation of a code task, in a `--network none` container.

Usage (code_grader.DockerNetworkNoneRunner starts it): python -m validator.evaluation.evaluators.code_grading
reads a code_grading.CodeGradingJob as JSON on stdin and writes a code_grading.CodeGradingOutput as JSON on stdout; its
logs, and anything a reward function prints, go to stderr.

The job's rows, expected outputs included, stay in this process's memory and its grading workers': they are never
written, nor put in an argument or the environment. Programs run as uids of their own (code_tests: one per running
program, from UID_BASE) in work directories no other program can find, so they cannot read this process's memory,
stdin or files, nor each other's. Before grading it checks it can drop a child to the pool's first uid, closes the
container's shared writable directories (/tmp, /var/tmp, /dev/shm: mode 755, when world-writable and root's), and sets
SIDE_CODE_REQUIRE_ISOLATION=1, so the reward refuses to grade unless the programs have no network (the container's own),
can write nowhere but their work dirs and can create no IPC object. Then as the pod would: the reward functions'
self-test on the full rows, grading in workers bounded by the job's grading_timeout_seconds, and
grpo_absolute.score_generation. Every failure is an evaluation_error, never a score; the container exits 0 whenever it
wrote its output.
"""

import logging
import os
import stat
import subprocess
import sys
import tempfile

from core.logging import get_logger
from validator.evaluation.code_grading import CodeGenerationError
from validator.evaluation.code_grading import CodeGradingJob
from validator.evaluation.code_grading import CodeGradingOutput
from validator.evaluation.code_grading import check_generation
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.grpo_generation import self_test_rows
from validator.evaluation.grpo_rewards import GradingChunk
from validator.evaluation.grpo_rewards import grade_in_workers
from validator.evaluation.grpo_scoring import GrpoEvalSuccess
from validator.tasks.rewards.code_tests import PARALLEL_ENV as CODE_PARALLEL_ENV
from validator.tasks.rewards.code_tests import REQUIRE_ISOLATION_ENV as CODE_REQUIRE_ISOLATION_ENV
from validator.tasks.rewards.code_tests import UID_BASE as CODE_UID_BASE


logger = get_logger(__name__)

PROGRAM_UID = CODE_UID_BASE
_DROP_CHECK = f"import os\nos.setgroups([]);os.setgid({PROGRAM_UID});os.setuid({PROGRAM_UID})\nprint(os.geteuid(),os.getegid())\n"
# Directories every user may write in a container, closed to the programs before grading. Only in a container: on a
# host they are shared with everything else, and the reward's isolation check then refuses to grade.
SHARED_DIRS = ("/tmp", "/var/tmp", "/dev/shm")


class GraderPreflightFailed(RuntimeError):
    """This container cannot grade safely: not root, or it cannot drop a program to a uid of its own."""


def close_shared_dirs(paths: tuple[str, ...] = SHARED_DIRS, in_container: bool | None = None) -> list[str]:
    """Make each world-writable directory of root's in paths (and the temp dir) mode 755; the ones changed. Read-only
    or missing ones are left. Nothing outside a container."""
    if in_container is None:
        in_container = os.path.exists("/.dockerenv")
    if not in_container:
        return []
    changed = []
    for path in dict.fromkeys([*paths, tempfile.gettempdir()]):
        try:
            info = os.lstat(path)
            if stat.S_ISDIR(info.st_mode) and info.st_uid == 0 and info.st_mode & 0o002:
                os.chmod(path, 0o755)
                changed.append(path)
        except OSError:
            pass
    return changed


def preflight() -> None:
    """GraderPreflightFailed unless this process is root and a child can drop to a program uid, so code_tests runs every
    program as a uid of its own (a program running as the grader could read its memory); then close_shared_dirs."""
    if os.geteuid() != 0:
        raise GraderPreflightFailed(f"the grader runs as uid {os.geteuid()}, not root: programs could not drop to their uids")
    check = subprocess.run([sys.executable, "-I", "-c", _DROP_CHECK], capture_output=True, text=True, timeout=60, env={})
    if check.returncode != 0 or check.stdout.split() != [str(PROGRAM_UID), str(PROGRAM_UID)]:
        raise GraderPreflightFailed(f"a child cannot drop to uid {PROGRAM_UID} here: {check.stderr.strip()[-300:]}")
    closed = close_shared_dirs()
    if closed:
        logger.info(f"Closed shared directories to the programs: {closed}")


def grade_job(job: CodeGradingJob) -> CodeGradingOutput:
    """The job's repo graded into its GrpoEvalSuccess dump, or the evaluation error that stopped it."""
    os.environ[CODE_REQUIRE_ISOLATION_ENV] = "1"
    try:
        check_generation(job.generation, job.repo, job.rows)
    except CodeGenerationError as e:
        return CodeGradingOutput(evaluation_error=str(e))
    dataset_type = job.dataset_type
    try:
        loaded = grpo_absolute.self_test(dataset_type.reward_functions, job.rows, dataset_type, processes=1)
    except grpo_absolute.GrpoSelfTestFailed as e:
        return CodeGradingOutput(evaluation_error=f"the grader's self-test failed: {e}")
    sample_rows = self_test_rows(job.rows)

    def grade(chunks: list[GradingChunk]) -> list[list[list[float]]]:
        processes = grpo_absolute.grading_processes(len(chunks), job.cpus)
        os.environ[CODE_PARALLEL_ENV] = str(grpo_absolute.code_programs_per_worker(job.cpus, processes))
        return grade_in_workers(
            dataset_type.reward_functions, sample_rows, chunks, processes, timeout_seconds=job.grading_timeout_seconds
        )

    try:
        entry = grpo_absolute.score_generation(
            job.repo, job.rows, dataset_type, loaded, job.generation.settings, job.generation.as_output(), grade
        )
    except Exception as e:  # GradingFailed, or our own fault: never the miner's
        logger.error(f"Grading {job.repo} failed: {e}", exc_info=True)
        return CodeGradingOutput(evaluation_error=f"{type(e).__name__}: {e}")
    if EVALUATION_ERROR_RESULT_KEY in entry:
        return CodeGradingOutput(evaluation_error=str(entry[EVALUATION_ERROR_RESULT_KEY]))
    return CodeGradingOutput(result=GrpoEvalSuccess.model_validate(entry).model_dump())


def main() -> None:
    # The output goes to the original stdout only; fd 1 becomes stderr for this process and every child.
    output_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    job = CodeGradingJob.model_validate_json(sys.stdin.buffer.read())
    try:
        preflight()
        output = grade_job(job)
    except Exception as e:
        logger.error(f"The code grader could not grade {job.repo}: {e}", exc_info=True)
        output = CodeGradingOutput(evaluation_error=f"{type(e).__name__}: {e}")
    with os.fdopen(output_fd, "w", encoding="utf-8") as out:
        out.write(output.model_dump_json())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    main()
