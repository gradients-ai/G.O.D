"""The Cascade crown benchmarks on a rented Lium node (lium.io, the Bittensor GPU marketplace): a minimal Lium client, an SSH
client for the node, and crown_benchmarks_step, which final.py runs before the crown (bcst.CROWN_RUNNER "lium").

Flow of one model (crown_benchmarks_step, one step per call, state in a side_benchmarks status row, CROWN_STATUS_BENCHMARK;
the finalist, and the boss when it has no stored vector from any tournament). The run itself is a background run
(benchmark_jobs): a step starts and polls it and never waits on it.
  1. A CrownJob (ops/tools/benchmarks/cascade_runner.py) for the finalist on every crown benchmark with a GRPO gate set
     (bcst.CROWN_SAMPLES_PER_ITEM samples per item, the eval path's decoding), pinned to its hub revision and the hub's
     hash of every weight file; the job is also written to the content-service bucket (bucket_prefix).
  2. With LIUM_API_KEY (and the price limit CASCADE_LIUM_MAX_USD_PER_HOUR, the spend alert CASCADE_LIUM_MAX_USD and the
     ssh key CASCADE_LIUM_SSH_KEY) set: run_job_on_lium rents the cheapest free secure node priced within the limit (none:
     refused, SpendCapExceeded), or re-attaches to the job's own pod when one is up (the pod is named after the job, so a
     validator restart picks its run up again), starts the public runner there in the background with no secret (no
     token, no env: ensure_models_public first makes sure every model it downloads is public), waits for it to exit and
     reads back its results file (at most LIUM_RESULTS_MAX_BYTES), which goes to the bucket first, so a grading or
     Runpod failure after it is retried from there and never rents again. A failed run is counted in the status row
     (lium_failures: a restart keeps it) and retried after a backoff (gates.retry_delay_s). Without a key (or after
     LIUM_ATTEMPTS failed runs) the final parks and the operators are alerted: status AWAITING_BENCHMARKS, until someone
     runs the runner on the job file and uploads results.json next to it (or calls resume_from_bucket with another path),
     or an operator retries (final_operator retry, reset_crown_status).
  3. The validator grades the raw generations itself (code_grader.grade_entry, the code grader's --network none container,
     as the eval path's generate-only runs), then re-runs a random slice of CROWN_VERIFY_ITEMS items per benchmark, drawn
     here after the results arrived, on Runpod through the existing eval launch path (sharded_eval.run_sharded_grpo_eval).
     slice_agrees fails (beyond the tolerance in ops/tools/benchmarks/constants.py, CROWN_VERIFY_*): status BENCHMARKS_HELD
     and the final waits for a person. It agrees: the vectors are stored under the gate keys and the model label, where
     gates.run_round_gates finds them and does not evaluate the finalist again.

Lium publishes no OpenAPI spec; the calls mirror its official SDK (pypi lium.io / lium-sdk, github.com/Datura-ai/lium,
lium/sdk/client.py): base https://lium.io/api, the key in the X-API-KEY header.

  GET    /executors                          rentable nodes: price_per_gpu (USD per GPU-hour), gpu_count, tier
                                             (spot | flex | secure), machine_name, specs
  GET    /executors/default-docker-image     the node's default image (gpu_model, driver_version); GET /templates
  POST   /executors/{id}/rent                rent a node -> {"id" | "pod_id": ...}; termination_hours is Lium's own
                                             backstop: it removes the pod after that many hours (set to the most,
                                             MAX_TERMINATION_HOURS)
  GET    /pods                               our pods: status, ssh_connect_cmd ("ssh root@ip -p N"), price
  POST   /pods/{id}/schedule-removal         {"removal_scheduled_at": ISO 8601}: a second server-side backstop
  DELETE /pods/{id}                          terminate

Only secure-tier nodes are rented (SECURE_TIER: flex may migrate between GPUs, spot can be reclaimed). The node's host can
read what runs on it (the weights, the prompts); it cannot change what the validator grades without the Runpod slice
noticing (slice_agrees), nor the TB2 rewards it reports without the second node's slice noticing (gates TB2 verification,
LiumTB2Runner.verify: another executor and another host). Everything read from a node is capped (SshBox._exec:
LIUM_OUTPUT_MAX_BYTES, LIUM_RESULTS_MAX_BYTES, LIUM_STDERR_MAX_BYTES), and its ssh target must be a plain user, host and
port (valid_ssh_target).

No wall-clock limit ends a benchmark run (WanderingWeights 2027-01-01: "dont ever stop the benchmarks before they are
done"). A rental (lium_rental) ends only when its run finished (results fetched, or the runner reported a failure) or the
run is dead: the runner's process exited without results, or the node stayed unreachable for tb2_box.BOX_UNREACHABLE_S in
a row (tb2_box.wait_for_background, a liveness check, not a duration cap). Then the pod is deleted. Timeouts stay only
for getting a node up (LIUM_BOOT_TIMEOUT_S, LIUM_SETUP_TIMEOUT_S: a node that never boots runs no benchmark; the next
attempt rents another) and for reading results back (LIUM_FETCH_TIMEOUT_S). Lium's own backstops (termination_hours,
schedule-removal) are set to MAX_TERMINATION_HOURS, the most Lium allows, so they never end a live run. A validator that is
stopped while a run is live leaves the pod up (cancellation does not delete it); the next run of the same job re-attaches
to it by name.

Spend: CASCADE_LIUM_MAX_USD_PER_HOUR is a price limit for choosing a node (the whole node's USD per hour). A run's length
is not known in advance, so nothing is priced over a duration and nothing is stopped for its cost: CASCADE_LIUM_MAX_USD is
an alert. While a rental is held, watch_spend alerts the operators (the log and DISCORD_WEBHOOK) each time its spend
(price x hours held) passes another multiple of it. Only the operators end a rental for its cost.
"""

import asyncio
import fnmatch
import hashlib
import json
import math
import os
import random
import re
import shlex
import signal
import tempfile
import time
import urllib.parse
from collections.abc import AsyncIterator
from collections.abc import Awaitable
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone

import httpx
from pydantic import BaseModel

import validator.db.sql.side_tournament as side_sql
from core.logging import get_logger
from ops.tools.benchmarks import constants as bcst
from ops.tools.benchmarks import tb2_box
from ops.tools.benchmarks.cascade_runner import DONE_FILE
from ops.tools.benchmarks.cascade_runner import FAILED_FILE
from ops.tools.benchmarks.cascade_runner import RESULTS_FILE
from ops.tools.benchmarks.cascade_runner import CrownJob
from ops.tools.benchmarks.cascade_runner import FileHash
from ops.tools.benchmarks.cascade_runner import JobBenchmark
from ops.tools.benchmarks.cascade_runner import JobModel
from ops.tools.benchmarks.cascade_runner import job_sha256
from ops.tools.benchmarks.cascade_runner import output_name
from ops.tools.benchmarks.tb2_box import BoxResult
from validator.evaluation import code_grader
from validator.evaluation.code_grading import CodeGeneration
from validator.evaluation.code_grading import CodeGenerationError
from validator.evaluation.code_grading import check_generation
from validator.evaluation.code_grading import encode_generation
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.grpo_generation import rows_from_records
from validator.evaluation.grpo_scoring import canonical_settings_json
from validator.side_tournament import evals
from validator.side_tournament import gates
from validator.side_tournament import sharded_eval
from validator.side_tournament import stages
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN


logger = get_logger(__name__)

LIUM_API_BASE = "https://lium.io/api"
SECURE_TIER = "secure"
LIUM_TIMEOUT_S = 60  # one API call
POD_RUNNING = "RUNNING"
# The most Lium allows for termination_hours (30 days): its own backstop, and the schedule-removal backstop, are set to it
# so that neither ends a live benchmark run.
MAX_TERMINATION_HOURS = 720
# A pod whose status is one of these is not a live rental (live_cascade_pods).
POD_ENDED = ("STOPPED", "TERMINATED", "DELETED", "FAILED")
# Every pod the Cascade tournament rents is named with this prefix (crown_pod_name, tb2_pod_name).
POD_NAME_PREFIX = "cascade-"


class LiumError(RuntimeError):
    pass


class Executor(BaseModel):
    id: str
    machine_name: str = ""
    gpu_count: int = 1
    available_gpu_count: int | None = None
    price_per_gpu: float = 0.0
    tier: str | None = None
    specs: dict | None = None

    @property
    def price_per_hour(self) -> float:
        return self.price_per_gpu * self.gpu_count

    @property
    def gpu_model(self) -> str:
        details = ((self.specs or {}).get("gpu") or {}).get("details") or []
        return details[0].get("name", "") if details and isinstance(details[0], dict) else ""

    @property
    def driver_version(self) -> str:
        return ((self.specs or {}).get("gpu") or {}).get("driver", "")


# Strict patterns for the ssh target from Lium's API (S11): nothing that ssh could read as an option or another target.
SSH_USER_RE = re.compile(r"[a-z_][a-z0-9_-]{0,31}")
SSH_HOST_RE = re.compile(r"(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?|\[?[0-9A-Fa-f:.]+\]?")


def valid_ssh_target(user: str, host: str, port: int) -> bool:
    """user a plain login name, host a hostname or an IP address (letters, digits, '.', '-', ':' only; never a leading
    '-'), port 1-65535."""
    return bool(SSH_USER_RE.fullmatch(user)) and bool(SSH_HOST_RE.fullmatch(host)) and 0 < port < 65536


class Pod(BaseModel):
    id: str
    pod_name: str = ""
    status: str = ""
    price: float | None = None
    ssh_connect_cmd: str | None = None
    executor_id: str | None = None  # the node rented (set at rent; Lium's pod listing may carry it as executor.id)
    executor: dict | None = None

    def node_id(self) -> str | None:
        return self.executor_id or ((self.executor or {}).get("id") if isinstance(self.executor, dict) else None)

    def ssh_target(self) -> tuple[str, str, int] | None:
        """(user, host, port) from "ssh user@host [-p N]"; None when absent, behind a jump host, or not a strict plain
        user, host and numeric port (valid_ssh_target)."""
        if not self.ssh_connect_cmd:
            return None
        try:
            parts = shlex.split(self.ssh_connect_cmd)
        except ValueError:
            return None
        if not parts or parts[0] != "ssh" or "-J" in parts:
            return None
        parts = parts[1:]
        # Only "user@host", "user@host -p N" or "-p N user@host": anything else (another option, a command) is refused.
        if len(parts) == 1:
            target, port_text = parts[0], "22"
        elif len(parts) == 3 and parts[1] == "-p":
            target, port_text = parts[0], parts[2]
        elif len(parts) == 3 and parts[0] == "-p":
            target, port_text = parts[2], parts[1]
        else:
            return None
        if "@" not in target or not port_text.isdigit():
            return None
        port = int(port_text)
        user, host = target.split("@", 1)
        if not valid_ssh_target(user, host, port):
            logger.error(f"Lium pod {self.id}: refusing the ssh target {self.ssh_connect_cmd[:100]!r}")
            return None
        return user, host, port


def _iso(unix: float) -> str:
    return datetime.fromtimestamp(unix, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LiumClient:
    """Lium's REST API. transport: an httpx transport for tests (httpx.MockTransport)."""

    def __init__(self, api_key: str, base_url: str = LIUM_API_BASE, transport: httpx.AsyncBaseTransport | None = None):
        self._headers = {"X-API-KEY": api_key, "Accept": "application/json"}
        self._base_url = base_url
        self._transport = transport

    async def _request(self, method: str, path: str, **kwargs):
        async with httpx.AsyncClient(
            base_url=self._base_url, headers=self._headers, timeout=LIUM_TIMEOUT_S, transport=self._transport
        ) as client:
            response = await client.request(method, path, **kwargs)
        if response.status_code >= 400:
            raise LiumError(f"Lium {method} {path} -> {response.status_code}: {response.text[:300]}")
        return response.json() if response.content else {}

    async def executors(self) -> list[Executor]:
        return [Executor.model_validate(item) for item in await self._request("GET", "/executors")]

    async def pods(self) -> list[Pod]:
        return [Pod.model_validate(item) for item in await self._request("GET", "/pods")]

    async def pod(self, pod_id: str) -> Pod | None:
        return next((pod for pod in await self.pods() if pod.id == pod_id), None)

    async def template_for(self, executor: Executor) -> str:
        """The node's default image template, pytorch first (as the SDK's default_docker_template)."""
        images = await self._request(
            "GET",
            "/executors/default-docker-image",
            params={"gpu_model": executor.gpu_model, "driver_version": executor.driver_version},
        )
        images = sorted(images or [], key=lambda image: "pytorch" not in (image.get("docker_image") or "").lower())
        templates = await self._request("GET", "/templates")
        for image in images:
            for template in templates:
                if (template.get("docker_image"), template.get("docker_image_tag")) == (
                    image.get("docker_image"),
                    image.get("docker_image_tag"),
                ):
                    return str(template["id"])
        official = [t for t in templates if not t.get("user_id") and "pytorch" in (t.get("docker_image") or "").lower()]
        if official:
            return str(official[0]["id"])
        raise LiumError("no Lium template for this node")

    async def rent(self, executor: Executor, name: str, public_key: str, termination_hours: int) -> str:
        """Rent the node; the pod id. termination_hours: Lium removes the pod after that long whatever happens."""
        payload = {
            "pod_name": name,
            "template_id": await self.template_for(executor),
            "user_public_key": [public_key.strip()],
            "initial_port_count": 1,
            "enable_jupyter": False,
            "gpu_count": executor.gpu_count,
            "termination_hours": max(1, min(MAX_TERMINATION_HOURS, int(termination_hours))),
        }
        response = await self._request("POST", f"/executors/{executor.id}/rent", json=payload)
        pod_id = (response.get("id") or response.get("pod_id")) if isinstance(response, dict) else None
        if not pod_id:
            raise LiumError("Lium rent returned no pod id")
        return str(pod_id)

    async def schedule_removal(self, pod_id: str, at_unix: float) -> None:
        await self._request("POST", f"/pods/{pod_id}/schedule-removal", json={"removal_scheduled_at": _iso(at_unix)})

    async def delete(self, pod_id: str) -> None:
        await self._request("DELETE", f"/pods/{pod_id}")


def cheapest_secure_node(
    executors: list[Executor], gpu_type: str, gpu_count: int, max_usd_per_hour: float, exclude: tuple[str, ...] = ()
) -> Executor | None:
    """The cheapest free secure node with gpu_count GPUs of gpu_type whose price (the whole node, USD per hour) is within
    max_usd_per_hour, other than the executors in exclude."""
    fits = [
        e
        for e in executors
        if e.tier == SECURE_TIER
        and e.id not in exclude
        and gpu_type.upper() in e.machine_name.upper()
        and e.gpu_count == gpu_count
        and (e.available_gpu_count is None or e.available_gpu_count >= e.gpu_count)
        and e.price_per_hour > 0
        and e.price_per_hour <= max_usd_per_hour
    ]
    return min(fits, key=lambda e: e.price_per_hour) if fits else None


class SshBox:
    """tb2_box.BoxClient over the OpenSSH client: one bash script per call, as root on the node. The script (with env
    exported at its top) goes on stdin, so secrets never appear in a command line or a log."""

    def __init__(self, user: str, host: str, port: int, key_path: str):
        self.user, self.host, self.port, self.key_path = user, host, port, key_path
        self._known_hosts = os.path.join(tempfile.gettempdir(), f"cascade-lium-known-hosts-{host}-{port}")

    def _argv(self) -> list[str]:
        return [
            "ssh",
            "-i",
            self.key_path,
            "-p",
            str(self.port),
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={self._known_hosts}",
            "-o",
            "ConnectTimeout=20",
            f"{self.user}@{self.host}",
            "bash -s",
        ]

    async def run(
        self, command: str, *, timeout_s: float, env: dict[str, str] | None = None, max_output_bytes: int | None = None
    ) -> BoxResult:
        exports = "".join(f"export {name}={shlex.quote(value)}\n" for name, value in (env or {}).items())
        return await self._exec(exports + command, timeout_s, max_output_bytes)

    async def put_text(self, path: str, content: str, *, timeout_s: float = 300) -> None:
        """Write content to path on the node (through the script itself: a quoted here-document)."""
        marker = "CASCADE_EOF_7f3a9c"
        if marker in content:
            raise ValueError("the content holds the here-document marker")
        script = (
            f"mkdir -p {shlex.quote(os.path.dirname(path) or '.')}\ncat > {shlex.quote(path)} <<'{marker}'\n{content}\n{marker}\n"
        )
        result = await self._exec(script, timeout_s)
        if result.exit_code != 0:
            raise LiumError(f"could not write {path} on the node: {result.stderr[-300:]}")

    async def _exec(self, script: str, timeout_s: float, max_output_bytes: int | None = None) -> BoxResult:
        """Run the script; stdout is read up to max_output_bytes (default LIUM_OUTPUT_MAX_BYTES: a node that sends more is
        cut off and the call fails, so a hostile node cannot fill the validator's memory), stderr keeps only its last
        LIUM_STDERR_MAX_BYTES."""
        cap = LIUM_OUTPUT_MAX_BYTES if max_output_bytes is None else max_output_bytes
        process = await asyncio.create_subprocess_exec(
            *self._argv(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # its own process group: a kill reaches anything it started
        )

        async def feed() -> None:
            try:
                process.stdin.write(script.encode())
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                process.stdin.close()

        tasks = [
            asyncio.ensure_future(read_capped(process.stdout, cap)),
            asyncio.ensure_future(read_tail(process.stderr, LIUM_STDERR_MAX_BYTES)),
            asyncio.ensure_future(feed()),
        ]
        try:
            stdout, stderr, _ = await asyncio.wait_for(asyncio.gather(*tasks), timeout=timeout_s)
            await process.wait()
        except (asyncio.TimeoutError, OutputTooLarge) as error:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # read what is left and drop it: a paused pipe never sees its end, and wait() waits for it
            await asyncio.wait_for(asyncio.gather(read_tail(process.stdout, 1), read_tail(process.stderr, 1)), 60)
            await process.wait()
            if isinstance(error, OutputTooLarge):
                raise LiumError(f"ssh to {self.host}:{self.port}: {error}") from None
            raise LiumError(f"ssh to {self.host}:{self.port} timed out after {timeout_s} s") from None
        if process.returncode == 255:  # ssh's own failure (connection), not the script's
            raise LiumError(f"ssh to {self.host}:{self.port} failed: {stderr.decode(errors='replace')[-300:]}")
        return BoxResult(process.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace"))


class OutputTooLarge(RuntimeError):
    pass


async def read_capped(stream, cap: int, chunk: int = 1 << 16) -> bytes:
    """Everything the stream gives, or OutputTooLarge once it passes cap bytes."""
    parts, total = [], 0
    while True:
        data = await stream.read(chunk)
        if not data:
            return b"".join(parts)
        total += len(data)
        if total > cap:
            raise OutputTooLarge(f"the node sent more than {cap} bytes of output")
        parts.append(data)


async def read_tail(stream, keep: int, chunk: int = 1 << 16) -> bytes:
    """The last keep bytes of the stream (the rest is read and dropped)."""
    tail = b""
    while True:
        data = await stream.read(chunk)
        if not data:
            return tail
        tail = (tail + data)[-keep:]


# --- The crown benchmarks on Lium ---------------------------------------------------------------------------------------

LIUM_API_KEY_ENV = "LIUM_API_KEY"
# The price limit for choosing a node, in USD per hour for the whole node (LIUM_GPU_COUNT GPUs): only a node priced within
# it is rented. Unset, not a number or <= 0: nothing is rented (the final parks).
LIUM_MAX_USD_PER_HOUR_ENV = "CASCADE_LIUM_MAX_USD_PER_HOUR"
# The spend alert of one rental, in USD: each time a held rental's spend (price x hours held) passes another multiple of
# it, the operators are alerted (watch_spend). An alert, never a stop. Unset, not a number or <= 0: nothing is rented.
LIUM_MAX_USD_ENV = "CASCADE_LIUM_MAX_USD"
# Path of the private ssh key the validator reaches the node with; <path>.pub is given to Lium at rent.
LIUM_SSH_KEY_ENV = "CASCADE_LIUM_SSH_KEY"
# Where the spend alerts go besides the log (the validator's own webhook, validator/app/config.py).
DISCORD_WEBHOOK_ENV = "DISCORD_WEBHOOK"
# Bot defaults: the node the runner asks for (one vLLM engine per GPU).
LIUM_GPU_TYPE = "H100"
LIUM_GPU_COUNT = 4
# Timeouts (bot defaults) for getting a node up and for reading results back, never for a running benchmark: a node that
# is not up in time runs nothing yet, and the next attempt rents another.
LIUM_BOOT_TIMEOUT_S = 20 * 60  # rent -> the pod RUNNING with an ssh command
LIUM_SETUP_TIMEOUT_S = 45 * 60  # clone + pip install on the node
LIUM_FETCH_TIMEOUT_S = 15 * 60  # reading the results file back, once the runner exited
# What the validator reads from a node (SshBox._exec), so a hostile node cannot fill its memory. Bot defaults: any command's
# stdout at most LIUM_OUTPUT_MAX_BYTES (TB2's collect of one Harbor job is far below it), the crown runner's results file
# at most LIUM_RESULTS_MAX_BYTES (est. well above an honest file: the generations of every crown item and sample), and
# only the last LIUM_STDERR_MAX_BYTES of stderr are kept.
LIUM_OUTPUT_MAX_BYTES = 64 << 20
LIUM_RESULTS_MAX_BYTES = 512 << 20
LIUM_STDERR_MAX_BYTES = 1 << 20
# Bot estimate of one crown run, rent to delete, for the final's time budget alert only (driver.final_stage_hours).
LIUM_RUN_ESTIMATE_S = LIUM_BOOT_TIMEOUT_S + LIUM_SETUP_TIMEOUT_S + bcst.CROWN_GENERATION_ESTIMATE_S + LIUM_FETCH_TIMEOUT_S
LIUM_BOOT_POLL_S = 15
LIUM_DELETE_ATTEMPTS = 3
LIUM_SPEND_CHECK_S = 10 * 60  # how often a held rental's spend is checked (watch_spend)
# A finalist whose Lium run failed (or died) this many times in this validator process parks (AWAITING_BENCHMARKS).
LIUM_ATTEMPTS = 2
# The public runner's source on the node: the repo, and the ref (env CASCADE_RUNNER_REF, default main).
RUNNER_REPO_URL = "https://github.com/gradients-ai/G.O.D"
RUNNER_REF_ENV = "CASCADE_RUNNER_REF"
NODE_WORK_DIR = "/root/cascade"
# The runner's background process on the node: started once (RUNNER_LAUNCHED), its pid and, when it exits, its exit code.
RUNNER_LAUNCHED = f"{NODE_WORK_DIR}/runner.launched"
RUNNER_PID = f"{NODE_WORK_DIR}/runner.pid"
RUNNER_EXIT = f"{NODE_WORK_DIR}/runner.exit"
RUNNER_LOG = f"{NODE_WORK_DIR}/runner.log"
# The node gets no secret: no Hugging Face token, no environment of the validator. Every model it downloads (the
# finalist's, the original model's tokenizer) must be readable anonymously at the pinned revision; a finalist repo of the
# tournament org (RAYONLABS_HF_USERNAME) is made public from the validator before the rental (ensure_models_public).

# The weight files a job pins by hash (the runner downloads exactly these).
WEIGHT_FILE_PATTERNS = ("config.json", "generation_config.json", "*.safetensors", "*.safetensors.index.json")

# The status row of a finalist's crown run: side_benchmarks (round_number = the final, hotkey = the model label).
CROWN_STATUS_BENCHMARK = "crown_runner"
AWAITING_BENCHMARKS = "awaiting_benchmarks"  # parked: results are handed back through the bucket
BENCHMARKS_HELD = "benchmarks_held"  # the Runpod slice disagreed: a person decides
BENCHMARKS_DONE = "benchmarks_done"  # graded, checked and stored
# The content-service bucket's prefix of the crown jobs: <prefix><tournament>/<label hash>/{job.json, results.json}.
BUCKET_PREFIX = "side/crown_benchmarks/"
JOB_OBJECT = "job.json"
VERIFY_LABEL_PREFIX = "crown-verify:"


class SpendCapExceeded(LiumError):
    """No secure node is priced within the price limit: nothing was rented."""


class CrownResultsError(RuntimeError):
    """A results file that cannot be used: another job, a missing or malformed generation, a grading failure."""


@dataclass(frozen=True)
class LiumConfig:
    api_key: str
    max_usd_per_hour: float  # the price limit for choosing a node
    alert_usd: float  # the spend alert of one rental (an alert, never a stop)
    ssh_key_path: str
    discord_url: str | None = None


def _positive_usd(environ: dict[str, str], name: str) -> float | None:
    try:
        value = float(environ.get(name) or "")
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def lium_config(environ: dict[str, str] | None = None) -> LiumConfig | None:
    """The validator's Lium settings, or None (the final parks) without a key, a positive price limit and spend alert, or
    an ssh key."""
    environ = os.environ if environ is None else environ
    api_key = (environ.get(LIUM_API_KEY_ENV) or "").strip()
    if not api_key:
        return None
    max_usd_per_hour = _positive_usd(environ, LIUM_MAX_USD_PER_HOUR_ENV)
    alert_usd = _positive_usd(environ, LIUM_MAX_USD_ENV)
    if max_usd_per_hour is None or alert_usd is None:
        logger.error(
            f"{LIUM_API_KEY_ENV} is set but {LIUM_MAX_USD_PER_HOUR_ENV} (the price limit) or {LIUM_MAX_USD_ENV} (the spend "
            "alert) is not a positive USD amount: nothing is rented"
        )
        return None
    key_path = (environ.get(LIUM_SSH_KEY_ENV) or "").strip()
    if not key_path or not os.path.isfile(key_path) or not os.path.isfile(key_path + ".pub"):
        logger.error(f"{LIUM_API_KEY_ENV} is set but {LIUM_SSH_KEY_ENV} names no key pair: nothing is rented")
        return None
    discord_url = (environ.get(DISCORD_WEBHOOK_ENV) or "").strip() or None
    return LiumConfig(api_key, max_usd_per_hour, alert_usd, key_path, discord_url)


async def rent_within_cap(
    client: LiumClient, max_usd_per_hour: float, name: str, public_key: str, exclude: tuple[str, ...] = ()
) -> tuple[Executor, str]:
    """Rent the cheapest free secure LIUM_GPU_COUNT x LIUM_GPU_TYPE node priced within max_usd_per_hour, other than the
    executors in exclude; (node, pod id). Lium's termination_hours backstop is MAX_TERMINATION_HOURS. SpendCapExceeded when
    no such node is within the limit (nothing rented), LiumError when there is none at all."""
    executors = await client.executors()
    node = cheapest_secure_node(executors, LIUM_GPU_TYPE, LIUM_GPU_COUNT, max_usd_per_hour, exclude)
    if node is None:
        over = cheapest_secure_node(executors, LIUM_GPU_TYPE, LIUM_GPU_COUNT, float("inf"), exclude)
        if over is not None:
            raise SpendCapExceeded(
                f"the cheapest secure {LIUM_GPU_COUNT}x {LIUM_GPU_TYPE} costs ${over.price_per_hour:.2f}/h, above the "
                f"${max_usd_per_hour:.2f}/h price limit"
            )
        raise LiumError(f"no free secure {LIUM_GPU_COUNT}x {LIUM_GPU_TYPE} node on Lium")
    if node.price_per_hour > max_usd_per_hour:  # cheapest_secure_node's own check, kept here next to the rent
        raise SpendCapExceeded(f"node {node.id} over the ${max_usd_per_hour:.2f}/h price limit")
    pod_id = await client.rent(node, name, public_key, MAX_TERMINATION_HOURS)
    logger.info(f"Rented Lium node {node.id} ({node.machine_name}, ${node.price_per_hour:.2f}/h) as pod {pod_id}")
    return node, pod_id


async def wait_running(client: LiumClient, pod_id: str, timeout_s: float, poll_s: float = LIUM_BOOT_POLL_S) -> Pod:
    """Boot: the pod RUNNING with an ssh command within timeout_s, else LiumError (a node that never boots)."""
    deadline = time.monotonic() + timeout_s
    while True:
        pod = await client.pod(pod_id)
        if pod is not None and pod.status.upper() == POD_RUNNING and pod.ssh_target() is not None:
            return pod
        if time.monotonic() >= deadline:
            raise LiumError(f"pod {pod_id} not running after {timeout_s:.0f} s (status {pod.status if pod else 'gone'})")
        await asyncio.sleep(poll_s)


async def delete_pod(client: LiumClient, pod_id: str) -> bool:
    """Delete the pod, retried; False (logged, Lium's termination_hours still removes it) when every try failed."""
    for attempt in range(1, LIUM_DELETE_ATTEMPTS + 1):
        try:
            await client.delete(pod_id)
            logger.info(f"Deleted Lium pod {pod_id}")
            return True
        except Exception as error:  # noqa: BLE001 - retried, then left to Lium's backstop
            logger.error(f"Deleting Lium pod {pod_id} failed ({attempt}/{LIUM_DELETE_ATTEMPTS}): {error}")
    return False


def _pod_live(pod: Pod) -> bool:
    return pod.pod_name.startswith(POD_NAME_PREFIX) and pod.status.upper() not in POD_ENDED


async def live_cascade_pods(environ: dict[str, str] | None = None, client: LiumClient | None = None) -> list[Pod]:
    """Every live pod the Cascade tournament rented (named POD_NAME_PREFIX...). Empty without LIUM_API_KEY (nothing can be
    rented then); raises when Lium cannot be asked (the caller must not take that as "none")."""
    environ = os.environ if environ is None else environ
    if client is None:
        api_key = (environ.get(LIUM_API_KEY_ENV) or "").strip()
        if not api_key:
            return []
        client = LiumClient(api_key)
    return [pod for pod in await client.pods() if _pod_live(pod)]


async def alert_operators(cfg: LiumConfig, message: str) -> None:
    """Log the message and send it to the validator's webhook when one is set (a failed send is only logged)."""
    logger.error(message)
    if not cfg.discord_url:
        return
    from validator.tournament.notifications import send_to_discord

    try:
        await send_to_discord(cfg.discord_url, message)
    except Exception as error:  # noqa: BLE001 - the log line is the record
        logger.error(f"Failed to send the Lium spend alert: {error}")


def spend_level(price_per_hour: float, held_s: float, alert_usd: float) -> int:
    """How many multiples of the spend alert a rental held for held_s at price_per_hour has passed."""
    return int(price_per_hour * held_s / 3600 // alert_usd) if alert_usd > 0 else 0


async def watch_spend(
    cfg: LiumConfig,
    pod_id: str,
    what: str,
    price_per_hour: float,
    started: float,
    check_s: float = LIUM_SPEND_CHECK_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Until cancelled: alert the operators each time the rental's spend passes another multiple of cfg.alert_usd. Never
    stops the rental: only an operator does, for its cost."""
    alerted = 0
    while True:
        await sleep(check_s)
        held_s = clock() - started
        level = spend_level(price_per_hour, held_s, cfg.alert_usd)
        if level > alerted:
            alerted = level
            await alert_operators(
                cfg,
                f"Lium pod {pod_id} ({what}): ${price_per_hour * held_s / 3600:.2f} spent over {held_s / 3600:.1f} h, past "
                f"{level} x the ${cfg.alert_usd:.2f} spend alert ({LIUM_MAX_USD_ENV}). The benchmark keeps running; delete "
                f"the pod on Lium to stop it.",
            )


@asynccontextmanager
async def lium_rental(
    client: LiumClient,
    cfg: LiumConfig,
    name: str,
    what: str,
    poll_s: float = LIUM_BOOT_POLL_S,
    exclude: dict | None = None,
) -> AsyncIterator[Pod]:
    """A running pod named name: the live pod of that name when there is one (re-attached: its run goes on), else the
    cheapest node within the price limit, rented. Its spend is watched (watch_spend) while it is held. The pod is deleted
    when the body ends, done or failed; not when the body is cancelled (the validator stopping): a live run is left up for
    the next run of the same name to re-attach to. exclude: a node ({executor_id, host}) this pod must not be: that
    executor is never rented, and a pod on that host is refused (deleted, LiumError)."""
    exclude = exclude or {}
    rented_executor = None
    existing = next((pod for pod in await client.pods() if pod.pod_name == name and _pod_live(pod)), None)
    if existing is not None:
        pod_id, price = existing.id, existing.price
        logger.info(f"Lium pod {pod_id} ({name}) is up: re-attached")
    else:
        with open(cfg.ssh_key_path + ".pub") as handle:
            public_key = handle.read()
        skip = tuple(value for value in (exclude.get("executor_id"),) if value)
        node, pod_id = await rent_within_cap(client, cfg.max_usd_per_hour, name, public_key, skip)
        price, rented_executor = node.price_per_hour, node.id
        try:
            await client.schedule_removal(pod_id, time.time() + MAX_TERMINATION_HOURS * 3600)
        except Exception as error:  # noqa: BLE001 - a backstop only: termination_hours still removes the pod
            logger.warning(f"Lium pod {pod_id}: schedule-removal failed: {error}")
    watch = None
    if price:
        watch = asyncio.create_task(watch_spend(cfg, pod_id, what, float(price), time.monotonic()))
    else:
        logger.warning(f"Lium pod {pod_id} ({name}): no price known, its spend is not watched")
    try:
        pod = await wait_running(client, pod_id, LIUM_BOOT_TIMEOUT_S, poll_s)
        if rented_executor is not None:
            pod = pod.model_copy(update={"executor_id": rented_executor})
        if exclude and (
            (exclude.get("executor_id") and pod.node_id() == exclude["executor_id"])
            or (exclude.get("host") and pod.ssh_target()[1] == exclude["host"])
        ):
            raise LiumError(f"pod {pod_id} is on the node it must be independent of ({exclude})")
        yield pod
    except asyncio.CancelledError:
        logger.warning(f"Lium pod {pod_id} ({name}): the validator stopped while it runs; left up to be re-attached")
        raise
    except BaseException:
        await delete_pod(client, pod_id)
        raise
    else:
        await delete_pod(client, pod_id)
    finally:
        if watch is not None:
            watch.cancel()


def _setup_script(ref: str) -> str:
    """Clone and install the runner (skipped on a node whose runner was already started: a re-attached run)."""
    repo = shlex.quote(RUNNER_REPO_URL)
    return (
        "set -euo pipefail\n"
        f"[ -e {RUNNER_LAUNCHED} ] && exit 0\n"
        f"mkdir -p {NODE_WORK_DIR} && cd {NODE_WORK_DIR}\n"
        f"[ -d G.O.D ] || git clone --quiet {repo} G.O.D\n"
        f"cd G.O.D && git fetch --quiet origin {shlex.quote(ref)} && git checkout --quiet FETCH_HEAD\n"
        "python -m pip install --quiet -r ops/docker/requirements/grpo-evaluator.txt\n"
        "python -m pip install --quiet --no-deps -e .\n"
    )


def _launch_script() -> str:
    """Start the runner in the background (nohup: it outlives the ssh session and the validator), once per node; its pid
    goes to RUNNER_PID and, when it exits, its exit code to RUNNER_EXIT. No env: no secret."""
    runner = (
        f"cd {NODE_WORK_DIR}/G.O.D && python -m ops.tools.benchmarks.cascade_runner --job {NODE_WORK_DIR}/{JOB_OBJECT} "
        f"--out {NODE_WORK_DIR}/out --work {NODE_WORK_DIR}/work > {RUNNER_LOG} 2>&1; echo $? > {RUNNER_EXIT}"
    )
    return (
        f"if [ ! -e {RUNNER_LAUNCHED} ]; then\n"
        f"  touch {RUNNER_LAUNCHED}\n"
        f"  nohup bash -c {shlex.quote(runner)} < /dev/null > /dev/null 2>&1 &\n"
        f"  echo $! > {RUNNER_PID}\n"
        "fi\n"
        f"printf '{tb2_box.MARKER} launch\\tjob=crown\\n'\n"
    )


BoxFactory = Callable[[str, str, int, str], "SshBox"]


def crown_pod_name(job: CrownJob) -> str:
    return f"{POD_NAME_PREFIX}crown-{job_sha256(job)[:12]}"


async def run_job_on_lium(
    job: CrownJob,
    cfg: LiumConfig,
    client: LiumClient | None = None,
    box_factory: BoxFactory = SshBox,
    poll_s: float = LIUM_BOOT_POLL_S,
    wait: dict | None = None,
) -> dict:
    """Rent a secure node within the price limit (or re-attach to the job's live pod), run the public runner on the job
    there until it exits, and return its results file. No time limit: the run ends when the runner exits, or is dead
    when its process is gone or the node stays unreachable (tb2_box.wait_for_background; wait: its settings). The node is
    deleted once the run finished or is dead (lium_rental)."""
    await ensure_models_public(job)  # before anything is rented: the node downloads with no token
    client = client or LiumClient(cfg.api_key)
    name = crown_pod_name(job)
    async with lium_rental(client, cfg, name, f"crown benchmarks of {job.models[0].label}", poll_s) as pod:
        user, host, port = pod.ssh_target()
        box = box_factory(user, host, port, cfg.ssh_key_path)
        setup = await box.run(_setup_script(os.environ.get(RUNNER_REF_ENV) or "main"), timeout_s=LIUM_SETUP_TIMEOUT_S)
        if setup.exit_code != 0:
            raise LiumError(f"runner setup failed on pod {pod.id}: {setup.stderr[-300:]}")
        await box.put_text(f"{NODE_WORK_DIR}/{JOB_OBJECT}", job.model_dump_json())
        launched = await box.run(_launch_script(), timeout_s=120)
        if launched.exit_code != 0:
            raise LiumError(f"the runner did not start on pod {pod.id}: {launched.stderr[-300:]}")
        script = tb2_box.background_wait_script(RUNNER_EXIT, RUNNER_PID, (wait or {}).get("chunk_s", tb2_box.WAIT_CHUNK_S))
        try:
            await tb2_box.wait_for_background(box, script, f"the crown runner on pod {pod.id}", **(wait or {}))
        except tb2_box.TB2BoxError as error:
            raise LiumError(str(error)) from None
        out = f"{NODE_WORK_DIR}/out"
        failed = await box.run(f"cat {out}/{FAILED_FILE} 2>/dev/null || true", timeout_s=60)
        if failed.stdout.strip():
            raise LiumError(f"the runner failed on pod {pod.id}: {failed.stdout.strip()[:500]}")
        fetched = await box.run(
            f"test -f {out}/{DONE_FILE} && cat {out}/{RESULTS_FILE}",
            timeout_s=LIUM_FETCH_TIMEOUT_S,
            max_output_bytes=LIUM_RESULTS_MAX_BYTES,
        )
        if fetched.exit_code != 0:
            raise LiumError(f"the runner left no results on pod {pod.id}")
        try:
            return await asyncio.to_thread(json.loads, fetched.stdout)  # a large file: not on the event loop
        except ValueError as error:
            raise LiumError(f"the results file on pod {pod.id} is not JSON: {error}") from None


# --- Public models only on the node ------------------------------------------------------------------------------------


class ModelNotPublic(LiumError):
    """A model the node would download is not readable without a token: nothing is rented."""


def _is_public(repo: str, revision: str | None) -> bool:
    """The repo is readable anonymously (token=False: no token of this process is sent) at the revision."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError
    from huggingface_hub.errors import RepositoryNotFoundError
    from huggingface_hub.errors import RevisionNotFoundError

    try:
        info = HfApi(token=False).model_info(repo, revision=revision)
    except (RepositoryNotFoundError, GatedRepoError, RevisionNotFoundError):
        return False
    return not getattr(info, "private", False) and not getattr(info, "gated", False)


def _make_public(repo: str) -> None:
    """Make a tournament org repo public, on the validator with its own token (the token never leaves this process)."""
    from huggingface_hub import HfApi

    from core.constants.credentials import HUGGINGFACE_TOKEN

    HfApi(token=HUGGINGFACE_TOKEN).update_repo_settings(repo, private=False)


# Tests replace them: (repo, revision) -> readable without a token; repo -> made public.
IS_PUBLIC: Callable[[str, str | None], bool] = _is_public
MAKE_PUBLIC: Callable[[str], None] = _make_public


async def ensure_models_public(job: CrownJob) -> None:
    """Every model the node downloads is public: the finalist at its pinned revision (a private repo of the tournament org
    is made public here first: it is published before its benchmark) and the original model (its tokenizer). Anything
    else not public raises ModelNotPublic: the node never gets a token to read it."""
    wanted = [(model.repo, model.revision) for model in job.models] + [(job.original_model, None)]
    for repo, revision in wanted:
        await ensure_model_public(repo, revision)


async def ensure_model_public(repo: str, revision: str | None) -> None:
    """The model is readable without a token at revision: a private repo of the tournament org (RAYONLABS_HF_USERNAME)
    with a pinned revision is made public here first; anything else not public raises ModelNotPublic."""
    from core.constants.credentials import RAYONLABS_HF_USERNAME

    if await asyncio.to_thread(IS_PUBLIC, repo, revision):
        return
    if repo.split("/", 1)[0] != RAYONLABS_HF_USERNAME or revision is None:
        raise ModelNotPublic(f"{repo} is not public: the Lium node downloads with no token")
    logger.info(f"Crown benchmarks: making {repo} public before its benchmark run")
    await asyncio.to_thread(MAKE_PUBLIC, repo)
    if not await asyncio.to_thread(IS_PUBLIC, repo, revision):
        raise ModelNotPublic(f"{repo} is still not public after it was made public")


# --- Terminal-Bench 2 on Lium ------------------------------------------------------------------------------------------
# The crown's TB2 runs on its own Lium rental per model (gates.TB2_RUNNER: tb2_box.TB2BoxRunner on an SshBox): a secure
# LIUM_GPU_COUNT x LIUM_GPU_TYPE node within the same price limit, held (lium_rental) until the TB2 run finished or is dead,
# with no time limit (tb2_box: each Harbor job is waited for until its process exits). Lium pods run Docker inside
# (sysbox), which Harbor's task containers need. Like the crown runner, the node gets no secret: no Hugging Face token
# (the model must be public, ensure_model_public) and the task files from a public URL.

# The public URL of the TB2 task files (tb2_box.SUITE_OBJECT_KEY's tarball, sha256 checked on the node). It must be a plain
# public URL: one with a query string (a presigned URL is a credential) is refused. Unset: TB2 fails the crown closed.
TB2_SUITE_URL_ENV = "CASCADE_TB2_SUITE_URL"


def tb2_run_estimate_s() -> float:
    """Bot estimate of one model's TB2 rental, for the final's time budget alert only (driver.tb2_hours): boot, the box's
    setup, serving, then every trial's waves at the agent cap, and half an hour of collection. Nothing stops the run there."""
    concurrency = bcst.TB2_TASKS_PER_GPU * LIUM_GPU_COUNT
    waves = math.ceil(bcst.TB2_TASKS * bcst.TB2_RUNS_PER_TASK / concurrency)
    trials = waves * (bcst.TB2_AGENT_TIMEOUT_S + tb2_box.TRIAL_OVERHEAD_S) + 1800.0
    return LIUM_BOOT_TIMEOUT_S + tb2_box.SETUP_TIMEOUT_S + tb2_box.SERVE_TIMEOUT_S + trials


def tb2_verify_estimate_s() -> float:
    """Bot estimate of one TB2 verification rental (gates: TB2_VERIFY_TASKS x TB2_VERIFY_RUNS trials on a second node), for
    the final's time budget alert only."""
    concurrency = bcst.TB2_TASKS_PER_GPU * LIUM_GPU_COUNT
    waves = math.ceil(bcst.TB2_VERIFY_TASKS * bcst.TB2_VERIFY_RUNS / concurrency)
    trials = waves * (bcst.TB2_AGENT_TIMEOUT_S + tb2_box.TRIAL_OVERHEAD_S) + 1800.0
    return LIUM_BOOT_TIMEOUT_S + tb2_box.SETUP_TIMEOUT_S + tb2_box.SERVE_TIMEOUT_S + trials


def tb2_suite_url(environ: dict[str, str] | None = None) -> str | None:
    """The public TB2 suite URL from CASCADE_TB2_SUITE_URL, or None (unset, not https, or carrying a query string)."""
    environ = os.environ if environ is None else environ
    url = (environ.get(TB2_SUITE_URL_ENV) or "").strip()
    if not url:
        return None
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc or parsed.query or parsed.username or parsed.password:
        logger.error(f"{TB2_SUITE_URL_ENV} must be a plain public https URL (no query string, no credentials): TB2 is off")
        return None
    return url


def tb2_pod_name(model_repo: str, revision: str, task_ids: list[str]) -> str:
    """The model's TB2 rental: named after the model and its task set, so a restart re-attaches to it and two finals with
    the same boss (each its own set) never share a pod."""
    digest = hashlib.sha256(json.dumps([f"{model_repo}@{revision}", sorted(task_ids)]).encode()).hexdigest()[:12]
    return f"{POD_NAME_PREFIX}tb2-{digest}"


class LiumTB2Runner:
    """gates.TB2_RUNNER on Lium: each evaluate rents a node (or re-attaches to the model's live pod), runs
    tb2_box.TB2BoxRunner there for one model until the run finished or is dead, and deletes the node (lium_rental).
    wait: tb2_box.wait_for_background's settings (tests shorten them)."""

    def __init__(
        self,
        cfg: LiumConfig,
        suite_url: str,
        client: LiumClient | None = None,
        box_factory: BoxFactory | None = None,
        poll_s: float = LIUM_BOOT_POLL_S,
        wait: dict | None = None,
    ):
        self._cfg = cfg
        self._suite_url = suite_url
        self._client = client
        self._box_factory = box_factory or SshBox
        self._poll_s = poll_s
        self._wait = wait

    async def evaluate(self, model_repo: str, revision: str, task_ids: list[str], runs: int, first_run: int = 0):
        """The model's TB2 runs on a rental of its own (named tb2_pod_name); the evaluation's node is the rental's
        {executor_id, host} (gates verifies the runs on another node)."""
        name = tb2_pod_name(model_repo, revision, task_ids)
        return await self._run(name, model_repo, revision, task_ids, runs, first_run, None)

    async def verify(
        self, model_repo: str, revision: str, task_ids: list[str], runs: int, first_run: int = 0, exclude: dict | None = None
    ):
        """gates' TB2 verification: the slice task_ids on a second, independent rental (never the executor or host in
        exclude, the node of the runs it checks), named after the slice so a restart re-attaches to it."""
        name = tb2_verify_pod_name(model_repo, revision, task_ids)
        return await self._run(name, model_repo, revision, task_ids, runs, first_run, exclude or {})

    async def _run(self, name, model_repo, revision, task_ids, runs, first_run, exclude):
        await ensure_model_public(model_repo, revision)  # before anything is rented: the node downloads with no token
        client = self._client or LiumClient(self._cfg.api_key)
        what = f"TB2 {'verification ' if exclude is not None else ''}of {model_repo}@{revision[:12]}"
        async with lium_rental(client, self._cfg, name, what, self._poll_s, exclude=exclude) as pod:
            user, host, port = pod.ssh_target()
            box = self._box_factory(user, host, port, self._cfg.ssh_key_path)
            runner = tb2_box.TB2BoxRunner(box, suite_url=self._suite_url, wait=self._wait)
            evaluation = await runner.evaluate(model_repo, revision, task_ids, runs, first_run)  # the pod is deleted next
            evaluation.node = {"executor_id": pod.node_id(), "host": host, "pod_id": pod.id}
            return evaluation


def tb2_verify_pod_name(model_repo: str, revision: str, task_ids: list[str]) -> str:
    digest = hashlib.sha256(json.dumps([model_repo, revision, sorted(task_ids)]).encode()).hexdigest()[:12]
    return f"{POD_NAME_PREFIX}tb2v-{digest}"


def tb2_runner_from_env(environ: dict[str, str] | None = None) -> LiumTB2Runner | None:
    """The Lium TB2 runner of the validator's settings (lium_config and CASCADE_TB2_SUITE_URL), or None."""
    cfg = lium_config(environ)
    url = tb2_suite_url(environ)
    return LiumTB2Runner(cfg, url) if cfg is not None and url is not None else None


# --- The content-service bucket ------------------------------------------------------------------------------------------


class ContentBucket:
    """The content-service bucket (S3_BUCKET_NAME) through the validator's minio client. Tests replace BUCKET."""

    async def write_text(self, path: str, text: str) -> None:
        from core.constants.credentials import BUCKET_NAME
        from validator.infrastructure.minio_client import async_minio_client

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            handle.write(text)
            local = handle.name
        try:
            if not await async_minio_client.upload_file(BUCKET_NAME, path, local):
                raise RuntimeError(f"upload of {path} failed")
        finally:
            os.remove(local)

    async def read_text(self, path: str) -> str | None:
        """The object's text, or None when it is not there."""
        from core.constants.credentials import BUCKET_NAME
        from validator.infrastructure.minio_client import async_minio_client

        if not await async_minio_client.get_stats(BUCKET_NAME, path):
            return None
        with tempfile.TemporaryDirectory() as folder:
            local = os.path.join(folder, "object")
            await async_minio_client.download_file(BUCKET_NAME, path, local)
            with open(local) as handle:
                return handle.read()


BUCKET = ContentBucket()


def bucket_prefix(tournament_id: str, label: str) -> str:
    return f"{BUCKET_PREFIX}{tournament_id}/{hashlib.sha256(label.encode()).hexdigest()[:16]}/"


def parse_results(text: str, job: CrownJob) -> dict:
    """A results file's content when it is this job's (job_sha256), else CrownResultsError."""
    try:
        results = json.loads(text)
    except ValueError as error:
        raise CrownResultsError(f"the results file is not JSON: {error}") from None
    return check_results(results, job)


async def read_bucket_results(bucket_path: str, job: CrownJob) -> dict | None:
    """The results file at bucket_path, when it is there (None: not yet) and is this job's (else CrownResultsError)."""
    text = await BUCKET.read_text(bucket_path)
    return None if text is None else await asyncio.to_thread(parse_results, text, job)


# --- The job, the grading, the slice check -----------------------------------------------------------------------------


@dataclass
class CrownBench:
    name: str
    key: int  # the gate eval key (side_eval_sets / side_evals round_number)
    gate_set: gates.GateSet


def crown_benches(round_number: int, benchmarks: tuple[str, ...] | list[str]) -> list[CrownBench]:
    """The crown benchmarks this runner generates (those with CROWN_SAMPLES_PER_ITEM; tb2 keeps its own box runner)."""
    seed = gates.public_gate_seed()
    return [
        CrownBench(name, stages.gate_eval_key(round_number, gates.GATE_BENCHMARK_INDEX[name]), gates._gate_set(name, seed))
        for name in benchmarks
        if name in bcst.CROWN_SAMPLES_PER_ITEM
    ]


def crown_seed_key(benchmark: str, set_hash: str) -> str:
    """No tournament in it: a vector stored in any week is the one a new run would give (as gates._seed_key)."""
    return f"crown-lium:{benchmark}:{set_hash[:16]}"


def _hub_file_hashes(repo: str, revision: str) -> dict[str, FileHash]:
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    out = {}
    for sibling in info.siblings or []:
        name = sibling.rfilename
        if "/" in name or not any(fnmatch.fnmatch(name, pattern) for pattern in WEIGHT_FILE_PATTERNS):
            continue
        lfs = sibling.lfs
        sha256 = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        out[name] = FileHash(sha256=sha256, git_sha1=None if sha256 else sibling.blob_id, size=sibling.size)
    return out


# (repo, revision) -> the hub's hash of each weight file at that revision. Tests replace it.
HUB_FILE_HASHES: Callable[[str, str], dict[str, FileHash]] = _hub_file_hashes


async def build_job(
    tournament_id: str, label: str, repo: str, revision: str, original_model: str, benches: list[CrownBench]
) -> CrownJob:
    files = await asyncio.to_thread(HUB_FILE_HASHES, repo, revision)
    if not any(name.endswith(".safetensors") for name in files):
        raise CrownResultsError(f"{repo}@{revision[:12]} lists no safetensors weights")
    return CrownJob(
        tournament_id=tournament_id,
        original_model=original_model,
        settings=generation_settings(),
        models=[JobModel(label=label, repo=repo, revision=revision, files=files, benchmarks=[b.name for b in benches])],
        benchmarks=[
            JobBenchmark(
                name=b.name,
                seed_key=crown_seed_key(b.name, b.gate_set.set_hash),
                samples_per_item=bcst.CROWN_SAMPLES_PER_ITEM[b.name],
                question_ids=list(b.gate_set.question_ids),
                prompts=[record[STANDARD_GRPO_PROMPT_COLUMN] for record in b.gate_set.records],
                system_prompt=None,  # as gates._gate_task
            )
            for b in benches
        ],
    )


@dataclass
class GradedBench:
    scores: dict[str, float]  # question id -> the item's score in [0, 1], the mean over its samples
    eval_set_fingerprint: str


def _bench_task(tournament_id: str, bench: CrownBench, original_model: str):
    return bench.gate_set.task or gates._gate_task(tournament_id, bench.name, bench.gate_set, original_model)


async def grade_results(
    tournament_id: str, job: CrownJob, results: dict, benches: list[CrownBench], runner=None
) -> dict[str, GradedBench]:
    """Grade the job's one model's raw generations in the validator (code_grader.grade_entry: the code grader's --network
    none container, the eval path's scoring). CrownResultsError for any generation not of the job's items, seeds,
    settings or model, and for any grading failure."""
    runner = runner or code_grader.code_grading_runner()
    model = job.models[0]
    graded = {}
    for bench in benches:
        raw = results["generations"].get(output_name(0, bench.name))
        spec = job.benchmark(bench.name)
        try:
            generation = CodeGeneration.model_validate(raw)
        except ValueError as error:
            raise CrownResultsError(f"{bench.name}: unreadable generation: {error}") from None
        task = _bench_task(tournament_id, bench, job.original_model)
        dataset_type = sharded_eval.grpo_dataset_type(task)
        rows = rows_from_records(bench.gate_set.records, dataset_type)
        if generation.seed_key != spec.seed_key:
            raise CrownResultsError(f"{bench.name}: the generation has another seed key")
        try:
            check_generation(generation, model.label, rows, expected_settings=job.settings_for(bench.name))
        except CodeGenerationError as error:
            raise CrownResultsError(f"{bench.name}: {error}") from None
        entry = await code_grader.grade_entry(model.label, encode_generation(generation), rows, dataset_type, runner)
        if not isinstance(entry, dict) or "per_example_losses" not in entry:
            raise CrownResultsError(f"{bench.name}: grading failed: {entry}")
        # entry: a GrpoEvalSuccess dump (grade_entry validated it)
        try:
            scores = evals.accuracies_from_losses(list(entry["per_example_losses"]))
        except evals.SideEvalError as error:
            raise CrownResultsError(f"{bench.name}: {error}") from None
        if len(scores) != len(bench.gate_set.question_ids):
            raise CrownResultsError(f"{bench.name}: {len(scores)} scores for {len(bench.gate_set.question_ids)} items")
        graded[bench.name] = GradedBench(dict(zip(bench.gate_set.question_ids, scores)), str(entry["eval_set_fingerprint"]))
    return graded


def draw_slice(question_ids: list[str], n: int = bcst.CROWN_VERIFY_ITEMS, rng: random.Random | None = None) -> list[str]:
    """n items at random (a system RNG: nothing the box could predict), in set order."""
    rng = rng or random.SystemRandom()
    picked = set(rng.sample(list(question_ids), min(n, len(question_ids))))
    return [qid for qid in question_ids if qid in picked]


def _mean_se(diffs: list[float]) -> tuple[float, float]:
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else 0.0
    return mean, math.sqrt(var / n)


def slice_tolerance(diffs: list[float], z: float) -> float:
    """The named tolerance of a slice: max(CROWN_VERIFY_MIN_TOLERANCE, z x the standard error of its mean difference)."""
    return max(bcst.CROWN_VERIFY_MIN_TOLERANCE, z * _mean_se(diffs)[1])


def slice_agrees(box: dict[str, list[float]], runpod: dict[str, list[float]]) -> tuple[bool, str]:
    """Per benchmark, the box's and Runpod's per-item scores on the slice (paired, same order). Agrees when the mean
    difference (box - Runpod) is within slice_tolerance pooled over every item (CROWN_VERIFY_Z) and on each benchmark alone
    (CROWN_VERIFY_BENCHMARK_Z)."""
    pooled: list[float] = []
    for name in sorted(box):
        if name not in runpod or len(box[name]) != len(runpod[name]) or not box[name]:
            return False, f"{name}: the slice was not re-run in full on Runpod"
        diffs = [b - r for b, r in zip(box[name], runpod[name])]
        pooled += diffs
        mean, tolerance = _mean_se(diffs)[0], slice_tolerance(diffs, bcst.CROWN_VERIFY_BENCHMARK_Z)
        if abs(mean) > tolerance:
            return False, f"{name}: the box is {mean:+.3f} off Runpod on the slice (tolerance {tolerance:.3f})"
    if not pooled:
        return False, "no slice item"
    mean, tolerance = _mean_se(pooled)[0], slice_tolerance(pooled, bcst.CROWN_VERIFY_Z)
    if abs(mean) > tolerance:
        return False, f"pooled: the box is {mean:+.3f} off Runpod on the slice (tolerance {tolerance:.3f})"
    return True, f"the slice agrees ({len(pooled)} items, mean difference {mean:+.3f})"


async def runpod_slice_scores(
    tournament_id: str, bench: CrownBench, slice_ids: list[str], label: str, repo: str, revision: str, original_model: str, db
) -> list[float]:
    """The slice re-run on Runpod through the existing eval launch path (sharded_eval.run_sharded_grpo_eval, as a gate eval
    runs: the eval path's own samples per item and seeds, an eval GPU reservation on its own ledger rows)."""
    task = _bench_task(tournament_id, bench, original_model)
    set_hash = evals.question_set_sha256([slice_ids])
    combined = await sharded_eval.run_sharded_grpo_eval(
        task,
        repo,
        [slice_ids],
        bench.gate_set.records,
        seed_key=f"{VERIFY_LABEL_PREFIX}{bench.name}:{set_hash[:16]}",
        resolve_revision=gates._pinned(revision),
        ledger=sharded_eval.ShardLedger(tournament_id, bench.key, f"{VERIFY_LABEL_PREFIX}{label}", db),
        eval_key=bench.key,
    )
    by_id = dict(zip(combined.question_ids, combined.scores))
    return [by_id[qid] for qid in slice_ids]


async def store_vectors(
    tournament_id: str, bench: CrownBench, label: str, repo: str, revision: str, graded: GradedBench, settings, db
) -> None:
    """The box's vector under the gate key and the model label, where gates.run_round_gates looks it up."""
    sets = await side_sql.get_side_eval_sets(tournament_id, bench.key, db)
    plan = [list(row["question_ids"]) for row in sets]
    if not sets:
        plan = await sharded_eval.plan_sharded_eval(tournament_id, bench.key, bench.gate_set.question_ids, db)
    if evals.question_set_sha256(plan) != bench.gate_set.set_hash:
        raise CrownResultsError(f"{bench.name}: the stored gate plan is another set")
    set_hash = bench.gate_set.set_hash
    run_fingerprint = evals.EvalFingerprint(
        repo=repo, revision=revision, decoding=canonical_settings_json(settings), test_set_sha256=set_hash
    ).digest()
    shards = [
        evals.ShardResult(
            shard=index,
            question_ids=list(ids),
            scores=[graded.scores[qid] for qid in ids],
            eval_set_fingerprint=graded.eval_set_fingerprint,
            test_set_sha256=set_hash,
            run_fingerprint=run_fingerprint,
        )
        for index, ids in enumerate(plan)
    ]
    combined = evals.combine_shards(plan, dict(enumerate(shards)))
    await sharded_eval.store_sharded_eval(tournament_id, bench.key, label, combined, db)


# --- The step ----------------------------------------------------------------------------------------------------------

# The Lium runner (tests replace it): (job, config) -> the results file's content.
RUN_ON_LIUM: Callable[[CrownJob, LiumConfig], Awaitable[dict]] = run_job_on_lium


async def _status(tournament_id: str, round_number: int, label: str, db) -> dict | None:
    rows = await side_sql.get_side_benchmarks(tournament_id, db, benchmark=CROWN_STATUS_BENCHMARK, round_number=round_number)
    row = next((row for row in rows if row["hotkey"] == label), None)
    return (row.get("details") or {}) if row is not None else None


async def _set_status(tournament_id: str, round_number: int, label: str, details: dict, db) -> None:
    await side_sql.insert_side_benchmark(
        tournament_id, label, CROWN_STATUS_BENCHMARK, 0.0, db, details=details, round_number=round_number
    )


async def _all_stored(
    tournament_id: str, round_number: int, label: str, benches: list[CrownBench], db, other_tournaments: bool = False
) -> bool:
    """label has a vector on every bench's set: in this tournament, or (other_tournaments: the boss) its first stored
    one from any tournament (gates._find_vector, as the crown looks it up)."""
    for bench in benches:
        if other_tournaments:
            found = await gates._find_vector(
                tournament_id, round_number, bench.name, label, bench.gate_set.set_hash, db, other_tournaments=True
            )
        else:
            found = await gates._label_vector(tournament_id, bench.key, label, bench.gate_set.set_hash, db)
        if found is None:
            return False
    return True


async def _finish(
    tournament_id: str,
    round_number: int,
    job: CrownJob,
    results: dict,
    benches: list[CrownBench],
    status: dict,
    config,
    grader=None,
) -> bool:
    """Grade, slice-check on Runpod, store (True) or hold (False)."""
    db = config.psql_db
    model = job.models[0]
    try:
        graded = await grade_results(tournament_id, job, results, benches, grader)
    except CrownResultsError as error:
        logger.error(f"Crown benchmarks {tournament_id} {model.label}: results rejected: {error}")
        await _set_status(
            tournament_id, round_number, model.label, {**status, "status": BENCHMARKS_HELD, "reason": str(error)}, db
        )
        return False
    slices = status.get("slice") or {b.name: draw_slice(b.gate_set.question_ids) for b in benches}
    if "slice" not in status:  # drawn once, after the results arrived, never sent to the box
        status = {**status, "slice": slices}
        await _set_status(tournament_id, round_number, model.label, status, db)
    runpod = dict(
        zip(
            [b.name for b in benches],
            await asyncio.gather(
                *(
                    runpod_slice_scores(
                        tournament_id, b, slices[b.name], model.label, model.repo, model.revision, job.original_model, db
                    )
                    for b in benches
                )
            ),
        )
    )
    box = {b.name: [graded[b.name].scores[qid] for qid in slices[b.name]] for b in benches}
    agrees, reason = slice_agrees(box, runpod)
    if not agrees:
        logger.error(f"Crown benchmarks {tournament_id} {model.label}: HELD, the Runpod slice disagrees: {reason}")
        await _set_status(tournament_id, round_number, model.label, {**status, "status": BENCHMARKS_HELD, "reason": reason}, db)
        return False
    for bench in benches:
        await store_vectors(
            tournament_id, bench, model.label, model.repo, model.revision, graded[bench.name], job.settings_for(bench.name), db
        )
    await _set_status(tournament_id, round_number, model.label, {**status, "status": BENCHMARKS_DONE, "reason": reason}, db)
    logger.info(f"Crown benchmarks {tournament_id} {model.label}: stored ({reason})")
    return True


async def _prepare(tournament_id: str, round_number: int, repo: str, original_model: str, benchmarks) -> tuple:
    revision = await sharded_eval.hub_revision(repo)
    label = gates.model_label(repo, revision)
    benches = crown_benches(round_number, benchmarks)
    job = await build_job(tournament_id, label, repo, revision, original_model, benches)
    return label, benches, job


def check_results(results, job: CrownJob) -> dict:
    """A results file's content (already parsed) when it is this job's (job_sha256), else CrownResultsError."""
    if not isinstance(results, dict) or results.get("job_sha256") != job_sha256(job):
        raise CrownResultsError("the results file is not of this job")
    if not isinstance(results.get("generations"), dict):
        raise CrownResultsError("the results file has no generations")
    return results


def _lium_job(tournament_id, round_number, job: CrownJob, cfg: LiumConfig, benches, base: dict, prefix: str, config):
    """A background run: the job on Lium, its results kept in the bucket (so a grading or Runpod failure after it never
    rents again), then graded and checked (_finish)."""

    async def run() -> bool:
        results = check_results(await RUN_ON_LIUM(job, cfg), job)
        path = prefix + RESULTS_FILE
        await BUCKET.write_text(path, await asyncio.to_thread(json.dumps, results))
        status = {**base, "status": AWAITING_BENCHMARKS, "results_path": path, "from_lium": True}
        await _set_status(tournament_id, round_number, job.models[0].label, status, config.psql_db)
        return await _finish(tournament_id, round_number, job, results, benches, status, config)

    return run


def _bucket_job(tournament_id, round_number, job: CrownJob, benches, status: dict, path: str, config):
    """A background run: the results file handed back at path (None: not there yet), graded and checked (_finish)."""

    async def run() -> bool | None:
        results = await read_bucket_results(path, job)
        if results is None:
            return None
        return await _finish(tournament_id, round_number, job, results, benches, status, config)

    return run


async def _count_failure(tournament_id, round_number, label, status: dict, field: str, error, config) -> dict:
    """One more failure in status[field], with the backoff (gates.retry_delay_s); persisted in the status row."""
    failures = int(status.get(field) or 0) + 1
    now = gates._now()
    status = {
        **status,
        field: failures,
        "last_error": f"{type(error).__name__}: {error}"[:500],
        "next_retry_at": (now + timedelta(seconds=gates.retry_delay_s(failures))).isoformat(),
    }
    await _set_status(tournament_id, round_number, label, status, config.psql_db)
    logger.error(f"Crown benchmarks {tournament_id} {label}: {field} {failures}: {error}")
    return status


async def crown_benchmarks_step(
    tournament_id: str,
    round_number: int,
    challenger_repo: str,
    original_model: str,
    benchmarks,
    config,
    environ: dict[str, str] | None = None,
    other_tournaments: bool = False,
) -> bool:
    """One step of a model's crown benchmarks on Lium (the module docstring has the flow). True once its vectors are
    stored (gates.run_round_gates then reuses them; other_tournaments: the boss, whose first stored vectors from any
    tournament count); False while they run (a background run, benchmark_jobs: the step never waits on it), while a failed
    run waits for its retry, or while parked (AWAITING_BENCHMARKS) or held (BENCHMARKS_HELD). Failed Lium runs are counted
    in the status row (a restart keeps the count); after LIUM_ATTEMPTS of them the final parks and the operators are
    told. Raises on a hub or bucket outage (the final retries the step)."""
    from validator.side_tournament import benchmark_jobs

    db = config.psql_db
    label, benches, job = await _prepare(tournament_id, round_number, challenger_repo, original_model, benchmarks)
    if not benches or await _all_stored(tournament_id, round_number, label, benches, db, other_tournaments):
        return True
    prefix = bucket_prefix(tournament_id, label)
    status = await _status(tournament_id, round_number, label, db) or {}
    if status.get("job_sha256") not in (None, job_sha256(job)):
        status = {}  # another job (the revision or the sets changed): start over
    state = status.get("status")
    if state == BENCHMARKS_HELD:
        logger.warning(f"Crown benchmarks {tournament_id} {label}: held ({status.get('reason')}), waiting for a person")
        return False
    base = {"job_sha256": job_sha256(job), "job_path": prefix + JOB_OBJECT}
    if state == BENCHMARKS_DONE:  # done, but a vector is gone (a re-plan): run again
        status, state = {}, None
    if status.get("next_retry_at") and not gates._due(status, gates._now()):
        return False  # a failed run waits for its retry
    if state == AWAITING_BENCHMARKS:
        benchmark_jobs.discard(f"crown:{tournament_id}:{round_number}:{label}")  # its run ended: the status row has it
        path = status.get("results_path") or prefix + RESULTS_FILE
        polled = await benchmark_jobs.poll(
            f"crown-finish:{tournament_id}:{round_number}:{label}",
            _bucket_job(tournament_id, round_number, job, benches, {**base, **status}, path, config),
        )
        if polled.state == benchmark_jobs.FAILED:
            if isinstance(polled.error, CrownResultsError):
                logger.error(
                    f"Crown benchmarks {tournament_id} {label}: the bucket results at {path} are unusable: {polled.error}"
                )
            else:
                await _count_failure(tournament_id, round_number, label, status, "finish_failures", polled.error, config)
            return False
        return polled.state == benchmark_jobs.DONE and polled.result is True

    cfg = lium_config(environ)
    failures = int(status.get("lium_failures") or 0)
    if cfg is not None and failures < LIUM_ATTEMPTS:
        polled = await benchmark_jobs.poll(
            f"crown:{tournament_id}:{round_number}:{label}",
            _lium_job(tournament_id, round_number, job, cfg, benches, base, prefix, config),
        )
        if polled.state == benchmark_jobs.FAILED:
            after = await _status(tournament_id, round_number, label, db) or status
            if after.get("status") == AWAITING_BENCHMARKS and after.get("from_lium"):  # ran; grading or Runpod failed
                await _count_failure(tournament_id, round_number, label, after, "finish_failures", polled.error, config)
                return False
            status = await _count_failure(
                tournament_id, round_number, label, {**base, **status}, "lium_failures", polled.error, config
            )
            if status["lium_failures"] < LIUM_ATTEMPTS:
                return False
            why = f"the Lium run failed {LIUM_ATTEMPTS} times, last: {status['last_error']}"
        else:
            return polled.state == benchmark_jobs.DONE and polled.result is True
    else:
        why = "no Lium settings" if cfg is None else f"the Lium run failed {failures} times"
    await BUCKET.write_text(prefix + JOB_OBJECT, job.model_dump_json())
    parked = {**status, **base, "status": AWAITING_BENCHMARKS, "results_path": prefix + RESULTS_FILE, "alerted": True}
    parked.pop("next_retry_at", None)
    await _set_status(tournament_id, round_number, label, parked, db)
    message = (
        f"Crown benchmarks {tournament_id} {label}: {AWAITING_BENCHMARKS} ({why}). The final waits; a missing result never "
        f"decides the crown. Run ops/tools/benchmarks/cascade_runner.py on {prefix + JOB_OBJECT} and upload {RESULTS_FILE} "
        f"to {prefix + RESULTS_FILE}, or: python -m ops.tools.side_tournament.final_operator show|retry|conclude|fail "
        f"{tournament_id}"
    )
    if status.get("alerted"):
        logger.warning(message)
    else:
        await gates.alert_operators(config, message)
    return False


async def crown_state(tournament_id: str, round_number: int, repo: str, db) -> str | None:
    """The status of repo's crown run at its hub head (AWAITING_BENCHMARKS, BENCHMARKS_HELD, ...), None when none."""
    label = gates.model_label(repo, await sharded_eval.hub_revision(repo))
    return (await _status(tournament_id, round_number, label, db) or {}).get("status")


async def reset_crown_status(tournament_id: str, round_number: int, db) -> list[str]:
    """An operator retry: every held or parked crown run of the round starts over (no failure count, no backoff); the
    labels reset."""
    rows = await side_sql.get_side_benchmarks(tournament_id, db, benchmark=CROWN_STATUS_BENCHMARK, round_number=round_number)
    reset = []
    for row in rows:
        details = row.get("details") or {}
        if details.get("status") == BENCHMARKS_DONE:
            continue
        await _set_status(tournament_id, round_number, row["hotkey"], {"reset_at": gates._now().isoformat()}, db)
        reset.append(row["hotkey"])
    return reset


async def resume_from_bucket(
    tournament_id: str, round_number: int, challenger_repo: str, original_model: str, benchmarks, bucket_path: str, config
) -> bool:
    """Hand back a parked final's results: read the results file at bucket_path (the runner's results.json), grade it,
    run the Runpod slice and store (True), or hold (False). False as well when there is no file there yet."""
    label, benches, job = await _prepare(tournament_id, round_number, challenger_repo, original_model, benchmarks)
    results = await read_bucket_results(bucket_path, job)
    if results is None:
        logger.warning(f"Crown benchmarks {tournament_id} {label}: no results file at {bucket_path}")
        return False
    base = {"job_sha256": job_sha256(job), "job_path": bucket_prefix(tournament_id, label) + JOB_OBJECT}
    status = await _status(tournament_id, round_number, label, config.psql_db) or {}
    if status.get("job_sha256") != base["job_sha256"]:
        status = {}
    status = {**base, **status, "status": AWAITING_BENCHMARKS, "results_path": bucket_path}
    await _set_status(tournament_id, round_number, label, status, config.psql_db)
    return await _finish(tournament_id, round_number, job, results, benches, status, config)
