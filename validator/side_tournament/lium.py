"""A minimal Lium (lium.io, the Bittensor GPU marketplace) client for the Cascade crown benchmark runner (crown_bench.py),
and an SSH client for the rented node.

Lium publishes no OpenAPI spec; the calls mirror its official SDK (pypi lium.io / lium-sdk, github.com/Datura-ai/lium,
lium/sdk/client.py): base https://lium.io/api, the key in the X-API-KEY header.

  GET    /executors                          rentable nodes: price_per_gpu (USD per GPU-hour), gpu_count, tier
                                             (spot | flex | secure), machine_name, specs
  GET    /executors/default-docker-image     the node's default image (gpu_model, driver_version); GET /templates
  POST   /executors/{id}/rent                rent a node -> {"id" | "pod_id": ...}; termination_hours is Lium's own
                                             backstop: it removes the pod after that many hours whatever we do
  GET    /pods                               our pods: status, ssh_connect_cmd ("ssh root@ip -p N"), price
  POST   /pods/{id}/schedule-removal         {"removal_scheduled_at": ISO 8601}: a second server-side backstop
  DELETE /pods/{id}                          terminate

Only secure-tier nodes are rented (SECURE_TIER: flex may migrate between GPUs, spot can be reclaimed). The node's host can
read what runs on it (the weights, the prompts); it cannot change what the validator grades without the Runpod re-run
noticing (crown_bench.verify_match).
"""

import asyncio
import os
import shlex
import tempfile
from datetime import datetime
from datetime import timezone

import httpx
from pydantic import BaseModel

from core.logging import get_logger
from ops.tools.benchmarks.tb2_box import BoxResult


logger = get_logger(__name__)

LIUM_API_BASE = "https://lium.io/api"
SECURE_TIER = "secure"
LIUM_TIMEOUT_S = 60
POD_RUNNING = "RUNNING"
MAX_TERMINATION_HOURS = 720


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


class Pod(BaseModel):
    id: str
    pod_name: str = ""
    status: str = ""
    price: float | None = None
    ssh_connect_cmd: str | None = None

    def ssh_target(self) -> tuple[str, str, int] | None:
        """(user, host, port) from "ssh user@host [-p N]"; None when absent or behind a jump host."""
        if not self.ssh_connect_cmd:
            return None
        parts = shlex.split(self.ssh_connect_cmd)
        if not parts or parts[0] != "ssh" or "-J" in parts:
            return None
        parts = parts[1:]
        target = next((part for part in parts if "@" in part), None)
        if target is None:
            return None
        port = 22
        if "-p" in parts and parts.index("-p") + 1 < len(parts) and parts[parts.index("-p") + 1].isdigit():
            port = int(parts[parts.index("-p") + 1])
        user, host = target.split("@", 1)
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
    executors: list[Executor], gpu_type: str, gpu_count: int, max_hours: float, max_usd: float
) -> Executor | None:
    """The cheapest free secure node with gpu_count GPUs of gpu_type whose price over max_hours stays within max_usd."""
    fits = [
        e
        for e in executors
        if e.tier == SECURE_TIER
        and gpu_type.upper() in e.machine_name.upper()
        and e.gpu_count == gpu_count
        and (e.available_gpu_count is None or e.available_gpu_count >= e.gpu_count)
        and e.price_per_hour > 0
        and e.price_per_hour * max_hours <= max_usd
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

    async def run(self, command: str, *, timeout_s: float, env: dict[str, str] | None = None) -> BoxResult:
        exports = "".join(f"export {name}={shlex.quote(value)}\n" for name, value in (env or {}).items())
        return await self._exec(exports + command, timeout_s)

    async def put_text(self, path: str, content: str, *, timeout_s: float = 300) -> None:
        """Write content to path on the node (through the script itself: a quoted here-document)."""
        marker = "CASCADE_EOF_7f3a9c"
        if marker in content:
            raise ValueError("the content holds the here-document marker")
        script = f"mkdir -p {shlex.quote(os.path.dirname(path) or '.')}\ncat > {shlex.quote(path)} <<'{marker}'\n{content}\n{marker}\n"
        result = await self._exec(script, timeout_s)
        if result.exit_code != 0:
            raise LiumError(f"could not write {path} on the node: {result.stderr[-300:]}")

    async def _exec(self, script: str, timeout_s: float) -> BoxResult:
        process = await asyncio.create_subprocess_exec(
            *self._argv(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(script.encode()), timeout=timeout_s)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise LiumError(f"ssh to {self.host}:{self.port} timed out after {timeout_s} s") from None
        if process.returncode == 255:  # ssh's own failure (connection), not the script's
            raise LiumError(f"ssh to {self.host}:{self.port} failed: {stderr.decode(errors='replace')[-300:]}")
        return BoxResult(process.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace"))
