"""Shared pieces: items, seeded selection, the generation client, the run config."""

import asyncio
import hashlib
import random
from collections.abc import Awaitable
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Protocol

import httpx

from ops.tools.benchmarks import constants as cst


@dataclass(frozen=True)
class BenchmarkItem:
    id: str
    prompt: str
    data: dict[str, Any] = field(default_factory=dict)


class GenerationClient(Protocol):
    """Chat generation against a served model (shape of a vLLM OpenAI-compatible endpoint)."""

    async def complete(self, model_repo: str, prompt: str, *, n: int, temperature: float, max_tokens: int) -> list[str]: ...


class TB2Runner(Protocol):
    """Runs one Terminal-Bench 2 task for one model on a rented box (Docker + network). Returns 1.0 if resolved else 0.0."""

    async def run_task(self, model_repo: str, task_id: str, run_index: int) -> float: ...


class OpenAICompatClient:
    """POST {base_url}/v1/chat/completions. `base_urls` maps a model repo to the endpoint serving it."""

    def __init__(self, base_urls: dict[str, str], api_key: str = "EMPTY", http: httpx.AsyncClient | None = None):
        self._base_urls = base_urls
        self._api_key = api_key
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(600.0))

    async def complete(self, model_repo: str, prompt: str, *, n: int, temperature: float, max_tokens: int) -> list[str]:
        base = self._base_urls[model_repo].rstrip("/")
        response = await self._http.post(
            f"{base}/v1/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": model_repo,
                "messages": [{"role": "user", "content": prompt}],
                "n": n,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        response.raise_for_status()
        return [choice["message"]["content"] or "" for choice in response.json()["choices"]]


ItemLoader = Callable[[], list[BenchmarkItem]]


@dataclass
class BenchmarkConfig:
    """What the gates need. Loaders return the full pool; the gate draws the seeded subset."""

    client: GenerationClient | None = None
    tb2_runner: TB2Runner | None = None
    loaders: dict[str, ItemLoader] = field(default_factory=dict)  # benchmark name -> pool loader
    seed: int = 0  # rotate per final; recorded in the results
    enabled: tuple[str, ...] = ("tb2", "lcb", "maths", "ifeval")
    sizes: dict[str, int] = field(
        default_factory=lambda: {
            "tb2": cst.TB2_TASKS,
            "lcb": cst.LCB_PROBLEMS,
            "maths": cst.MATHS_PROBLEMS,
            "ifeval": cst.IFEVAL_PROMPTS,
            "mmlu_pro": cst.MMLU_PRO_QUESTIONS,
        }
    )
    margins: dict[str, float] = field(
        default_factory=lambda: {
            "tb2": cst.TB2_MARGIN,
            "lcb": cst.LCB_MARGIN,
            "maths": cst.MATHS_MARGIN,
            "ifeval": cst.IFEVAL_MARGIN,
            "mmlu_pro": cst.MMLU_PRO_MARGIN,
        }
    )
    tb2_runs: int = cst.TB2_RUNS_PER_TASK
    maths_samples: int = cst.MATHS_SAMPLES_PER_PROBLEM


def benchmark_seed(seed: int, name: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "big")


def select_items(pool: list[BenchmarkItem], k: int, seed: int) -> list[BenchmarkItem]:
    """Seeded draw of k items (all of them if the pool is smaller), independent of pool order."""
    ordered = sorted(pool, key=lambda item: item.id)
    if k >= len(ordered):
        return ordered
    return random.Random(seed).sample(ordered, k)


def items_digest(items: list[BenchmarkItem]) -> str:
    return hashlib.sha256("\n".join(item.id for item in items).encode()).hexdigest()


async def bounded_gather(coros: list[Awaitable[Any]], limit: int) -> list[Any]:
    semaphore = asyncio.Semaphore(limit)

    async def one(coro: Awaitable[Any]) -> Any:
        async with semaphore:
            return await coro

    return await asyncio.gather(*(one(c) for c in coros))
