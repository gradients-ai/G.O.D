"""Pre-pull of prebuilt images: each ref pulled once, at most two at a time, failures and disk skips retried on the
next request, the request answered before any pull ends; and the route behind the trainer auth."""

import asyncio
import queue
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.models.payload_models import TrainerPrepullStatus
from trainer import endpoints
from trainer.image_prepull import ImagePrepuller
from validator.infrastructure.service_constants import PREPULL_IMAGES_ENDPOINT
from validator.infrastructure.service_constants import TRAINER_AUTH_HEADER


GB = 1000**3
KEY = "trainer-secret"


def _ref(i: int) -> str:
    return f"registry.example:5000/god/trainers@sha256:{i:064x}"


class FakePull:
    """Blocks every pull until released; records each call, the most at once, and announces each start."""

    def __init__(self, errors: dict[str, str] | None = None):
        self.calls: list[str] = []
        self.started: queue.Queue[str] = queue.Queue()
        self.release = threading.Event()
        self.errors = errors or {}
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def __call__(self, ref: str) -> str | None:
        with self._lock:
            self.calls.append(ref)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.started.put(ref)
        try:
            assert self.release.wait(timeout=10)
            return self.errors.pop(ref, None)
        finally:
            with self._lock:
                self.active -= 1

    async def wait_started(self, n: int) -> None:
        for _ in range(n):
            await asyncio.to_thread(self.started.get, True, 10)


def _prepuller(pull: FakePull, free_gb: float = 500, present=lambda _ref: False) -> ImagePrepuller:
    return ImagePrepuller(pull=pull, free_bytes=lambda: int(free_gb * GB), present=present, min_free_bytes=100 * GB)


async def _drain(prepuller: ImagePrepuller) -> None:
    await asyncio.gather(*list(prepuller._tasks))


async def test_request_returns_before_the_pull_ends_and_a_ref_is_pulled_once():
    pull = FakePull()
    prepuller = _prepuller(pull)

    assert prepuller.request([_ref(1)]) == {_ref(1): TrainerPrepullStatus.QUEUED}
    await pull.wait_started(1)
    assert prepuller.request([_ref(1)]) == {_ref(1): TrainerPrepullStatus.PULLING}

    pull.release.set()
    await _drain(prepuller)
    assert prepuller.request([_ref(1)]) == {_ref(1): TrainerPrepullStatus.PULLED}
    assert pull.calls == [_ref(1)]
    assert not prepuller._tasks


async def test_at_most_two_pulls_at_once():
    pull = FakePull()
    prepuller = _prepuller(pull)
    refs = [_ref(i) for i in range(5)]

    prepuller.request(refs)
    await pull.wait_started(2)
    statuses = list(prepuller.statuses.values())
    assert statuses.count(TrainerPrepullStatus.PULLING) == 2
    assert statuses.count(TrainerPrepullStatus.QUEUED) == 3

    pull.release.set()
    await _drain(prepuller)
    assert pull.max_active == 2
    assert sorted(pull.calls) == refs
    assert set(prepuller.statuses.values()) == {TrainerPrepullStatus.PULLED}


async def test_a_failed_pull_is_retried_on_the_next_request_only():
    pull = FakePull(errors={_ref(1): "manifest unknown"})
    pull.release.set()
    prepuller = _prepuller(pull)

    prepuller.request([_ref(1)])
    await _drain(prepuller)
    assert prepuller.statuses[_ref(1)] == TrainerPrepullStatus.FAILED
    assert pull.calls == [_ref(1)]

    assert prepuller.request([_ref(1)]) == {_ref(1): TrainerPrepullStatus.QUEUED}
    await _drain(prepuller)
    assert prepuller.statuses[_ref(1)] == TrainerPrepullStatus.PULLED
    assert pull.calls == [_ref(1), _ref(1)]


async def test_a_pull_that_raises_is_failed():
    def pull(_ref):
        raise RuntimeError("docker daemon gone")

    prepuller = ImagePrepuller(pull=pull, free_bytes=lambda: 500 * GB, present=lambda _r: False, min_free_bytes=0)
    prepuller.request([_ref(1)])
    await _drain(prepuller)
    assert prepuller.statuses[_ref(1)] == TrainerPrepullStatus.FAILED


async def test_too_little_disk_skips_the_pull_until_a_later_request(caplog):
    pull = FakePull()
    pull.release.set()
    free = {"gb": 99}
    prepuller = ImagePrepuller(pull=pull, free_bytes=lambda: free["gb"] * GB, present=lambda _r: False, min_free_bytes=100 * GB)

    prepuller.request([_ref(1)])
    await _drain(prepuller)
    assert prepuller.statuses[_ref(1)] == TrainerPrepullStatus.SKIPPED_DISK
    assert pull.calls == []
    assert "skipped" in caplog.text

    free["gb"] = 101
    prepuller.request([_ref(1)])
    await _drain(prepuller)
    assert prepuller.statuses[_ref(1)] == TrainerPrepullStatus.PULLED
    assert pull.calls == [_ref(1)]


async def test_an_image_already_on_the_host_is_not_pulled():
    pull = FakePull()
    prepuller = _prepuller(pull, free_gb=0, present=lambda _ref: True)

    prepuller.request([_ref(1)])
    await _drain(prepuller)
    assert prepuller.statuses[_ref(1)] == TrainerPrepullStatus.PULLED
    assert pull.calls == []


# ------------------------------------------------------------------------------------------------------------- route


class StubPrepuller:
    def __init__(self):
        self.requests: list[list[str]] = []

    def request(self, refs):
        self.requests.append(refs)
        return {ref: TrainerPrepullStatus.QUEUED for ref in refs}


@pytest.fixture
def route(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_IP", raising=False)
    monkeypatch.setenv("ORCHESTRATOR_IPS", "testclient")  # the TestClient's own source address
    monkeypatch.setenv("TRAINER_API_KEY", KEY)
    stub = StubPrepuller()
    monkeypatch.setattr(endpoints, "get_prepuller", lambda: stub)
    app = FastAPI()
    app.include_router(endpoints.factory_router())
    return TestClient(app), stub


def test_the_route_needs_the_trainer_key(route):
    client, stub = route
    response = client.post(PREPULL_IMAGES_ENDPOINT, json={"image_refs": [_ref(1)]})
    assert response.status_code == 403
    assert stub.requests == []


def test_the_route_queues_the_refs(route):
    client, stub = route
    response = client.post(PREPULL_IMAGES_ENDPOINT, json={"image_refs": [_ref(1)]}, headers={TRAINER_AUTH_HEADER: KEY})
    assert response.status_code == 200
    assert response.json() == {"statuses": {_ref(1): "queued"}}
    assert stub.requests == [[_ref(1)]]


@pytest.mark.parametrize("ref", ["ubuntu:latest", "registry.example:5000/god/trainers@sha256:abc"])
def test_the_route_rejects_a_bad_ref(route, ref):
    client, stub = route
    response = client.post(PREPULL_IMAGES_ENDPOINT, json={"image_refs": [ref]}, headers={TRAINER_AUTH_HEADER: KEY})
    assert response.status_code == 422
    assert stub.requests == []
