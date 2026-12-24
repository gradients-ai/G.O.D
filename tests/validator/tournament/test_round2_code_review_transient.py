import asyncio
from types import SimpleNamespace

import pytest

import validator.tournament.challenger_code_review as gate
from validator.infrastructure.claude_sandbox import TransientReviewError


@pytest.fixture(autouse=True)
def _clear_backoff():
    gate._transient_retry_at.clear()
    gate._transient_alerted_at.clear()
    yield
    gate._transient_retry_at.clear()
    gate._transient_alerted_at.clear()


def _run(monkeypatch, review, participants=None, clock=None):
    participants = participants or [SimpleNamespace(hotkey=h, code_review=None) for h in ("a", "b", "c")]
    recorded = []
    notified = []
    paused = []
    calls = []

    async def get_participants(tournament_id, psql_db):
        return participants

    async def record(tournament_id, hotkey, status, psql_db):
        recorded.append((hotkey, status))

    async def notify(*args, **kwargs):
        notified.append(args)

    async def notify_paused(*args, **kwargs):
        paused.append(args)

    async def fake_review(participant, tournament_type):
        calls.append(participant.hotkey)
        return await review(participant)

    monkeypatch.setattr(gate, "get_tournament_participants", get_participants)
    monkeypatch.setattr(gate, "_record", record)
    monkeypatch.setattr(gate, "notify_challenger_code_review", notify)
    monkeypatch.setattr(gate, "notify_challenger_code_review_paused", notify_paused)
    monkeypatch.setattr(gate, "review_challenger_code", fake_review)
    if clock is not None:
        monkeypatch.setattr(gate.time, "monotonic", lambda: clock[0])
    tournament = SimpleNamespace(tournament_id="t", tournament_type=SimpleNamespace(value="quant"))
    config = SimpleNamespace(discord_url="http://discord")
    decision = asyncio.run(gate.evaluate_round2_code_reviews(tournament, ["a", "b", "c"], config, None))
    return decision, recorded, notified, paused, calls


async def _transient(participant):
    raise TransientReviewError("code review: API still failing")


def test_transient_api_error_leaves_review_unset_and_stops(monkeypatch):
    decision, recorded, notified, paused, calls = _run(monkeypatch, _transient)
    assert decision.halt is True
    assert recorded == []
    assert notified == []
    assert calls == ["a"]
    assert len(paused) == 1
    assert paused[0][2] == ["a", "b", "c"]


def test_clean_entrant_is_kept_when_a_later_one_hits_a_transient_error(monkeypatch):
    async def review(participant):
        if participant.hotkey == "a":
            return SimpleNamespace(flagged=False, needs_review=False)
        raise TransientReviewError("down")

    decision, recorded, notified, paused, calls = _run(monkeypatch, review)
    assert decision.halt is True
    assert recorded == [("a", "clean")]
    assert calls == ["a", "b"]
    assert paused[0][2] == ["b", "c"]


def test_retry_wait_stays_inside_the_sandbox_outage_window():
    from validator.infrastructure.claude_sandbox import OUTAGE_WINDOW_S

    assert gate.TRANSIENT_RETRY_DELAY_S < OUTAGE_WINDOW_S


def test_waits_before_retrying_and_alerts_once_per_hour(monkeypatch):
    clock = [1000.0]
    _, _, _, paused, calls = _run(monkeypatch, _transient, clock=clock)
    assert calls == ["a"] and len(paused) == 1

    clock[0] += gate.TRANSIENT_RETRY_DELAY_S - 1
    decision, _, _, paused, calls = _run(monkeypatch, _transient, clock=clock)
    assert decision.halt is True
    assert calls == [] and paused == []

    clock[0] += 1
    _, _, _, paused, calls = _run(monkeypatch, _transient, clock=clock)
    assert calls == ["a"] and paused == []

    clock[0] += gate.TRANSIENT_ALERT_INTERVAL_S
    _, _, _, paused, calls = _run(monkeypatch, _transient, clock=clock)
    assert calls == ["a"] and len(paused) == 1


def test_success_clears_the_wait(monkeypatch):
    clock = [1000.0]
    _run(monkeypatch, _transient, clock=clock)
    clock[0] += gate.TRANSIENT_RETRY_DELAY_S

    async def clean(participant):
        return SimpleNamespace(flagged=False, needs_review=False)

    decision, recorded, _, _, calls = _run(monkeypatch, clean, clock=clock)
    assert decision.halt is False
    assert calls == ["a", "b", "c"]
    assert gate._transient_retry_at == {} and gate._transient_alerted_at == {}


def test_other_review_failure_still_records_error(monkeypatch):
    async def review(participant):
        raise RuntimeError("no LLM API key set")

    decision, recorded, notified, paused, calls = _run(monkeypatch, review)
    assert decision.halt is True
    assert recorded == [("a", "error"), ("b", "error"), ("c", "error")]
    assert len(notified) == 3
    assert paused == []


def test_transient_error_from_the_query_reaches_the_gate(monkeypatch, tmp_path):
    import validator.infrastructure.challenger_code_review as infra

    async def failing_query(*args, **kwargs):
        raise TransientReviewError("routing_unavailable")

    monkeypatch.setattr(infra, "_import_claude_sdk", lambda: (lambda **kw: SimpleNamespace(**kw), object, None))
    monkeypatch.setattr(infra, "run_review_query", failing_query)
    with pytest.raises(TransientReviewError):
        asyncio.run(infra._run_claude(tmp_path, "quant", []))
