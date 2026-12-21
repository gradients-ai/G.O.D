import asyncio
from types import SimpleNamespace

import validator.tournament.challenger_code_review as gate
from validator.infrastructure.claude_sandbox import TransientReviewError


def _run(monkeypatch, review):
    participants = [SimpleNamespace(hotkey=h, code_review=None) for h in ("a", "b", "c")]
    recorded = []
    notified = []
    calls = []

    async def get_participants(tournament_id, psql_db):
        return participants

    async def record(tournament_id, hotkey, status, psql_db):
        recorded.append((hotkey, status))

    async def notify(*args, **kwargs):
        notified.append(args)

    async def fake_review(participant, tournament_type):
        calls.append(participant.hotkey)
        return await review(participant)

    monkeypatch.setattr(gate, "get_tournament_participants", get_participants)
    monkeypatch.setattr(gate, "_record", record)
    monkeypatch.setattr(gate, "notify_challenger_code_review", notify)
    monkeypatch.setattr(gate, "review_challenger_code", fake_review)
    tournament = SimpleNamespace(tournament_id="t", tournament_type=SimpleNamespace(value="quant"))
    config = SimpleNamespace(discord_url=None)
    decision = asyncio.run(gate.evaluate_round2_code_reviews(tournament, ["a", "b", "c"], config, None))
    return decision, recorded, notified, calls


def test_transient_api_error_leaves_review_unset_and_stops(monkeypatch):
    async def review(participant):
        raise TransientReviewError("code review: API still failing")

    decision, recorded, notified, calls = _run(monkeypatch, review)
    assert decision.halt is True
    assert recorded == []
    assert notified == []
    assert calls == ["a"]


def test_other_review_failure_still_records_error(monkeypatch):
    async def review(participant):
        raise RuntimeError("no LLM API key set")

    decision, recorded, notified, calls = _run(monkeypatch, review)
    assert decision.halt is True
    assert recorded == [("a", "error"), ("b", "error"), ("c", "error")]
    assert len(notified) == 3
