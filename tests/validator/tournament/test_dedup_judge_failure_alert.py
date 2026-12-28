import asyncio

from validator.tournament import notifications
from validator.tournament.notifications import notify_tournament_dedup_review


def _send(monkeypatch) -> list[str]:
    sent: list[str] = []

    async def fake_send(url, text):
        sent.append(text)

    monkeypatch.setattr(notifications, "send_to_discord", fake_send)
    return sent


def _notify(**kwargs):
    asyncio.run(notify_tournament_dedup_review("tourn_x", "text", "tourn_x_round_002", [], [], None, "https://hook", **kwargs))


def test_judge_failing_on_every_pair_is_an_error_not_zero_flags(monkeypatch):
    sent = _send(monkeypatch)
    _notify(
        unresolved_pairs=[("5Aaaaaaaa1", "5Bbbbbbbb1"), ("5Aaaaaaaa1", "5Cccccccc1")],
        pairs_judged=2,
        judge_errors=["dedup 5Aaaaaaa vs 5Bbbbbbb: model claude-opus-5-5; API Error: 400 rejected"],
    )
    text = sent[0]
    assert text.startswith("Dedup (R2): ERROR, the Claude judge failed on all 2 pairs; nothing was checked.")
    assert "Judge error: dedup 5Aaaaaaa vs 5Bbbbbbb: model claude-opus-5-5; API Error: 400 rejected" in text
    assert "No verdict (2): 5Aaaaaaa vs 5Bbbbbbb, 5Aaaaaaa vs 5Ccccccc" in text
    assert "functional duplicates flagged" not in text


def test_partial_judge_failure_names_the_share(monkeypatch):
    sent = _send(monkeypatch)
    _notify(unresolved_pairs=[("5Aaaaaaaa1", "5Bbbbbbbb1")], pairs_judged=36, judge_errors=[])
    assert sent[0].startswith("Dedup (R2): the Claude judge failed on 1 of 36 pairs;")


def test_flagged_without_failures_keeps_the_duplicate_headline(monkeypatch):
    sent = _send(monkeypatch)
    _notify()
    assert sent[0].startswith("Dedup (R2): functional duplicates flagged;")
    assert "No verdict" not in sent[0]
