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


def _hk(i: int) -> str:
    return f"5{i:07d}" + "x" * 40


_LONG_400 = (
    'model claude-opus-5-5; API Error: 400 {"type":"error","error":{"type":"invalid_request_error","message":'
    '"The upstream provider rejected the request as invalid"},"request_id":"01MAYHFGY9HPS38GAC3T8FWGRN"}; '
    "CLI stderr: " + "x" * 500
)


def test_every_pair_failing_in_a_36_pair_gate_fits_one_discord_message(monkeypatch):
    sent = _send(monkeypatch)
    hotkeys = [_hk(i) for i in range(9)]
    pairs = [(a, b) for n, a in enumerate(hotkeys) for b in hotkeys[n + 1 :]]
    _notify(unresolved_pairs=pairs, pairs_judged=36, judge_errors=[f"dedup {i}: {_LONG_400}" for i in range(3)])
    text = sent[0]
    assert len(text) <= notifications.DISCORD_MESSAGE_LIMIT
    assert "failed on all 36 pairs" in text
    assert "+24 more" in text
    assert "(+2 other error(s) in the logs)" in text
    assert "SET status='skipped'" in text


def test_flagged_and_failed_pairs_do_not_say_nothing_was_checked(monkeypatch):
    sent = _send(monkeypatch)
    asyncio.run(
        notify_tournament_dedup_review(
            "tourn_x", "text", "r2", [], ["5Aaaaaaaa1"], None, "https://hook",
            unresolved_pairs=[("5Aaaaaaaa1", "5Bbbbbbbb1")], pairs_judged=1, judge_errors=[],
        )
    )
    assert sent[0].startswith("Dedup (R2): functional duplicates flagged, and the Claude judge failed on 1 of 1 pairs")
    assert "nothing was checked" not in sent[0]


def test_send_to_discord_cuts_an_overlong_message(monkeypatch):
    posted: list[dict] = []

    class _Response:
        status_code = 204
        text = ""

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json):
            posted.append(json)
            return _Response()

    monkeypatch.setattr(notifications.httpx, "AsyncClient", _Client)
    asyncio.run(notifications.send_to_discord("https://hook", "y" * 5000))
    assert len(posted[0]["content"]) == notifications.DISCORD_MESSAGE_LIMIT
    assert posted[0]["content"].endswith("(truncated)")


def test_long_cluster_reasons_keep_the_approve_and_skip_lines(monkeypatch):
    from types import SimpleNamespace

    sent = _send(monkeypatch)
    clusters = [SimpleNamespace(basis="t2", members=[_hk(i), _hk(i + 1)], reason="r" * 900) for i in range(8)]
    hotkeys = [_hk(i) for i in range(9)]
    asyncio.run(
        notify_tournament_dedup_review(
            "tourn_x", "text", "r2", clusters, hotkeys, "https://report", "https://hook",
            unresolved_pairs=[(hotkeys[0], hotkeys[1])], pairs_judged=36, judge_errors=["e" * 900],
        )
    )
    assert len(sent[0]) <= notifications.DISCORD_MESSAGE_LIMIT
    assert "SET status='skipped'" in sent[0]
    assert "Full report: https://report" in sent[0]
    assert "SET status='approved'" in sent[0]
    assert "r" * 151 not in sent[0]


def test_clusters_beyond_the_cap_are_counted(monkeypatch):
    from types import SimpleNamespace

    sent = _send(monkeypatch)
    clusters = [SimpleNamespace(basis="t2", members=[_hk(i), _hk(i + 1)], reason="r") for i in range(8)]
    asyncio.run(
        notify_tournament_dedup_review(
            "tourn_x", "text", "r2", clusters, [_hk(i) for i in range(9)], "https://report", "https://hook"
        )
    )
    assert "+4 more cluster(s)" in sent[0]


def test_very_long_report_url_never_cuts_the_approve_and_skip_lines(monkeypatch):
    from types import SimpleNamespace

    sent = _send(monkeypatch)
    clusters = [SimpleNamespace(basis="t2", members=[_hk(0), _hk(1)], reason="r")]
    asyncio.run(
        notify_tournament_dedup_review(
            "tourn_x", "text", "r2", clusters, [_hk(0), _hk(1)], "https://report/" + "u" * 1900, "https://hook"
        )
    )
    assert len(sent[0]) <= notifications.DISCORD_MESSAGE_LIMIT
    assert "SET status='approved'" in sent[0]
    assert "SET status='skipped'" in sent[0]
    assert "u" * 100 not in sent[0]
    assert "see tournament_dedup_reviews.report_url" in sent[0]


def test_presigned_report_url_is_kept(monkeypatch):
    from types import SimpleNamespace

    sent = _send(monkeypatch)
    url = "https://bucket.s3.amazonaws.com/dedup/report.html?" + "X-Amz-Signature=" + "a" * 600
    clusters = [SimpleNamespace(basis="t2", members=[_hk(0), _hk(1)], reason="r")]
    asyncio.run(
        notify_tournament_dedup_review("tourn_x", "text", "r2", clusters, [_hk(0), _hk(1)], url, "https://hook")
    )
    assert f"Full report: {url}" in sent[0]
    assert len(sent[0]) <= notifications.DISCORD_MESSAGE_LIMIT
