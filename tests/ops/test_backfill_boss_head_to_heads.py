import sys

import pytest

from ops.tools.tournament import backfill_boss_head_to_heads as backfill


class _FakeDB:
    async def connect(self) -> None: ...

    async def close(self) -> None: ...


decided: list[bool] = []


async def _run(monkeypatch, argv: list[str], stored: dict[str, bool]) -> list[str]:
    cleared: list[str] = []
    decided.clear()

    async def fake_backfill(tournament_id: str, apply: bool, psql_db, decide_affine_prize: bool = False) -> bool:
        decided.append(decide_affine_prize)
        return stored[tournament_id] and apply

    async def fake_clear() -> None:
        cleared.append("cleared")

    monkeypatch.setattr(backfill, "PSQLDB", _FakeDB)
    monkeypatch.setattr(backfill, "load_dotenv", lambda *_: None)
    monkeypatch.setattr(backfill, "backfill_tournament", fake_backfill)
    monkeypatch.setattr(backfill, "clear_latest_details_cache", fake_clear)
    monkeypatch.setattr(sys, "argv", ["backfill", *argv])
    await backfill.main()
    return cleared


@pytest.mark.asyncio
async def test_clears_the_latest_details_cache_once_rows_are_stored(monkeypatch):
    assert await _run(monkeypatch, ["--apply", "t1", "t2"], {"t1": False, "t2": True}) == ["cleared"]


@pytest.mark.asyncio
async def test_leaves_the_cache_when_nothing_is_stored(monkeypatch):
    assert await _run(monkeypatch, ["--apply", "t1"], {"t1": False}) == []


@pytest.mark.asyncio
async def test_a_dry_run_leaves_the_cache(monkeypatch):
    assert await _run(monkeypatch, ["t1"], {"t1": True}) == []


@pytest.mark.asyncio
async def test_the_affine_task_prize_is_decided_only_with_the_flag(monkeypatch):
    await _run(monkeypatch, ["--apply", "t1"], {"t1": False})
    assert decided == [False]

    await _run(monkeypatch, ["--apply", "--decide-affine-prize", "t1"], {"t1": False})
    assert decided == [True]


def test_the_printed_rows_show_the_affine_task_flags(capsys):
    from validator.tournament.models import BossHeadToHeadRecord
    from validator.tournament.models import HeadToHeadOutcome

    def record(hotkey, position, task_id, outcome, affine=False, top=False):
        return BossHeadToHeadRecord(
            hotkey=hotkey, final_position=position, task_id=task_id, round_number=3, outcome=outcome,
            is_affine_task=affine, affine_top_scorer=top,
        )  # fmt: skip

    backfill._print_records(
        [
            record("second", 2, "t1", HeadToHeadOutcome.WIN),
            record("second", 2, "t3", HeadToHeadOutcome.WIN, affine=True),
            record("outsider", None, "t3", HeadToHeadOutcome.WIN, affine=True, top=True),
        ]
    )

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("task t1  win")
    assert lines[1].endswith("task t3  win  affine task")
    assert lines[2].startswith("    place -  outsider") and lines[2].endswith("affine task, top scorer: PRIZE")
    assert "  affine task prize: outsider (place None) on task t3" in lines


TID = "tourn"
WINNER, SECOND, THIRD, CHALLENGER = "5Winner", "5Second", "5Third", "5Challenger"


class _Tool:
    """The tool's reads, faked: a completed tournament with three places and ``stored`` rows."""

    def __init__(self, monkeypatch, stored: list, code_review: str | None = None, winner: str | None = WINNER) -> None:
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from validator.tournament.models import RoundType
        from validator.tournament.models import TournamentData
        from validator.tournament.models import TournamentRoundData
        from validator.tournament.models import TournamentType

        self.tournament = TournamentData(
            tournament_id=TID, tournament_type=TournamentType.TEXT, code_review=code_review, winner_hotkey=winner
        )
        participants = [SimpleNamespace(hotkey=h, final_position=p) for h, p in ((WINNER, 1), (SECOND, 2), (THIRD, 3))]
        boss_round = TournamentRoundData(
            round_id="boss", tournament_id=TID, round_number=4, round_type=RoundType.KNOCKOUT, is_final_round=True
        )
        self.records = AsyncMock(return_value=[])
        self.record = AsyncMock()
        self.review = AsyncMock(return_value=SimpleNamespace(halt=False, disqualified=code_review == "accepted"))
        for name, fake in [
            ("get_tournament", AsyncMock(return_value=self.tournament)),
            ("get_tournament_participants", AsyncMock(return_value=participants)),
            ("get_boss_head_to_heads", AsyncMock(return_value=list(stored))),
            ("get_tournament_rounds", AsyncMock(return_value=[boss_round])),
            (
                "get_tournament_pairs",
                AsyncMock(return_value=[SimpleNamespace(hotkey1=CHALLENGER, hotkey2=backfill.EMISSION_BURN_HOTKEY)]),
            ),
            ("get_tournament_participant", AsyncMock(return_value=SimpleNamespace(hotkey=CHALLENGER))),
            ("resolve_stored_boss_code_review", self.review),
            ("boss_head_to_head_records", self.records),
            ("record_boss_head_to_heads", self.record),
        ]:
            monkeypatch.setattr(backfill, name, fake)


def _third_row():
    from validator.tournament.models import BossHeadToHeadRecord
    from validator.tournament.models import HeadToHeadOutcome

    return BossHeadToHeadRecord(hotkey=THIRD, final_position=3, task_id="t1", round_number=1, outcome=HeadToHeadOutcome.WIN)


@pytest.mark.asyncio
@pytest.mark.parametrize("apply", [False, True])
async def test_no_rows_by_default_stores_both_affine_flags_false(monkeypatch, apply):
    tool = _Tool(monkeypatch, stored=[])

    await backfill.backfill_tournament(TID, apply, None)

    if apply:
        assert tool.record.await_args.kwargs == {"winner": WINNER, "prize_excluded": [], "decide_affine_prize": False}
    else:
        assert tool.records.await_args.kwargs == {"winner": WINNER, "with_affine_prize": False, "prize_excluded": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("apply", [False, True])
async def test_no_rows_with_the_opt_in_decides_the_prize_with_the_completion_exclusion(monkeypatch, apply):
    tool = _Tool(monkeypatch, stored=[], code_review="accepted")

    await backfill.backfill_tournament(TID, apply, None, decide_affine_prize=True)

    excluded = [CHALLENGER]
    if apply:
        assert tool.record.await_args.kwargs == {"winner": WINNER, "prize_excluded": excluded, "decide_affine_prize": True}
    else:
        assert tool.records.await_args.kwargs == {"winner": WINNER, "with_affine_prize": True, "prize_excluded": excluded}


@pytest.mark.asyncio
@pytest.mark.parametrize("decide_affine_prize", [False, True])
async def test_partial_rows_never_decide_the_prize(monkeypatch, decide_affine_prize):
    tool = _Tool(monkeypatch, stored=[_third_row()], code_review="accepted")

    await backfill.backfill_tournament(TID, True, None, decide_affine_prize=decide_affine_prize)

    assert tool.record.await_args.args[1:3] == (SECOND, None)
    assert tool.record.await_args.kwargs["decide_affine_prize"] is False
    tool.review.assert_not_awaited()


@pytest.mark.asyncio
async def test_partial_rows_stored_through_the_real_recorder_get_both_flags_false(monkeypatch):
    """The real record_boss_head_to_heads under the tool: 2nd filled after 3rd's rows has no Affine flags."""
    from unittest.mock import AsyncMock

    import validator.tournament.boss_head_to_heads as bh
    from validator.tournament.crown import HeadToHead
    from validator.tournament.models import HeadToHeadOutcome
    from validator.tournament.models import RoundType
    from validator.tournament.models import TournamentRoundData
    from validator.tournament.models import TournamentTask
    from validator.tournament.round_results import ChallengerHeadToHeads

    _Tool(monkeypatch, stored=[_third_row()])
    monkeypatch.setattr(backfill, "record_boss_head_to_heads", bh.record_boss_head_to_heads)
    stored = []
    round_three = TournamentRoundData(round_id="r3", tournament_id=TID, round_number=3, round_type=RoundType.GROUP)
    affine = TournamentTask(tournament_id=TID, round_id="r3", task_id="t-affine", group_id="g")
    won = HeadToHead.model_construct(task_id="t-affine", outcome=HeadToHeadOutcome.WIN)
    is_affine = AsyncMock(return_value=True)
    for name, fake in [
        ("get_boss_head_to_heads", AsyncMock(return_value=[_third_row()])),
        ("store_boss_head_to_heads", AsyncMock(side_effect=lambda _tid, records, _db: stored.extend(records))),
        ("get_tournament", backfill.get_tournament),
        ("plays_round_plan", AsyncMock(return_value=True)),
        ("get_tournament_rounds", AsyncMock(return_value=[round_three])),
        ("get_tournament_tasks", AsyncMock(return_value=[affine])),
        ("boss_round_tasks_played_by", AsyncMock(return_value=[])),
        (
            "challenger_head_to_heads",
            AsyncMock(return_value=ChallengerHeadToHeads.model_construct(rounds=[won], boss_round=[], faulted_task_ids=[])),
        ),
        ("is_affine_task", is_affine),
    ]:
        monkeypatch.setattr(bh, name, fake)

    await backfill.backfill_tournament(TID, True, None, decide_affine_prize=True)

    is_affine.assert_not_awaited()
    assert [(record.hotkey, record.final_position, record.is_win) for record in stored] == [(SECOND, 2, True)]
    assert not stored[0].is_affine_task and not stored[0].affine_top_scorer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code_review, excluded",
    [(None, []), ("clean", []), ("rejected", []), ("accepted", [CHALLENGER]), ("error", None)],
)
async def test_the_prize_exclusion_follows_the_stored_code_review(monkeypatch, code_review, excluded):
    from types import SimpleNamespace

    tool = _Tool(monkeypatch, stored=[], code_review=code_review)
    tool.review.return_value = SimpleNamespace(
        halt=code_review == "error", disqualified=code_review == "accepted", replacement_hotkey=None
    )

    assert await backfill.prize_excluded(tool.tournament, None) == excluded


@pytest.mark.asyncio
async def test_a_tournament_that_ended_after_round_three_excludes_nobody(monkeypatch):
    from unittest.mock import AsyncMock

    tool = _Tool(monkeypatch, stored=[], code_review="accepted")
    monkeypatch.setattr(backfill, "get_tournament_rounds", AsyncMock(return_value=[]))

    assert await backfill.prize_excluded(tool.tournament, None) == []


@pytest.mark.asyncio
async def test_the_opt_in_without_tournament_ids_exits_and_changes_nothing(monkeypatch, capsys):
    from unittest.mock import AsyncMock

    latest = AsyncMock()
    monkeypatch.setattr(backfill, "get_latest_completed_tournament", latest)

    with pytest.raises(SystemExit) as exited:
        await _run(monkeypatch, ["--apply", "--decide-affine-prize"], {})

    assert exited.value.code != 0
    assert "--decide-affine-prize needs explicit tournament ids" in capsys.readouterr().err
    assert decided == []
    latest.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("apply", [False, True])
async def test_empty_second_and_third_with_the_opt_in_still_decide_the_prize(monkeypatch, apply):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    tool = _Tool(monkeypatch, stored=[])
    winner_only = AsyncMock(return_value=[SimpleNamespace(hotkey=WINNER, final_position=1)])
    monkeypatch.setattr(backfill, "get_tournament_participants", winner_only)

    await backfill.backfill_tournament(TID, apply, None, decide_affine_prize=True)

    called = tool.record if apply else tool.records
    assert called.await_args.args[1:3] == (None, None)
    assert called.await_args.kwargs["winner"] == WINNER


@pytest.mark.asyncio
async def test_empty_second_and_third_without_the_opt_in_is_nothing_to_backfill(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    tool = _Tool(monkeypatch, stored=[])
    winner_only = AsyncMock(return_value=[SimpleNamespace(hotkey=WINNER, final_position=1)])
    monkeypatch.setattr(backfill, "get_tournament_participants", winner_only)

    assert await backfill.backfill_tournament(TID, True, None) is False

    tool.record.assert_not_awaited()
    tool.records.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("apply", [False, True])
async def test_the_opt_in_on_a_tournament_without_a_winner_is_refused(monkeypatch, capsys, apply):
    tool = _Tool(monkeypatch, stored=[], winner=None)

    assert await backfill.backfill_tournament(TID, apply, None, decide_affine_prize=True) is False

    assert "REFUSED: the tournament has no winner yet" in capsys.readouterr().out
    tool.record.assert_not_awaited()
    tool.records.assert_not_awaited()
    tool.review.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_opt_in_on_a_tournament_with_a_winner_says_it_will_decide_then_proceeds(monkeypatch, capsys):
    tool = _Tool(monkeypatch, stored=[])

    await backfill.backfill_tournament(TID, True, None, decide_affine_prize=True)

    assert f"This WILL DECIDE the Affine task prize for {TID}" in capsys.readouterr().out
    assert tool.record.await_args.kwargs["decide_affine_prize"] is True
