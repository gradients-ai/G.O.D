import sys

import pytest

from ops.tools.tournament import backfill_boss_head_to_heads as backfill


class _FakeDB:
    async def connect(self) -> None: ...

    async def close(self) -> None: ...


async def _run(monkeypatch, argv: list[str], stored: dict[str, bool]) -> list[str]:
    cleared: list[str] = []

    async def fake_backfill(tournament_id: str, apply: bool, psql_db) -> bool:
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
