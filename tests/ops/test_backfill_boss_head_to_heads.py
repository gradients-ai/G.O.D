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
