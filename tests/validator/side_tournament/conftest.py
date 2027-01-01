import pytest

from validator.side_tournament import contamination


@pytest.fixture(autouse=True)
def no_benchmark_downloads(monkeypatch):
    """No benchmark pool is downloaded or read in tests: the contamination index is empty unless a test sets LOADERS or
    HASHES_PATH."""
    monkeypatch.setattr(contamination, "LOADERS", {})
    monkeypatch.setattr(contamination, "HASHES_PATH", None)
    contamination._INDEX_CACHE.clear()
    contamination._SET_CACHE.clear()


@pytest.fixture(autouse=True)
def in_memory_benchmark_attempts(monkeypatch):
    """The gates' attempt rows (side_sql.get_side_gate_attempts / set_side_gate_attempt) in memory; background runs
    (benchmark_jobs) waited for long enough that a fake run finishes within its step; no backoff unless a test sets one."""
    import validator.db.sql.side_tournament as side_sql
    from validator.side_tournament import benchmark_jobs
    from validator.side_tournament import gates

    rows: dict[tuple, dict] = {}

    async def get(tournament_id, db, round_number=None):
        return [
            {"round_number": r, "key": k, "label": label, "details": dict(details)}
            for (t, r, k, label), details in rows.items()
            if t == tournament_id and (round_number is None or r == round_number)
        ]

    async def put(tournament_id, round_number, key, label, details, db):
        rows[(tournament_id, round_number, key, label)] = dict(details)

    monkeypatch.setattr(side_sql, "get_side_gate_attempts", get)
    monkeypatch.setattr(side_sql, "set_side_gate_attempt", put)
    monkeypatch.setattr(benchmark_jobs, "GRACE_S", 30.0)
    monkeypatch.setattr(benchmark_jobs, "_JOBS", {})
    monkeypatch.setattr(gates, "GATE_RETRY_BASE_S", 0.0)
    return rows
