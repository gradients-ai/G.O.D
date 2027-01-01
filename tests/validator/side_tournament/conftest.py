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
