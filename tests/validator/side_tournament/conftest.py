import pytest

from validator.side_tournament import contamination


@pytest.fixture(autouse=True)
def no_benchmark_downloads(monkeypatch):
    """No benchmark pool is downloaded in tests: the contamination index is empty unless a test sets LOADERS."""
    monkeypatch.setattr(contamination, "LOADERS", {})
    contamination._INDEX_CACHE.clear()
    contamination._SET_CACHE.clear()
