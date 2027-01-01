"""Full-size Cascade answers, end to end: a repo with a 1 GiB stage and 2 GiB in all, through the repo fetch, the size
caps, the streamed read, the streamed clean and grade, the review's load and profile, and the delivery upload.

Skipped unless --run-slow. It needs about 7 GB of disk and, at full size, a few GB of memory (the review's load holds a
stage's rows as Python objects). CASCADE_ANSWERS_TEST_MB sets the largest stage (default 1024; the other two stages get
half each, so the entry is twice it). Run, and read the printed wall times and peak RSS:

    CASCADE_ANSWERS_TEST_MB=1024 pytest -s --run-slow -p no:randomly tests/validator/side_tournament/test_full_size_answers.py
"""

import asyncio
import json
import os
import resource
import time
from pathlib import Path

import pytest

from validator.side_tournament import prep_worker
from validator.side_tournament import repo_answers
from validator.side_tournament import reveal
from validator.side_tournament.answers_audit import profile_answers

from .repo_fixtures import commit_all


pytestmark = pytest.mark.slow

MIB = 1 << 20
FILE_BYTES = 90 * 1000 * 1000  # each file under GitHub's 100 MB limit
COMPLETION_CHARS = 1000


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB


def _write_stage(root: Path, stage: str, total_bytes: int) -> int:
    """answers/<stage>/part-NNN.json files of about total_bytes together, written a row at a time; returns the rows."""
    folder = root / "answers" / stage
    folder.mkdir(parents=True)
    rows = written = part = 0
    while written < total_bytes:
        path = folder / f"part-{part:03d}.json"
        size = 0
        with open(path, "w") as out:
            out.write("[")
            first = True
            while size < FILE_BYTES and written + size < total_bytes:
                text = f"step {rows}: " + ("reasoning " * (COMPLETION_CHARS // 10)) + f"\\boxed{{{rows % 97}}}"
                line = ("" if first else ",") + json.dumps({"id": f"{stage}-{rows % 50000}", "completion": text})
                out.write(line)
                size += len(line)
                rows += 1
                first = False
            out.write("]")
        written += path.stat().st_size
        part += 1
    return rows


def test_a_full_size_entry_goes_through_end_to_end(tmp_path, monkeypatch):
    stage_mib = int(os.environ.get("CASCADE_ANSWERS_TEST_MB", "1024"))
    sizes = {"if": stage_mib * MIB, "maths": stage_mib * MIB // 2, "code": stage_mib * MIB // 2}
    timings: dict[str, float] = {}
    rss: dict[str, float] = {}

    def phase(name, started):
        timings[name] = time.monotonic() - started
        rss[name] = _peak_rss_mib()

    started = time.monotonic()
    source = tmp_path / "miner"
    source.mkdir()
    (source / "train.py").write_text("print('train')\n")
    row_counts = {stage: _write_stage(source, stage, size) for stage, size in sizes.items()}
    commit = commit_all(source)
    phase("generate + commit", started)

    started = time.monotonic()
    monkeypatch.setattr(repo_answers, "build_authenticated_git_url", lambda url, token: str(source))
    monkeypatch.setattr(repo_answers, "git_subprocess_env", lambda: {**os.environ, "GIT_ALLOW_PROTOCOL": "file"})
    checkout = tmp_path / "checkout"
    repo_answers.fetch_repo_at_commit("https://github.com/o/r", commit, None, str(checkout))
    phase("fetch at commit", started)

    started = time.monotonic()
    listing = repo_answers.list_answers(checkout)
    assert listing.rejected_reason is None
    assert all(item.rejected_reason is None for item in listing.stages.values())
    assert listing.total_bytes <= repo_answers.MAX_ENTRY_ANSWERS_BYTES
    phase("list + caps", started)

    started = time.monotonic()
    raw = {}
    for stage, stage_listing in listing.stages.items():
        raw[stage] = str(tmp_path / f"{stage}.raw.json")
        assert repo_answers.read_stage(stage_listing, raw[stage]).rows == row_counts[stage]
    phase("read stages (streamed)", started)

    started = time.monotonic()
    cleaned = {}
    for stage, path in raw.items():
        train_ids = {f"{stage}-{i}" for i in range(50000)}
        pool_ids = {f"{stage}-{i}" for i in range(0, 50000, 100)}
        cleaned[stage], reports = prep_worker.clean_and_grade(
            path, train_ids, pool_ids, stage, {}, str(tmp_path / f"{stage}.cleaned.json"), grader=lambda c, **k: [0.0] * len(c)
        )
        assert reports.clean.rows_submitted == row_counts[stage] and reports.clean.dropped_pool > 0
        os.remove(path)
    phase("clean + grade (streamed)", started)

    started = time.monotonic()
    rows = list(prep_worker.iter_json_list(cleaned["if"], max_bytes=reveal.NO_CAP))
    profile = profile_answers(rows, "if")
    assert profile.rows == len(rows)
    del rows
    phase("review input: load the largest stage + profile", started)

    started = time.monotonic()
    stored = {}

    async def upload(bucket, key, path):
        stored[key] = os.path.getsize(path)
        return True

    monkeypatch.setattr(reveal.async_minio_client, "upload_file", upload, raising=False)
    for stage, path in cleaned.items():
        asyncio.run(reveal.upload_stage_file("t1", "hk1", stage, path))
    assert set(stored) == {reveal.cleaned_object_key("t1", "hk1", stage) for stage in sizes}
    phase("delivery upload", started)

    print(f"\nanswers: {stage_mib} MiB largest stage, {listing.total_bytes / MIB:,.0f} MiB entry, rows {row_counts}")
    for name in timings:
        print(f"  {name:48s} {timings[name]:8.1f} s   peak RSS so far {rss[name]:8.0f} MiB")
