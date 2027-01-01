"""The public question set of a Cascade stage, served by GET /v1/cascade/questions?stage=if|maths|code, and the stage's
whole file set once a tournament is completed (stage_file, GET /v1/cascade/stage-files).

The question set is the stage's train file: every row of it, whatever week it is (the weekly pool is drawn after the entry
deadline, so no row is known to be in it when it is served). Not in it: the IF and maths test files (the held-out
questions: a train row whose id is also in the test file is left out too, so no held-out id can appear), the pool, its gate
splits, the code pool audit, and the maths rollouts and SFT traces (the round task's train file carries them). Those files
(the stage's manifest, train and test file, and the code pool audit) are served whole by stage_file only for a completed
tournament, so anyone can recompute its draw (ops/tools/side_tournament/recompute_pool_draw.py). Miners' answers files
(raw or cleaned) are never served: stage_file reads only the stage set's own keys. A code row
keeps only its sample tests: the rest of its tests grade the final. Code has one questions file (train and test are the
same file), so its whole file is its training set.

A row is {"id", "prompt", "extra"}: id is the stage's question id (stages.question_id_key: extra.id for IF, extra.task_id
for maths and code), the id an answers row must use; extra is the row's extra JSON (IF: the constraints; maths: the gold
answer; code: source, url and the sample tests).

The set is frozen (stages.stage_dataset pins it by its manifest's sha256), so the projected file is built once per stage and
version: the train file (and, for IF and maths, the test file) is downloaded, checked against its pinned sha256 and
projected line by line into a cache file (memory stays flat; the maths train file is over 1 GB). Later requests serve that
file."""

import asyncio
import hashlib
import json
import os
import tempfile
from collections.abc import Collection
from dataclasses import dataclass

from core.logging import get_logger
from validator.infrastructure.minio_client import async_minio_client
from validator.side_tournament import stages
from validator.side_tournament.round_test_set import extra_dict
from validator.tasks.datasets.fetch import DataFetchError


logger = get_logger(__name__)

CACHE_DIR_ENV = "SIDE_PUBLIC_QUESTIONS_DIR"
PROJECTION_VERSION = 2  # bump when public_row changes: the cache file name and the ETag carry it


@dataclass(frozen=True)
class QuestionSetFile:
    stage: stages.Stage
    version: str
    path: str
    etag: str


_files: dict[tuple[stages.Stage, str, str], QuestionSetFile] = {}
_locks: dict[stages.Stage, asyncio.Lock] = {}


def cache_dir() -> str:
    return os.getenv(CACHE_DIR_ENV, "").strip() or os.path.join(tempfile.gettempdir(), "cascade_questions")


def public_row(stage: stages.Stage, row: dict) -> dict | None:
    """The public form of a train file row; None for a row with no question id."""
    extra = extra_dict(row.get("extra"))
    qid = extra.get(stages.question_id_key(stage))
    if qid is None:
        return None
    if stage == stages.Stage.CODE:
        tests = extra.get("tests") or []
        extra = {k: v for k, v in extra.items() if k != "tests"}
        extra["tests"] = [t for t in tests if isinstance(t, dict) and t.get("sample")]
    return {"id": str(qid), "prompt": row.get("prompt"), "extra": extra}


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_lines(path: str):
    """The rows of a JSON lines file (also read: a JSON array written one row per line)."""
    with open(path, "rb") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith(b"["):
                line = line[1:]
            if line.endswith(b"]"):
                line = line[:-1]
            line = line.rstrip(b",").strip()
            if line:
                yield json.loads(line)


def heldout_ids(stage: stages.Stage, test_path: str, expected_sha256: str) -> set[str]:
    """The question ids of a stage's test file (the held-out questions), after checking it against its pinned sha256."""
    actual = _sha256(test_path)
    if actual != expected_sha256:
        raise DataFetchError(f"The {stage.value} stage test file has sha256 {actual}, pinned {expected_sha256}")
    key = stages.question_id_key(stage)
    ids = set()
    for row in _json_lines(test_path):
        qid = extra_dict(row.get("extra")).get(key) if isinstance(row, dict) else None
        if qid is not None:
            ids.add(str(qid))
    return ids


def project_file(
    stage: stages.Stage,
    version: str,
    train_path: str,
    expected_sha256: str,
    out_path: str,
    excluded_ids: Collection[str] = frozenset(),
) -> int:
    """Check train_path against its pinned sha256 and write its public rows to out_path (through a temp file, so a half
    written file is never served), leaving out every row whose id is in excluded_ids (the held-out ids). Returns the
    number of questions. Raises DataFetchError on a hash mismatch."""
    actual = _sha256(train_path)
    if actual != expected_sha256:
        raise DataFetchError(f"The {stage.value} stage train file has sha256 {actual}, pinned {expected_sha256}")
    tmp = f"{out_path}.{os.getpid()}.tmp"
    n = 0
    with open(tmp, "w", encoding="utf-8") as out:
        head = {"stage": stage.value, "version": version, "id_field": f"extra.{stages.question_id_key(stage)}"}
        out.write(json.dumps(head, ensure_ascii=False)[:-1] + ', "questions": [')
        for row in _json_lines(train_path):
            public = public_row(stage, row) if isinstance(row, dict) else None
            if public is None or public["id"] in excluded_ids:
                continue
            out.write(("\n" if n == 0 else ",\n") + json.dumps(public, ensure_ascii=False))
            n += 1
        out.write(f'\n], "n_questions": {n}}}\n')
    os.replace(tmp, out_path)
    return n


async def _download(stage: stages.Stage, dataset: stages.StageDataset, name: str, scratch: str) -> str:
    from validator.side_tournament import stage_data

    path = os.path.join(scratch, name)
    try:
        await async_minio_client.download_file(stage_data.dataset_bucket(), dataset.prefix + name, path)
    except Exception as e:  # noqa: BLE001 - the bucket is down: the caller answers 503 and a later call retries
        raise DataFetchError(f"The {stage.value} stage file {name} cannot be read: {e}") from e
    return path


async def question_set_file(stage: stages.Stage | str) -> QuestionSetFile:
    """The stage's projected public question set on disk, built on first use. Raises stages.StageDatasetNotConfigured
    while the stage has no pinned set and DataFetchError while it cannot be read or does not match its pins."""
    from validator.side_tournament import stage_data

    stage = stages.as_stage(stage)
    dataset = stages.stage_dataset(stage)
    key = (stage, dataset.version, dataset.manifest_sha256)
    if key in _files and os.path.exists(_files[key].path):
        return _files[key]
    async with _locks.setdefault(stage, asyncio.Lock()):
        if key in _files and os.path.exists(_files[key].path):
            return _files[key]
        files = await stage_data.stage_files(stage)  # reads and checks the pinned manifest
        tag = f"{stage.value}-{dataset.version}-{files.train_sha256[:16]}-p{PROJECTION_VERSION}"
        directory = cache_dir()
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{tag}.json")
        if not os.path.exists(path):
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                train_path = await _download(stage, dataset, dataset.train_file, scratch)
                excluded: set[str] = set()
                if dataset.test_file != dataset.train_file:
                    test_path = await _download(stage, dataset, dataset.test_file, scratch)
                    excluded = await asyncio.to_thread(heldout_ids, stage, test_path, files.test_sha256)
                    os.remove(test_path)
                n = await asyncio.to_thread(project_file, stage, dataset.version, train_path, files.train_sha256, path, excluded)
            logger.info(f"Cascade public questions: {stage.value} {dataset.version}, {n} questions")
        _files[key] = QuestionSetFile(stage=stage, version=dataset.version, path=path, etag=f'"{tag}"')
        return _files[key]


# --- The stage's whole file set, for a completed tournament (GET /v1/cascade/stage-files) -------------------------------

STAGE_FILE_KINDS = ("manifest", "train", "test", "pool_audit")


class StageFileMissing(LookupError):
    """The stage has no such file (a pool audit for a stage without one)."""


_stage_files: dict[tuple[stages.Stage, str, str, str], QuestionSetFile] = {}


def _checked_sha256(path: str, expected: str, what: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        os.remove(path)
        raise DataFetchError(f"{what} has sha256 {actual}, pinned {expected}")


async def stage_file(stage: stages.Stage | str, kind: str) -> QuestionSetFile:
    """One file of the stage's pinned set on disk, whole, checked against its pin (the manifest against stages.py, the
    train and test file against the manifest, the pool audit against its own pin), downloaded once per version. Only
    the set's own keys (stages.StageDataset) are read. Raises StageFileMissing for a kind the stage has not,
    stages.StageDatasetNotConfigured without a pinned set, DataFetchError when a file cannot be read or is not the
    pinned one."""
    from validator.side_tournament import stage_data

    stage = stages.as_stage(stage)
    if kind not in STAGE_FILE_KINDS:
        raise StageFileMissing(f"unknown stage file {kind!r}")
    dataset = stages.stage_dataset(stage)
    key = (stage, dataset.version, dataset.manifest_sha256, kind)
    if key in _stage_files and os.path.exists(_stage_files[key].path):
        return _stage_files[key]
    if kind == "pool_audit" and dataset.pool_audit_file is None:
        raise StageFileMissing(f"the {stage.value} stage has no pool audit")
    async with _locks.setdefault(stage, asyncio.Lock()):
        if key in _stage_files and os.path.exists(_stage_files[key].path):
            return _stage_files[key]
        if kind == "manifest":
            name, sha256 = stages.DATASET_MANIFEST_NAME, dataset.manifest_sha256
        elif kind == "pool_audit":
            name, sha256 = dataset.pool_audit_file, dataset.pool_audit_sha256
        else:
            files = await stage_data.stage_files(stage)  # reads and checks the pinned manifest
            name = dataset.train_file if kind == "train" else dataset.test_file
            sha256 = files.train_sha256 if kind == "train" else files.test_sha256
        directory = os.path.join(cache_dir(), "stage_files")
        os.makedirs(directory, exist_ok=True)
        tag = f"{stage.value}-{dataset.version}-{kind}-{sha256[:16]}"
        path = os.path.join(directory, f"{tag}-{name}")
        if not os.path.exists(path):
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                downloaded = await _download(stage, dataset, name, scratch)
                await asyncio.to_thread(_checked_sha256, downloaded, sha256, f"The {stage.value} stage file {name}")
                os.replace(downloaded, path)
            logger.info(f"Cascade stage files: {stage.value} {dataset.version} {name} cached")
        _stage_files[key] = QuestionSetFile(stage=stage, version=dataset.version, path=path, etag=f'"{tag}"')
        return _stage_files[key]
