"""The public question set of a Cascade stage, served by GET /v1/cascade/questions?stage=if|maths|code.

Only the stage's train file is public: every row of it, whatever week it is (the weekly pool is drawn after the entry
deadline, so no row is known to be in it when it is served). Never served: the IF and maths test files (their questions are
pool candidates only), the pool, its gate splits, the code pool audit, and the maths rollouts and SFT traces (the round
task's train file carries them). A code row keeps only its sample tests: the rest of its tests grade the final.

A row is {"id", "prompt", "extra"}: id is the stage's question id (stages.question_id_key: extra.id for IF, extra.task_id
for maths and code), the id an answers row must use; extra is the row's extra JSON (IF: the constraints; maths: the gold
answer; code: source, url and the sample tests).

The set is frozen (stages.stage_dataset pins it by its manifest's sha256), so the projected file is built once per stage and
version: the train file is downloaded, checked against its pinned sha256 and projected line by line into a cache file
(memory stays flat; the maths train file is over 1 GB). Later requests serve that file."""

import asyncio
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass

from core.logging import get_logger
from validator.infrastructure.minio_client import async_minio_client
from validator.side_tournament import stages
from validator.side_tournament.round_test_set import extra_dict
from validator.tasks.datasets.fetch import DataFetchError


logger = get_logger(__name__)

CACHE_DIR_ENV = "SIDE_PUBLIC_QUESTIONS_DIR"
PROJECTION_VERSION = 1  # bump when public_row changes: the cache file name and the ETag carry it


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


def project_file(stage: stages.Stage, version: str, train_path: str, expected_sha256: str, out_path: str) -> int:
    """Check train_path against its pinned sha256 and write its public rows to out_path (through a temp file, so a half
    written file is never served). Returns the number of questions. Raises DataFetchError on a hash mismatch."""
    digest = hashlib.sha256()
    with open(train_path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise DataFetchError(f"The {stage.value} stage train file has sha256 {digest.hexdigest()}, pinned {expected_sha256}")
    tmp = f"{out_path}.{os.getpid()}.tmp"
    n = 0
    with open(tmp, "w", encoding="utf-8") as out:
        head = {"stage": stage.value, "version": version, "id_field": f"extra.{stages.question_id_key(stage)}"}
        out.write(json.dumps(head, ensure_ascii=False)[:-1] + ', "questions": [')
        for row in _json_lines(train_path):
            public = public_row(stage, row) if isinstance(row, dict) else None
            if public is None:
                continue
            out.write(("\n" if n == 0 else ",\n") + json.dumps(public, ensure_ascii=False))
            n += 1
        out.write(f'\n], "n_questions": {n}}}\n')
    os.replace(tmp, out_path)
    return n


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
                train_path = os.path.join(scratch, dataset.train_file)
                try:
                    await async_minio_client.download_file(
                        stage_data.dataset_bucket(), dataset.prefix + dataset.train_file, train_path
                    )
                except Exception as e:  # noqa: BLE001 - the bucket is down: the caller answers 503 and a later call retries
                    raise DataFetchError(f"The {stage.value} stage train file cannot be read: {e}") from e
                n = await asyncio.to_thread(project_file, stage, dataset.version, train_path, files.train_sha256, path)
            logger.info(f"Cascade public questions: {stage.value} {dataset.version}, {n} questions")
        _files[key] = QuestionSetFile(stage=stage, version=dataset.version, path=path, etag=f'"{tag}"')
        return _files[key]
