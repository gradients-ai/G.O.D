"""The frozen question sets of the Cascade tournament's stages: IF, maths and code (build plan C6).

A stage's file set (ops/tools/side_tournament/build_if_dataset.py, freeze_maths_dataset.py, build_code_dataset.py) lives
in the bucket under stages.stage_dataset(stage).prefix: manifest.json and the files it lists, each with its sha256. The
manifest's own sha256 is pinned in stages.py (or by env), so the whole set is pinned: a manifest of another hash, or a file
whose hash is not the manifest's, is a DataFetchError (the caller holds and retries; nothing is drawn, created or prepped
from it).

IF and maths: train.jsonl and test.jsonl (maths: a frozen copy of one content-service Affine GRPO build, with its
rollouts and SFT columns in the train file). Code: one questions.jsonl, the task's train and test file both (prep keeps
the round's pool rows as the test set and drops every pool question from the train file, round_test_set.side_round_split),
and its pool audit cheatable.json (pinned by its own sha256, bucket only): the ids the pool draw excludes
(pool_audit_exclusions).

Used by the pool draw (driver.load_stage_manifest_source), the task factory (stage_task.create_side_stage_task), prep
(preparation.prepare_text_task, at fresh urls), the maths rollouts of the copy check (driver.load_rollout_chunks) and the
extension and held-out gate records (driver.load_extension_records)."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass

from core.constants.credentials import BUCKET_NAME
from core.logging import get_logger
from validator.infrastructure.minio_client import async_minio_client
from validator.side_tournament import pool
from validator.side_tournament import stages
from validator.tasks.datasets.fetch import DataFetchError


logger = get_logger(__name__)

PRESIGN_SECONDS = 7 * 24 * 3600  # the bucket's presign maximum; prep presigns again, so a stored task url may expire


@dataclass(frozen=True)
class StageFiles:
    """A stage's train and test file at presigned urls (never logged) with the sha256 its manifest gives them."""

    dataset: stages.StageDataset
    train_url: str
    train_sha256: str
    test_url: str
    test_sha256: str

    @property
    def source_ref(self) -> str:
        return self.dataset.source_ref

    @property
    def one_file(self) -> bool:
        return self.dataset.train_file == self.dataset.test_file


def dataset_bucket() -> str:
    return os.getenv(stages.DATASET_BUCKET_ENV, "").strip() or BUCKET_NAME


async def _read_manifest(dataset: stages.StageDataset, bucket: str) -> dict:
    with tempfile.TemporaryDirectory() as scratch:
        path = os.path.join(scratch, stages.DATASET_MANIFEST_NAME)
        try:
            await async_minio_client.download_file(bucket, dataset.manifest_key, path)
        except Exception as e:  # noqa: BLE001 - the bucket is down or the set is not uploaded: hold and retry
            raise DataFetchError(f"The {dataset.stage.value} stage manifest {dataset.manifest_key} cannot be read: {e}") from e
        with open(path, "rb") as f:
            raw = f.read()
    return checked_manifest(dataset, raw)


def checked_manifest(dataset: stages.StageDataset, raw: bytes) -> dict:
    """The stage manifest from its bytes; DataFetchError unless they have the pinned sha256."""
    actual = hashlib.sha256(raw).hexdigest()
    if actual != dataset.manifest_sha256:
        raise DataFetchError(
            f"The {dataset.stage.value} stage manifest {dataset.manifest_key} has sha256 {actual}, "
            f"pinned {dataset.manifest_sha256}"
        )
    return json.loads(raw)


def manifest_file_sha256(manifest: dict, dataset: stages.StageDataset, name: str) -> str:
    """The sha256 the manifest gives one of its files; DataFetchError when it gives none."""
    entry = (manifest.get("files") or {}).get(name) or {}
    sha256 = entry.get("sha256")
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise DataFetchError(f"The {dataset.stage.value} stage manifest {dataset.manifest_key} gives {name} no sha256")
    return sha256


async def stage_files(stage: stages.Stage | str) -> StageFiles:
    """The stage's train and test file at fresh presigned urls, with their pinned hashes. Raises
    stages.StageDatasetNotConfigured while the stage has no version or manifest sha256, DataFetchError when the manifest
    cannot be read, is not the pinned one or lists a file without its hash."""
    dataset = stages.stage_dataset(stage)
    bucket = dataset_bucket()
    manifest = await _read_manifest(dataset, bucket)
    train_sha256 = manifest_file_sha256(manifest, dataset, dataset.train_file)
    test_sha256 = manifest_file_sha256(manifest, dataset, dataset.test_file)
    train_url = await async_minio_client.get_presigned_url(bucket, dataset.prefix + dataset.train_file, PRESIGN_SECONDS)
    test_url = (
        train_url
        if dataset.test_file == dataset.train_file
        else await async_minio_client.get_presigned_url(bucket, dataset.prefix + dataset.test_file, PRESIGN_SECONDS)
    )
    logger.info(f"Side stage {dataset.stage.value}: question set {dataset.source_ref} at {dataset.prefix}")
    return StageFiles(dataset=dataset, train_url=train_url, train_sha256=train_sha256, test_url=test_url, test_sha256=test_sha256)


async def load_stage_datasets(files: StageFiles):
    """(train, test) datasets of the stage's files, each checked against its sha256 (a mismatch is a DataFetchError). A
    one-file stage (code) downloads it once: train and test are the same dataset."""
    from core.models.dataset_models import FileFormat
    from validator.tasks.datasets.preparation import download_and_load_dataset

    train_ds = await download_and_load_dataset(files.train_url, FileFormat.S3, expected_sha256=files.train_sha256)
    if files.one_file:
        return train_ds, train_ds
    test_ds = await download_and_load_dataset(files.test_url, FileFormat.S3, expected_sha256=files.test_sha256)
    return train_ds, test_ds


async def pool_audit_exclusions(files: StageFiles) -> frozenset[str]:
    """The ids the stage's pool audit keeps out of its pool (pool.audit_excluded_ids); empty for a stage with no audit
    pinned. A stage with one pinned fails closed: an audit that cannot be read, is not the pinned file, is not of the
    stage's questions file (its manifest sha256) or is incomplete is a DataFetchError, so the pool holds and is never
    drawn without its exclusions."""
    dataset = files.dataset
    key = dataset.pool_audit_key
    if key is None:
        return frozenset()
    with tempfile.TemporaryDirectory() as scratch:
        path = os.path.join(scratch, os.path.basename(key))
        try:
            await async_minio_client.download_file(dataset_bucket(), key, path)
            with open(path, "rb") as f:
                raw = f.read()
        except Exception as e:  # noqa: BLE001 - the bucket is down or the audit is not uploaded: hold and retry
            raise DataFetchError(f"The {dataset.stage.value} stage pool audit {key} cannot be read: {e}") from e
    return checked_audit_exclusions(dataset, raw, files.test_sha256)


def checked_audit_exclusions(dataset: stages.StageDataset, raw: bytes, questions_sha256: str) -> frozenset[str]:
    """The pool exclusions of a stage's pool audit from its bytes (pool.audit_excluded_ids); DataFetchError unless they
    have the pinned sha256 and are a complete audit of the questions file of questions_sha256."""
    key = dataset.pool_audit_key
    actual = hashlib.sha256(raw).hexdigest()
    if actual != dataset.pool_audit_sha256:
        raise DataFetchError(
            f"The {dataset.stage.value} stage pool audit {key} has sha256 {actual}, pinned {dataset.pool_audit_sha256}"
        )
    try:
        audit = json.loads(raw)
        if not isinstance(audit, dict):
            raise ValueError("not a JSON object")
        # the questions file the pool is drawn from (code: train and test are the one file)
        excluded = pool.audit_excluded_ids(audit, questions_sha256)
    except ValueError as e:
        raise DataFetchError(f"The {dataset.stage.value} stage pool audit {key} cannot be used: {e}") from e
    logger.info(f"Side stage {dataset.stage.value}: pool audit {key} excludes {len(excluded)} questions")
    return excluded
