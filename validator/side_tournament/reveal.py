"""Reveal of the Cascade tournament: after the deadline, read each entrant's answers files from its training repo at the
commit it entered with (repo_answers: answers/<stage>/*.json), check them against the caps, and store each stage's rows
in the bucket at side/<tournament_id>/<stage>/<hotkey>/raw.json. The commit pins the contents, as it pins the code.

Every other file of the repo at the commit is scanned for crown benchmark item text (contamination.scan_repo; stored in
side_submissions.benchmark_scan, a heavy match holds the entry after its code review).

A stage over its cap, with a Git LFS pointer, a symlink out of the repo or a file that is not an answers list is rejected
with a reason (that stage only: side_submission_answers.rejected_reason). An entry over the entry cap is rejected
(side_submissions.rejected_reason). A failed fetch or upload is only retried on the next pass: nothing is recorded.
Files are streamed to and from the bucket: no step holds a whole file in memory (read_rows holds its rows only).
"""

import asyncio
import json
import os
import sys
import tempfile

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
import validator.infrastructure.service_constants as service_cst
from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.infrastructure.minio_client import async_minio_client
from validator.side_tournament import clean
from validator.side_tournament import contamination
from validator.side_tournament import repo_answers
from validator.side_tournament.prep_worker import iter_json_list


logger = get_logger(__name__)

# The validator's own files (raw.json, cleaned.json) are not capped again: a cleaned file's "score" fields may take it
# a little past the miner's cap.
NO_CAP = sys.maxsize


class RevealRejected(Exception):
    """The submission is rejected for good (the reason goes to the db)."""


class RevealRetry(Exception):
    """A transient failure (network, bucket): nothing is recorded and the next pass tries again."""


def _prefix(tournament_id: str, hotkey: str, stage: str | None) -> str:
    """side/<tournament>/<hotkey> (single stage) or side/<tournament>/<stage>/<hotkey> (a cascade stage's file)."""
    return f"side/{tournament_id}/{hotkey}" if stage is None else f"side/{tournament_id}/{stage}/{hotkey}"


def raw_object_key(tournament_id: str, hotkey: str, stage: str | None = None) -> str:
    return f"{_prefix(tournament_id, hotkey, stage)}/raw.json"


def cleaned_object_key(tournament_id: str, hotkey: str, stage: str | None = None) -> str:
    return f"{_prefix(tournament_id, hotkey, stage)}/cleaned.json"


async def upload_path(object_key: str, path: str) -> None:
    if not await async_minio_client.upload_file(service_cst.BUCKET_NAME, object_key, path):
        raise RevealRetry(f"upload of {object_key} failed")


async def _upload_bytes(object_key: str, data: bytes) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        path = os.path.join(scratch, "file.json")
        with open(path, "wb") as f:
            f.write(data)
        await upload_path(object_key, path)


async def download_to(object_key: str, path: str) -> str:
    """Download a bucket object to path (streamed to disk); returns path."""
    await async_minio_client.download_file(service_cst.BUCKET_NAME, object_key, path)
    return path


async def read_rows(object_key: str) -> list:
    """The rows of a stored answers file (a JSON list), parsed one by one from a file on disk: memory is the rows, never
    the file's bytes or text as well."""
    with tempfile.TemporaryDirectory() as scratch:
        path = await download_to(object_key, os.path.join(scratch, "rows.json"))
        max_item_chars = clean.MAX_ANSWERS_ROW_CHARS + clean.STORED_ROW_SLACK_CHARS  # a stored file: rows passed the cap
        return await asyncio.to_thread(lambda: list(iter_json_list(path, max_bytes=NO_CAP, max_item_chars=max_item_chars)))


async def reveal_entry_answers(tournament_id: str, submission: dict, github_token: str | None, psql_db: PSQLDB) -> str:
    """Read one entrant's answers from its repo at its commit: 'revealed' (every stage with files stored or rejected),
    'rejected' (the entry is over the entry cap) or 'retry' (the repo or the bucket could not be reached)."""
    hotkey = submission["hotkey"]
    records: dict[str, dict] = {}
    try:
        with tempfile.TemporaryDirectory(prefix="side-answers-") as scratch:
            checkout = os.path.join(scratch, "repo")
            try:
                await asyncio.to_thread(
                    repo_answers.fetch_repo_at_commit, submission["repo"], submission["commit_hash"], github_token, checkout
                )
            except repo_answers.RepoFetchError as e:
                raise RevealRetry(f"the repo could not be fetched at {submission['commit_hash']}: {e}") from e
            listing = await asyncio.to_thread(repo_answers.list_answers, checkout)
            if listing.rejected_reason:
                raise RevealRejected(listing.rejected_reason)
            try:  # the repo's files against the crown benchmarks' items (contamination.scan_repo); a hold comes later
                benchmark_scan = await asyncio.to_thread(contamination.scan_repo, checkout)
            except Exception as e:  # noqa: BLE001 - a benchmark pool that cannot be loaded: retried, never unscanned
                raise RevealRetry(f"the benchmark scan of the repo could not run: {e}") from e
            for stage, stage_listing in listing.stages.items():
                out = os.path.join(scratch, f"{stage}.json")
                try:
                    read = await asyncio.to_thread(repo_answers.read_stage, stage_listing, out)
                except repo_answers.StageRejected as e:
                    records[stage] = {"answers_sha256": "", "rejected_reason": str(e)}
                    continue
                key = raw_object_key(tournament_id, hotkey, stage)
                await upload_path(key, out)
                os.remove(out)
                records[stage] = {"answers_sha256": read.sha256, "answers_object_key": key, "rows_submitted": read.rows}
    except RevealRejected as e:
        logger.warning(f"Rejecting the answers of {hotkey} in {tournament_id}: {e}")
        await side_sql.mark_side_submission_rejected(tournament_id, hotkey, str(e), psql_db)
        return "rejected"
    except RevealRetry as e:
        logger.warning(f"Reading the answers of {hotkey} in {tournament_id} will be retried: {e}")
        return "retry"
    await side_sql.record_side_repo_answers(tournament_id, hotkey, records, psql_db, benchmark_scan=benchmark_scan)
    summary = ", ".join(
        f"{stage}: {r['rows_submitted']} rows" if "rows_submitted" in r else f"{stage}: rejected ({r['rejected_reason']})"
        for stage, r in records.items()
    )
    logger.info(f"Read the answers of {hotkey} in {tournament_id} from its repo: {summary or 'no answers files'}")
    return "revealed"


async def upload_stage_answers(tournament_id: str, hotkey: str, stage: str, cleaned: list[dict]) -> str:
    """Store a cascade stage's cleaned rows at side/<tournament>/<stage>/<hotkey>/cleaned.json; returns the object key. The
    driver points the stage's round task node at it when the round is created. Raises RevealRetry when the upload fails."""
    key = cleaned_object_key(tournament_id, hotkey, stage)
    with tempfile.TemporaryDirectory() as scratch:
        path = os.path.join(scratch, "cleaned.json")
        await asyncio.to_thread(write_rows, path, cleaned)
        await upload_path(key, path)
    return key


async def upload_stage_file(tournament_id: str, hotkey: str, stage: str, path: str) -> str:
    """Store a cascade stage's cleaned file (a JSON list on disk, written by prep_worker.clean_and_grade) as
    side/<tournament>/<stage>/<hotkey>/cleaned.json; returns the object key. Raises RevealRetry when the upload fails."""
    key = cleaned_object_key(tournament_id, hotkey, stage)
    await upload_path(key, path)
    return key


def write_rows(path: str, rows) -> None:
    """Write rows as one JSON list, a row at a time."""
    with open(path, "w", encoding="utf-8") as out:
        out.write("[")
        for index, row in enumerate(rows):
            out.write(("," if index else "") + json.dumps(row, ensure_ascii=False))
        out.write("]")


async def upload_cleaned_answers(tournament_id: str, hotkey: str, cleaned: list[dict], psql_db: PSQLDB) -> int:
    """Store the cleaned rows as cleaned.json and set it as answers_url on this hotkey's task nodes in the tournament's
    rounds. Returns the number of tasks updated. Raises RevealRetry when the upload fails."""
    key = cleaned_object_key(tournament_id, hotkey)
    await _upload_bytes(key, json.dumps(cleaned, ensure_ascii=False).encode("utf-8"))
    url = async_minio_client.get_public_url(service_cst.BUCKET_NAME, key)
    updated = 0
    for round_data in await tournament_sql.get_tournament_rounds(tournament_id, psql_db):
        for tournament_task in await tournament_sql.get_tournament_tasks(round_data.round_id, psql_db):
            await task_sql.set_answers_url(str(tournament_task.task_id), hotkey, url, psql_db)
            updated += 1
    logger.info(f"Set cleaned answers of {hotkey} on {updated} tasks of {tournament_id}")
    return updated
