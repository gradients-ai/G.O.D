"""Reveal of the affine answers side tournament: after the deadline, fetch each committed answers file, check it against the
committed sha256 and the caps, and store the raw bytes in the bucket at side/<tournament_id>/<hotkey>/raw.json.

A mismatch, an oversize file or a file that is not an answers list rejects the submission with a reason (side_submissions.
rejected_reason). A failed download or upload is only retried on the next pass: nothing is recorded.
After the clean step, upload_cleaned_answers stores cleaned.json and points the hotkey's round task nodes at it.
"""

import asyncio
import hashlib
import ipaddress
import json
import os
import socket
import tempfile
from datetime import datetime
from datetime import timezone
from urllib.parse import urlparse

import httpx

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
import validator.infrastructure.service_constants as service_cst
from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.infrastructure.minio_client import async_minio_client
from validator.side_tournament.clean import MAX_ANSWERS_BYTES
from validator.side_tournament.clean import AnswersFormatError
from validator.side_tournament.clean import parse_answers


logger = get_logger(__name__)

DOWNLOAD_TIMEOUT_SECONDS = 600.0
CONNECT_TIMEOUT_SECONDS = 15.0
CHUNK_BYTES = 1024 * 1024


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


def _is_public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return ip.is_global and not ip.is_multicast


async def check_url_is_public(url: str) -> None:
    """The url is miner-supplied: https only, and every address the host resolves to must be public (no internal services)."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise RevealRejected("answers_url is not an https url")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except OSError as e:
        raise RevealRetry(f"could not resolve {parsed.hostname}: {e}") from e
    if not infos or not all(_is_public_ip(info[4][0]) for info in infos):
        raise RevealRejected("answers_url does not point at a public address")


async def download_answers(url: str, max_bytes: int = MAX_ANSWERS_BYTES, timeout: float = DOWNLOAD_TIMEOUT_SECONDS) -> bytes:
    """Stream the file, stopping as soon as it passes the cap. Redirects are not followed."""
    await check_url_is_public(url)
    buffer = bytearray()

    async def fetch() -> None:
        async with httpx.AsyncClient(timeout=httpx.Timeout(CONNECT_TIMEOUT_SECONDS, read=60.0), follow_redirects=False) as client:
            async with client.stream("GET", url) as response:
                if response.status_code != 200:
                    raise RevealRetry(f"answers_url answered HTTP {response.status_code}")
                declared = response.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > max_bytes:
                    raise RevealRejected(f"answers file is {declared} bytes, over the cap of {max_bytes}")
                async for chunk in response.aiter_bytes(CHUNK_BYTES):
                    buffer.extend(chunk)
                    if len(buffer) > max_bytes:
                        raise RevealRejected(f"answers file is over the cap of {max_bytes} bytes")

    try:
        # wait_for, not asyncio.timeout: the package supports Python 3.10 (pyproject requires-python >=3.10)
        await asyncio.wait_for(fetch(), timeout)
    except (httpx.HTTPError, asyncio.TimeoutError, TimeoutError) as e:
        raise RevealRetry(f"download failed: {type(e).__name__}: {e}") from e
    return bytes(buffer)


async def _upload_bytes(object_key: str, data: bytes) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        path = os.path.join(scratch, "file.json")
        with open(path, "wb") as f:
            f.write(data)
        if not await async_minio_client.upload_file(service_cst.BUCKET_NAME, object_key, path):
            raise RevealRetry(f"upload of {object_key} failed")


def verify_answers(raw: bytes, committed_sha256: str) -> int:
    """Row count when the bytes match the commitment and are an answers list; raises RevealRejected otherwise."""
    digest = hashlib.sha256(raw).hexdigest()
    if digest != committed_sha256.lower():
        raise RevealRejected(f"sha256 {digest} does not match the committed {committed_sha256}")
    try:
        answers = parse_answers(raw)
    except AnswersFormatError as e:
        raise RevealRejected(str(e)) from e
    if answers and not any(
        isinstance(row, dict) and isinstance(row.get("id"), str) and isinstance(row.get("completion"), str) for row in answers
    ):
        raise RevealRejected("no row has the form {'id': str, 'completion': str}")
    return len(answers)


async def reveal_submission(tournament_id: str, submission: dict, psql_db: PSQLDB) -> str:
    """Returns 'revealed', 'rejected' or 'retry'."""
    hotkey = submission["hotkey"]
    try:
        raw = await download_answers(submission["answers_url"] or "")
        rows = verify_answers(raw, submission["answers_sha256"])
        key = raw_object_key(tournament_id, hotkey)
        await _upload_bytes(key, raw)
    except RevealRejected as e:
        logger.warning(f"Rejecting answers of {hotkey} in {tournament_id}: {e}")
        await side_sql.mark_side_submission_rejected(tournament_id, hotkey, str(e), psql_db)
        return "rejected"
    except RevealRetry as e:
        logger.warning(f"Reveal of {hotkey} in {tournament_id} will be retried: {e}")
        return "retry"
    await side_sql.mark_side_submission_revealed(tournament_id, hotkey, key, rows, 0, 0, 0, psql_db)
    logger.info(f"Revealed {rows} answers of {hotkey} in {tournament_id} at {key}")
    return "revealed"


async def reveal_stage_answers(tournament_id: str, answers_row: dict, psql_db: PSQLDB) -> str:
    """Reveal one cascade stage file (a side_submission_answers row): 'revealed', 'rejected' (that stage's file only; the
    entry stays in) or 'retry'. Same checks as reveal_submission; stored at side/<tournament>/<stage>/<hotkey>/raw.json."""
    hotkey, stage = answers_row["hotkey"], answers_row["stage"]
    try:
        raw = await download_answers(answers_row.get("answers_url") or "")
        rows = verify_answers(raw, answers_row["answers_sha256"])
        key = raw_object_key(tournament_id, hotkey, stage)
        await _upload_bytes(key, raw)
    except RevealRejected as e:
        logger.warning(f"Rejecting the {stage} answers of {hotkey} in {tournament_id}: {e}")
        await side_sql.mark_side_answers_rejected(tournament_id, hotkey, stage, str(e), psql_db)
        return "rejected"
    except RevealRetry as e:
        logger.warning(f"Reveal of the {stage} answers of {hotkey} in {tournament_id} will be retried: {e}")
        return "retry"
    await side_sql.mark_side_answers_revealed(tournament_id, hotkey, stage, key, rows, psql_db)
    logger.info(f"Revealed {rows} {stage} answers of {hotkey} in {tournament_id} at {key}")
    return "revealed"


async def upload_stage_answers(tournament_id: str, hotkey: str, stage: str, cleaned: list[dict]) -> str:
    """Store a cascade stage's cleaned rows at side/<tournament>/<stage>/<hotkey>/cleaned.json; returns the object key. The
    driver points the stage's round task node at it when the round is created. Raises RevealRetry when the upload fails."""
    key = cleaned_object_key(tournament_id, hotkey, stage)
    await _upload_bytes(key, json.dumps(cleaned, ensure_ascii=False).encode("utf-8"))
    return key


async def reveal_side_tournament(
    tournament_id: str, psql_db: PSQLDB, deadline: datetime, now: datetime | None = None
) -> dict[str, str]:
    """Reveal every committed, not yet revealed or rejected submission once the deadline has passed. {hotkey: outcome}."""
    now = now or datetime.now(timezone.utc)
    if now < deadline:
        return {}
    outcomes: dict[str, str] = {}
    for submission in await side_sql.get_side_submissions(tournament_id, psql_db):
        if submission.get("revealed_at") or submission.get("rejected_at"):
            continue
        outcomes[submission["hotkey"]] = await reveal_submission(tournament_id, submission, psql_db)
    return outcomes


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
