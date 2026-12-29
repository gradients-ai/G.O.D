"""The content service's verifiable maths GRPO builds as task creation and prep read them.

Like an Affine GRPO task (affine_grpo_data.py), a verifiable task's stored urls are presigned and expire, so every prep
asks the service for the task's recorded build again (verifiable_grpo_task_builds), downloads from the fresh urls and
checks the file hashes in that answer. A build the service no longer has fails the task (VerifiableGrpoBuildGone); a
service that cannot be reached is a DataFetchError, retried with backoff like any other fetch.

The build's rows are {prompt, answer, source, row_id}, where answer is a string or a list of parts. Prep rewrites each
file before loading it (write_verifiable_rows): answer becomes the JSON object {"answer": ...} the verifiable maths reward
reads from a row's extra data, one string per row, so a file that mixes string and list answers still loads.
"""

import json
from typing import Any

import httpx
from pydantic import BaseModel
from pydantic import Field
from pydantic import ValidationError

import validator.infrastructure.service_constants as service_cst
from core.interfaces import KeypairLike
from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.db.sql.verifiable_grpo import get_verifiable_grpo_task_build
from validator.infrastructure.content_service import call_content_service
from validator.tasks.datasets.affine_grpo_data import BUILD_GONE_STATUS_CODES
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import VerifiableGrpoBuild


logger = get_logger(__name__)

# The row columns of a build file, and the one a task names as its extra column.
VERIFIABLE_PROMPT_COLUMN = "prompt"
VERIFIABLE_ANSWER_COLUMN = "answer"
VERIFIABLE_INFO_COLUMNS = ("source", "row_id")


class VerifiableGrpoBuildGone(RuntimeError):
    """The build a verifiable maths GRPO task was created from is gone from the content service (deleted or pruned)."""


class VerifiableGrpoTaskData(BaseModel):
    """Freshly presigned urls of one task's build, with the hashes of the files they serve. The urls are kept out of
    the repr, so they never reach a log line by accident."""

    build_id: int
    train_url: str = Field(repr=False)
    test_url: str = Field(repr=False)
    train_sha256: str
    test_sha256: str


def parse_verifiable_grpo_build(response: Any) -> VerifiableGrpoBuild:
    """The content service's build, or ValueError. Errors name the failing fields only: the response carries presigned urls."""
    if not isinstance(response, dict):
        raise ValueError("Expected dict response from verifiable GRPO data endpoint")
    try:
        return VerifiableGrpoBuild.model_validate(response)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(part) for part in err['loc'])}: {err['type']}" for err in e.errors())
        raise ValueError(f"Verifiable GRPO data response is malformed ({problems})") from None


async def fresh_verifiable_grpo_task_data(task_id, keypair: KeypairLike, psql_db: PSQLDB) -> VerifiableGrpoTaskData | None:
    """The task's recorded build at fresh urls; None for a task with no build record.

    VerifiableGrpoBuildGone when the service answers that the build is gone, DataFetchError when it cannot be reached or
    answers with any other error, ValueError for a malformed answer or one about another build.
    """
    record = await get_verifiable_grpo_task_build(task_id, psql_db)
    if record is None:
        return None
    try:
        response = await call_content_service(
            service_cst.GET_VERIFIABLE_GRPO_DATA_ENDPOINT, keypair, params={"build_id": record.build_id}
        )
    except httpx.HTTPStatusError as e:
        if e.response.status_code in BUILD_GONE_STATUS_CODES:
            raise VerifiableGrpoBuildGone(
                f"Verifiable GRPO build {record.build_id} of task {task_id} is gone from the content service "
                f"(HTTP {e.response.status_code})"
            ) from None
        raise DataFetchError(
            f"content service refused verifiable GRPO build {record.build_id}: HTTP {e.response.status_code}"
        ) from None
    except httpx.HTTPError as e:
        raise DataFetchError(
            f"content service unreachable for verifiable GRPO build {record.build_id}: {type(e).__name__}"
        ) from e
    build = parse_verifiable_grpo_build(response)
    if build.build_id != record.build_id:
        raise ValueError(f"content service answered build {build.build_id} for build {record.build_id}")
    logger.info(f"Task {task_id}: fresh urls for verifiable GRPO build {build.build_id} ({build.ds})")
    return VerifiableGrpoTaskData(
        build_id=build.build_id,
        train_url=build.train_s3_url,
        test_url=build.test_s3_url,
        train_sha256=build.train_sha256,
        test_sha256=build.test_sha256,
    )


def verifiable_row(row: Any, line_number: int) -> dict[str, str]:
    """One build row as prep loads it: the prompt, the answer as the JSON object {"answer": ...} and the row's source and
    id as strings. ValueError for a row without a prompt or a gold answer: the build is broken."""
    if not isinstance(row, dict):
        raise ValueError(f"verifiable GRPO row {line_number} is not an object")
    prompt = row.get(VERIFIABLE_PROMPT_COLUMN)
    answer = row.get(VERIFIABLE_ANSWER_COLUMN)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"verifiable GRPO row {line_number} has no prompt")
    if isinstance(answer, list):
        if not answer or not all(isinstance(part, str) and part.strip() for part in answer):
            raise ValueError(f"verifiable GRPO row {line_number} has an empty or non-string answer part")
    elif not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"verifiable GRPO row {line_number} has no gold answer")
    rewritten = {VERIFIABLE_PROMPT_COLUMN: prompt, VERIFIABLE_ANSWER_COLUMN: json.dumps({VERIFIABLE_ANSWER_COLUMN: answer})}
    for column in VERIFIABLE_INFO_COLUMNS:
        rewritten[column] = "" if row.get(column) is None else str(row[column])
    return rewritten


def write_verifiable_rows(source_path: str, target_path: str) -> None:
    """Rewrite a downloaded build file (JSON lines) row by row (verifiable_row), streaming, into target_path."""
    with open(source_path, encoding="utf-8") as source, open(target_path, "w", encoding="utf-8") as target:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"verifiable GRPO row {line_number} is not JSON") from None
            target.write(json.dumps(verifiable_row(row, line_number)) + "\n")
