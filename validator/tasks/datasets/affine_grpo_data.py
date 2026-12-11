"""The content service's Affine GRPO builds as task prep reads them: the build a task was created from, at fresh urls.

A task's train and test urls are presigned and expire (the content service signs them per call), and the build itself
is pruned some time after a newer one supersedes it. Prep therefore never trusts the urls stored on the task: every
prep of an Affine GRPO task asks the service for the task's recorded build again (affine_grpo_task_builds) and
downloads from the urls and checks the file hashes that answer gives. A build the service no longer has fails the task
(AffineGrpoBuildGone), and its round creates the task again from the current build; a service that cannot be reached is a
DataFetchError, retried with backoff like any other fetch.
"""

from typing import Any

import httpx
from pydantic import BaseModel
from pydantic import Field
from pydantic import ValidationError

import validator.infrastructure.service_constants as service_cst
from core.interfaces import KeypairLike
from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.db.sql.affine_grpo import get_affine_grpo_task_build
from validator.infrastructure.content_service import call_content_service
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import AffineGrpoBuild


logger = get_logger(__name__)

# The content service's answers for a build it does not have (404) or has pruned (410): nothing to retry.
BUILD_GONE_STATUS_CODES = frozenset({404, 410})


class AffineGrpoBuildGone(RuntimeError):
    """The build an Affine GRPO task was created from is gone from the content service (deleted or pruned)."""


class AffineGrpoTaskData(BaseModel):
    """Freshly presigned urls of one task's build, with the hashes of the files they serve. The urls are kept out of
    the repr, so they never reach a log line by accident."""

    build_id: int
    train_url: str = Field(repr=False)
    test_url: str = Field(repr=False)
    train_sha256: str
    test_sha256: str


def parse_affine_grpo_build(response: Any) -> AffineGrpoBuild:
    """The content service's build, or ValueError. Errors name the failing fields only: the response carries presigned urls."""
    if not isinstance(response, dict):
        raise ValueError("Expected dict response from Affine GRPO data endpoint")
    try:
        return AffineGrpoBuild.model_validate(response)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(part) for part in err['loc'])}: {err['type']}" for err in e.errors())
        raise ValueError(f"Affine GRPO data response is malformed ({problems})") from None


async def fresh_affine_grpo_task_data(task_id, keypair: KeypairLike, psql_db: PSQLDB) -> AffineGrpoTaskData | None:
    """The task's recorded build at fresh urls; None for a task with no build record (not created from a build).

    AffineGrpoBuildGone when the service answers that the build is gone, DataFetchError when it cannot be reached or
    answers with any other error, ValueError for a malformed answer or one about another build.
    """
    record = await get_affine_grpo_task_build(task_id, psql_db)
    if record is None:
        return None
    try:
        response = await call_content_service(
            service_cst.GET_AFFINE_GRPO_DATA_ENDPOINT, keypair, params={"build_id": record.build_id}
        )
    except httpx.HTTPStatusError as e:
        if e.response.status_code in BUILD_GONE_STATUS_CODES:
            raise AffineGrpoBuildGone(
                f"Affine GRPO build {record.build_id} of task {task_id} is gone from the content service "
                f"(HTTP {e.response.status_code})"
            ) from None
        raise DataFetchError(
            f"content service refused Affine GRPO build {record.build_id}: HTTP {e.response.status_code}"
        ) from None
    except httpx.HTTPError as e:
        raise DataFetchError(f"content service unreachable for Affine GRPO build {record.build_id}: {type(e).__name__}") from e
    build = parse_affine_grpo_build(response)
    if build.build_id != record.build_id:
        raise ValueError(f"content service answered build {build.build_id} for build {record.build_id}")
    logger.info(f"Task {task_id}: fresh urls for Affine GRPO build {build.build_id} ({build.ds})")
    return AffineGrpoTaskData(
        build_id=build.build_id,
        train_url=build.train_s3_url,
        test_url=build.test_s3_url,
        train_sha256=build.train_sha256,
        test_sha256=build.test_sha256,
    )
