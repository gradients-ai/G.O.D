"""The content service's classification chunks, as task creation and task prep read them, and the single-token check.

A chunk is asked for by lineage and train_index (GET_CLASSIFICATION_DATA_ENDPOINT). Each answer carries freshly presigned
urls for the chunk's train and test files and the sha256 of each, so prep never trusts the urls stored on the task: it asks
for the task's recorded chunk again (continuous_sft_task_chunks) and checks the downloaded files against the hashes. The
service answers 404 past the last chunk and 410 for a retired one (ClassificationChunkGone); any other failure is a
DataFetchError, retried like any other fetch.
"""

from typing import Any
from typing import Iterable

import httpx
from datasets import Dataset
from pydantic import ValidationError

import validator.infrastructure.service_constants as service_cst
import validator.tasks.datasets.constants as data_cst
from core.interfaces import KeypairLike
from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.db.sql.continuous_sft import get_continuous_sft_task_chunk
from validator.infrastructure.content_service import call_content_service
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import ClassificationChunk
from validator.tasks.quant_eval_set import QuantTokenizer
from validator.tasks.quant_eval_set import tokenize_instruct
from validator.tournament import classification as cls_cst


logger = get_logger(__name__)

# The content service's answers for a chunk it does not have (404: past the last chunk) or has retired (410).
CHUNK_GONE_STATUS_CODES = frozenset({404, 410})


class ClassificationChunkGone(RuntimeError):
    """The content service has no such chunk (past the last one) or has retired it."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def parse_classification_chunk(response: Any) -> ClassificationChunk:
    """The content service's chunk, or ValueError. Errors name the failing fields only: the response carries presigned urls."""
    if not isinstance(response, dict):
        raise ValueError("Expected dict response from the classification data endpoint")
    try:
        return ClassificationChunk.model_validate(response)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(part) for part in err['loc'])}: {err['type']}" for err in e.errors())
        raise ValueError(f"classification data response is malformed ({problems})") from None


async def fetch_classification_chunk(lineage: str, train_index: int, keypair: KeypairLike) -> ClassificationChunk:
    """Chunk train_index of the lineage at fresh urls.

    ClassificationChunkGone on 404/410, DataFetchError when the service cannot be reached or answers another error,
    ValueError for a malformed answer or one about another chunk. Neither the logs nor the errors carry the urls.
    """
    try:
        response = await call_content_service(
            service_cst.GET_CLASSIFICATION_DATA_ENDPOINT, keypair, params={"lineage": lineage, "train_index": train_index}
        )
    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        if status in CHUNK_GONE_STATUS_CODES:
            what = "is retired" if status == 410 else "does not exist (past the last chunk?)"
            raise ClassificationChunkGone(
                f"classification chunk {train_index} of lineage {lineage} {what} (HTTP {status})", status
            ) from None
        raise DataFetchError(f"content service refused classification chunk {train_index} of {lineage}: HTTP {status}") from None
    except httpx.HTTPError as e:
        raise DataFetchError(
            f"content service unreachable for classification chunk {train_index} of {lineage}: {type(e).__name__}"
        ) from None
    chunk = parse_classification_chunk(response)
    if chunk.chunk_index != train_index:
        raise ValueError(
            f"content service answered chunk {chunk.chunk_index} for classification chunk {train_index} of {lineage}"
        )
    logger.info(
        f"Classification chunk {train_index} of {lineage} ({chunk.ds}): {chunk.report.train_rows} train rows, "
        f"{chunk.report.test_rows} test rows, {chunk.chunks_remaining} of {chunk.chunks_total} chunks left after it"
    )
    return chunk


def check_single_token_outputs(tokenizer: QuantTokenizer, outputs: Iterable[str]) -> None:
    """Raise ValueError unless every output supervises exactly one answer token plus EOS, tokenised as training and
    evaluation tokenise a completion (tokenize_instruct: on its own, a leading BOS dropped, EOS appended)."""
    expected = 2 if tokenizer.eos_token_id is not None else 1
    bad = []
    for output in sorted(set(outputs)):
        supervised = len(tokenize_instruct(tokenizer, "", output).input_ids)
        if supervised != expected:
            bad.append((output, supervised - (expected - 1)))
    if bad:
        shown = ", ".join(f"{output!r}: {tokens} tokens" for output, tokens in bad[:10])
        raise ValueError(f"{len(bad)} classification output(s) are not one token of the seed tokenizer ({shown})")


def load_seed_tokenizer(seed_model: str) -> QuantTokenizer:
    """The lineage seed's tokenizer. Imported lazily: quant_tokenizer is the one prep module that needs transformers."""
    from validator.tasks.quant_tokenizer import load_quant_tokenizer

    return load_quant_tokenizer(seed_model)


async def fresh_classification_task_data(task, keypair: KeypairLike, psql_db: PSQLDB) -> ClassificationChunk:
    """The task's recorded chunk at fresh urls, with the sha256 of each file.

    ValueError when the task has no chunk record, its record names another lineage than its ds, or the service now serves
    another chunk at that index (its label differs from the task's ds); ClassificationChunkGone and DataFetchError as
    fetch_classification_chunk raises them.
    """
    lineage = cls_cst.classification_lineage_from_ds(task.ds)
    record = await get_continuous_sft_task_chunk(task.task_id, psql_db)
    if record is None:
        raise ValueError(f"Classification task {task.task_id} on {task.ds} has no chunk record")
    if record.lineage != lineage:
        raise ValueError(f"Classification task {task.task_id} on {task.ds} has a chunk record of lineage {record.lineage}")
    chunk = await fetch_classification_chunk(lineage, record.train_index, keypair)
    if cls_cst.classification_ds(lineage, chunk.ds) != task.ds:
        raise ValueError(
            f"Classification task {task.task_id} on {task.ds}: the content service now serves chunk {record.train_index} "
            f"as {chunk.ds}"
        )
    return chunk


def check_classification_split(task, train_ds: Dataset, test_ds: Dataset, tokenizer: QuantTokenizer | None = None) -> None:
    """Prep's checks on a classification task's standardised train and test files: both at least their floors, and every
    output one token of the lineage seed's tokenizer (check_single_token_outputs). ValueError otherwise, which fails prep."""
    if len(train_ds) < cls_cst.CLASSIFICATION_MIN_TRAIN_ROWS or len(test_ds) < cls_cst.CLASSIFICATION_MIN_TEST_ROWS:
        raise ValueError(
            f"Classification task {task.task_id} on {task.ds} has {len(train_ds)} train and {len(test_ds)} test rows, under "
            f"the floors of {cls_cst.CLASSIFICATION_MIN_TRAIN_ROWS} and {cls_cst.CLASSIFICATION_MIN_TEST_ROWS}"
        )
    seed_model = cls_cst.classification_seed_repo_for_ds(task.ds)
    if seed_model is None:
        raise ValueError(f"Classification task {task.task_id} on {task.ds} is of no known lineage")
    outputs = {str(o) for o in train_ds[data_cst.STANDARD_OUTPUT_COLUMN]} | {
        str(o) for o in test_ds[data_cst.STANDARD_OUTPUT_COLUMN]
    }
    check_single_token_outputs(tokenizer if tokenizer is not None else load_seed_tokenizer(seed_model), outputs)
    logger.info(
        f"Classification task {task.task_id}: {len(train_ds)} train and {len(test_ds)} test rows, {len(outputs)} distinct "
        f"outputs, each one token of {seed_model}"
    )
