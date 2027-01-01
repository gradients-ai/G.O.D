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
from pydantic import ValidationError

import validator.infrastructure.service_constants as service_cst
from core.interfaces import KeypairLike
from core.logging import get_logger
from validator.infrastructure.content_service import call_content_service
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import ClassificationChunk
from validator.tasks.quant_eval_set import QuantTokenizer
from validator.tasks.quant_eval_set import tokenize_instruct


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
        raise ValueError(f"content service answered chunk {chunk.chunk_index} for classification chunk {train_index} of {lineage}")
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
