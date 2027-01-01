"""Creation of the classification lineage task that text round 3 plays (validator.tournament.classification).

The lineage's state is its continuous_sft_state row: a cursor (train_index) and the last carried winner. Each task trains the
winner (else the seed) on the chunk the cursor points at, and records that chunk in continuous_sft_task_chunks (scheme v2,
so carry-forward moves the cursor by one). The content service serves each chunk's train and test files; there is no wrap,
so past the last chunk it answers 404 and the round holds, then falls back (task_creator.create_text_round_classification_task).
"""

from datetime import datetime
from datetime import timedelta

import validator.infrastructure.service_constants as service_cst
from core.constants.environments import TrainingStartPoint
from core.logging import get_logger
from core.logging import redact_url_queries
from core.models.dataset_models import FileFormat
from core.models.task_models import TaskStatus
from validator.app.config import Config
from validator.db.sql.continuous_sft import get_continuous_sft_state
from validator.db.sql.continuous_sft import record_continuous_sft_task_chunk
from validator.db.sql.tasks import add_task
from validator.db.sql.tasks import delete_task
from validator.tasks.datasets.classification_data import fetch_classification_chunk
from validator.tasks.models import ClassificationChunk
from validator.tasks.models import InstructTextRawTask
from validator.tasks.models import RawTask
from validator.tournament import classification as cls_cst
from validator.tournament import constants as t_cst
from validator.tournament.models import ContinuousSftTaskChunk
from validator.tournament.notifications import send_to_discord


logger = get_logger(__name__)

# The three keys of every row of a chunk's files, as the content service writes them.
CLASSIFICATION_FIELD_INSTRUCTION = "instruction"
CLASSIFICATION_FIELD_INPUT = "input"
CLASSIFICATION_FIELD_OUTPUT = "output"

# Process-local, like the Affine GRPO alert state: the low-chunks alert is sent once per (lineage, chunk).
_LOW_CHUNKS_ALERTED: set[tuple[str, int]] = set()


async def send_classification_alert(message: str, config: Config) -> bool:
    """Best-effort Discord alert; True when sent. A failed send is logged and never stops task creation."""
    if not config.discord_url:
        return False
    try:
        await send_to_discord(webhook=config.discord_url, message=redact_url_queries(message))
    except Exception as e:
        logger.error(f"Failed to send Discord notification: {e}")
        return False
    return True


def check_classification_chunk(chunk: ClassificationChunk, lineage: str, seed_model: str) -> None:
    """ValueError for a chunk too small to make a task from, or checked against another tokenizer than the seed's."""
    report = chunk.report
    if report.train_rows < cls_cst.CLASSIFICATION_MIN_TRAIN_ROWS:
        raise ValueError(
            f"classification chunk {chunk.chunk_index} of {lineage} has {report.train_rows} train rows, "
            f"under the floor of {cls_cst.CLASSIFICATION_MIN_TRAIN_ROWS}"
        )
    if report.test_rows < cls_cst.CLASSIFICATION_MIN_TEST_ROWS:
        raise ValueError(
            f"classification chunk {chunk.chunk_index} of {lineage} has {report.test_rows} test rows, "
            f"under the floor of {cls_cst.CLASSIFICATION_MIN_TEST_ROWS}"
        )
    if report.tokenizer_repo is not None and report.tokenizer_repo != seed_model:
        raise ValueError(
            f"classification chunk {chunk.chunk_index} of {lineage} was checked against the tokenizer of "
            f"{report.tokenizer_repo}, not the lineage's seed {seed_model}"
        )


async def _alert_if_chunks_low(chunk: ClassificationChunk, lineage: str, config: Config) -> None:
    if chunk.chunks_remaining > cls_cst.CLASSIFICATION_CHUNKS_LOW_ALERT:
        return
    key = (lineage, chunk.chunk_index)
    if key in _LOW_CHUNKS_ALERTED:
        return
    message = (
        f"Classification lineage {lineage} is running out of data: chunk {chunk.chunk_index} is in use and only "
        f"{chunk.chunks_remaining} of {chunk.chunks_total} chunks are left after it. Build and upload more chunks on the "
        f"content service before round 3 runs out (it then holds, then plays a fallback instruct task)."
    )
    logger.warning(message)
    if await send_classification_alert(message, config):
        _LOW_CHUNKS_ALERTED.add(key)


async def create_classification_task(config: Config, lineage: str, seed_model: str) -> RawTask:
    """Create the lineage's classification task: its current model (last carried winner, else seed_model) on the chunk its
    cursor points at, as an InstructTextTask on the given train and test files.

    Fixed 2xH100 and CONTINUOUS_SFT_TRAINING_HOURS, both from the CONTINUOUS_SFT start point. No KL, augmentation, YaRN or
    calibration carve: the carried model is trained as it is, and nothing compresses it. Raises on any failure (the chunk
    cannot be fetched, is gone, is under its floors, or the task or its chunk record cannot be stored), leaving no task
    behind; the caller holds the round. The cursor moves only at tournament completion, so a repeat (a restart, a
    replacement) is made on the same chunk. The response's urls are presigned, so neither the logs nor the errors carry
    them.
    """
    state = await get_continuous_sft_state(lineage, config.psql_db)
    if state.chunk_scheme != t_cst.CONTINUOUS_SFT_CHUNK_SCHEME:
        raise RuntimeError(
            f"continuous_sft_state[{lineage}] is in the {state.chunk_scheme.value} chunk scheme; the classification "
            f"lineage only uses {t_cst.CONTINUOUS_SFT_CHUNK_SCHEME.value}"
        )
    train_index = state.train_index
    base_model = state.last_winner_repo or seed_model
    chunk = await fetch_classification_chunk(lineage, train_index, config.keypair)
    check_classification_chunk(chunk, lineage, seed_model)

    number_of_hours = t_cst.CONTINUOUS_SFT_TRAINING_HOURS
    current_time = datetime.utcnow()
    task = InstructTextRawTask(
        model_id=base_model,
        ds=cls_cst.classification_ds(lineage, chunk.ds),
        field_system=None,
        field_instruction=CLASSIFICATION_FIELD_INSTRUCTION,
        field_input=CLASSIFICATION_FIELD_INPUT,
        field_output=CLASSIFICATION_FIELD_OUTPUT,
        file_format=FileFormat.S3,
        training_data=chunk.train_s3_url,
        test_data=chunk.test_s3_url,
        status=TaskStatus.PENDING,
        is_organic=False,
        created_at=current_time,
        termination_at=current_time + timedelta(hours=number_of_hours),
        hours_to_complete=number_of_hours,
        account_id=service_cst.NULL_ACCOUNT_ID,
        training_start_point=TrainingStartPoint.CONTINUOUS_SFT,
        yarn_factor=None,
        augmentation_config=None,
        use_kl=False,
        kl_coef=None,
        carve_calibration=False,
    )
    task = await add_task(task, config.psql_db)
    try:
        await record_continuous_sft_task_chunk(
            ContinuousSftTaskChunk(
                task_id=task.task_id, lineage=lineage, train_index=train_index, chunk_scheme=t_cst.CONTINUOUS_SFT_CHUNK_SCHEME
            ),
            config.psql_db,
        )
    except Exception:
        # No classification task may exist without its chunk record: prep refetches by it and carry-forward moves by it.
        logger.error(f"CLASSIFICATION_TASK: recording the chunk of task {task.task_id} failed; deleting the task")
        await delete_task(task.task_id, config.psql_db)
        raise
    logger.info(
        f"CLASSIFICATION_TASK: saved task {task.task_id}: lineage={lineage} train_index={train_index} "
        f"base_model={base_model} ds={task.ds} hours={number_of_hours}"
    )
    await _alert_if_chunks_low(chunk, lineage, config)
    return task
