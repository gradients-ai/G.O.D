"""The classification lineage of text round 3: constants and the predicates that tell its tasks apart.

Round 3 of a seeded text tournament plays one classification task: an InstructTextTask on the lineage's current model (its
last carried winner, else its seed) and the lineage's next content-service chunk, whose train and test files are given.
Every answer is one token of the seed's tokenizer (yes/no, a letter, a digit), so each row supervises two tokens (the answer
and EOS). Like the continuous-SFT lineage, the lineage's state is a continuous_sft_state row (cursor and carried winner),
and each task's chunk is a continuous_sft_task_chunks row; the lineage is kept out of CONTINUOUS_SFT_LINEAGES, so nothing of
the continuous task's seed loop or boss-round slot sees it.
"""

from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskType


# Lineage slug (the continuous_sft_state PK, encoded into the task ds) -> seed model. The seed's tokenizer is the one every
# answer is a single token of, and the one evaluation pins.
CLASSIFICATION_LINEAGES: dict[str, str] = {
    "jev-qwen3-8b": "Qwen/Qwen3-8B-Base",
}

# ds is "{prefix}:{lineage}:{label}", the label being the content service's opaque chunk label.
CLASSIFICATION_DS_PREFIX = "classification"

# Floors on the chunk the content service serves (report.train_rows / report.test_rows); under them the task is refused.
CLASSIFICATION_MIN_TRAIN_ROWS = 20_000
CLASSIFICATION_MIN_TEST_ROWS = 2_000
# One alert when the content service says this many chunks or fewer are left after the one served.
CLASSIFICATION_CHUNKS_LOW_ALERT = 3
# Round 3 holds (stays PENDING, retried every cycle) while no chunk can be served, for at most this long from the round's
# creation; after that it plays one ordinary instruct task instead (the fallback) and the lineage's cursor does not move.
CLASSIFICATION_HOLD_MAX_HOURS = 6
# The fallback also needs the running process to have seen the hold for this long, so a round whose age passed the limit
# while the process was down gets this much retrying before its chunk is skipped.
CLASSIFICATION_HOLD_MIN_OBSERVED_HOURS = 1
# Tasks on the round's chunk that may fail prep in one round 3 (the first one and its replacements); at this many the
# next replacement is the fallback instruct task.
CLASSIFICATION_MAX_PREP_FAILURES = 2
# A classification task whose prep cannot fetch its data (content service down, a sha256 mismatch) is held PENDING like
# any task, but only for this long from its creation; after that its prep fails, and the round replaces it.
CLASSIFICATION_PREP_FETCH_HOLD_HOURS = 3
# While it holds, the round alerts Discord at most this often.
CLASSIFICATION_HOLD_ALERT_INTERVAL_HOURS = 6
# The fallback task's model: drawn from the standard pool in this size band (KL off, no calibration carve, no seed row).
CLASSIFICATION_FALLBACK_MIN_SIZE_B = 1.5
CLASSIFICATION_FALLBACK_MAX_SIZE_B = 4.0


def classification_ds(lineage: str, label: str) -> str:
    """Encode the lineage slug into a classification task's ds field."""
    return f"{CLASSIFICATION_DS_PREFIX}:{lineage}:{label}"


def classification_lineage_from_ds(ds: str | None) -> str | None:
    """The lineage slug of a classification task's ds, or None if ds is not one."""
    if not ds:
        return None
    parts = ds.split(":", 2)
    if len(parts) >= 2 and parts[0] == CLASSIFICATION_DS_PREFIX and parts[1]:
        return parts[1]
    return None


def is_classification_task(task) -> bool:
    """True for a classification lineage task: an InstructTextTask on the CONTINUOUS_SFT start point with a classification
    ds. A continuous-SFT task (a ChatTask) never is one."""
    return (
        task.task_type == TaskType.INSTRUCTTEXTTASK
        and task.training_start_point == TrainingStartPoint.CONTINUOUS_SFT
        and classification_lineage_from_ds(getattr(task, "ds", None)) is not None
    )


def classification_seed_repo_for_ds(ds: str | None) -> str | None:
    """The lineage's seed model for a classification ds (evaluation pins its tokenizer); None for any other ds."""
    lineage = classification_lineage_from_ds(ds)
    return CLASSIFICATION_LINEAGES.get(lineage) if lineage else None


def round_three_lineage() -> tuple[str, str]:
    """The one lineage round 3 plays: (slug, seed model). Raises when CLASSIFICATION_LINEAGES does not hold exactly one."""
    if len(CLASSIFICATION_LINEAGES) != 1:
        raise ValueError(f"round 3 needs exactly one classification lineage, found {sorted(CLASSIFICATION_LINEAGES)}")
    return next(iter(CLASSIFICATION_LINEAGES.items()))
