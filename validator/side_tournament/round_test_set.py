"""The train and test split of a side tournament round task, from the rows of its stage's question set.

Every row's question id is a key in its `extra` JSON: the stage's stages.question_id_key (Affine maths and code:
`task_id`; IF: `id` by default). The round's test set is its pool split's questions (legacy: r1, r2, r3, 500 each; the
cascade: r1 of the IF pool, r2 of the maths pool, final of the code pool), taken from the build's test pool or its train
file (the pool is drawn from both). Every pool question of the round's stage, of any split, is dropped from the train file
the miner gets: its train rows carry the gold answer. Another stage's pool rows are never looked at.
"""

import json

from datasets import Dataset
from datasets import concatenate_datasets

from validator.side_tournament import stages
from validator.side_tournament.stages import POOL_SPLITS


EXTRA_COLUMN = "extra"
QUESTION_ID_KEY = "task_id"  # the legacy (maths) key; stages.question_id_key(stage) for a cascade stage


class SideRoundTestSetError(ValueError):
    """The build does not hold every question of the round's split, or the pool is not one build's."""


def round_split(round_number: int) -> str:
    """The pool split a round tests on: r1, r2 or r3; the final (round 4) tests on the final split."""
    split = stages.round_split_name(round_number)
    if split not in POOL_SPLITS:
        raise SideRoundTestSetError(f"Side tournament round {round_number} has no test split")
    return split


def pool_stage(round_number: int, pool: list[dict]) -> str:
    """The stage whose pool holds the round's split (rows without a stage are the legacy 'maths'). Raises
    SideRoundTestSetError when no stage's pool has the split, or more than one has."""
    split = round_split(round_number)
    if not any(row["split"] == split for row in pool):
        raise SideRoundTestSetError(f"The side pool has no {split} questions")
    try:
        return stages.stage_holding_split(pool, split)
    except ValueError as e:
        raise SideRoundTestSetError(str(e)) from e


def stage_pool_rows(pool: list[dict], stage: str) -> list[dict]:
    """The pool rows of one stage (rows without a stage are the legacy 'maths')."""
    return [row for row in pool if (row.get("stage") or stages.DEFAULT_STAGE.value) == stage]


def extra_dict(extra: object) -> dict:
    """A row's extra column as a dict (it is a JSON object or its string); {} when it is neither."""
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except json.JSONDecodeError:
            return {}
    return extra if isinstance(extra, dict) else {}


def question_id(extra: object, key: str = QUESTION_ID_KEY) -> str | None:
    """The question id (extra[key]) in a row's extra column (a JSON object or its string); None when it has none."""
    value = extra_dict(extra).get(key)
    return str(value) if value is not None else None


def _ids(ds: Dataset, key: str = QUESTION_ID_KEY) -> list[str | None]:
    return [question_id(extra, key) for extra in ds[EXTRA_COLUMN]]


def test_question_ids(test_ds: Dataset, key: str = QUESTION_ID_KEY) -> list[str]:
    """The question id of every row of a round's test set, in row order: the order its per-question vector comes in."""
    ids = _ids(test_ds, key)
    if any(qid is None for qid in ids):
        raise SideRoundTestSetError(f"{sum(qid is None for qid in ids)} test rows have no question id")
    if len(set(ids)) != len(ids):
        raise SideRoundTestSetError("The round's test set holds a question twice")
    return ids


def side_round_split(
    train_ds: Dataset,
    test_ds: Dataset,
    round_number: int,
    pool: list[dict],
    build_id: int | None,
    stage: str | None = None,
) -> tuple[Dataset, Dataset]:
    """(train, test) of the round: train without any pool question of the round's stage, test exactly the round split's
    questions (the test pool's row first when a question is in both files, in file order: test pool rows, then train rows).

    pool is the tournament's side_pool rows (question_id, split, build_id and, once the cascade migration ran, stage).
    stage None: the stage whose pool holds the round's split (pool_stage); ids are read under that stage's key.
    Raises SideRoundTestSetError when the round's split is empty, the stage's pool was drawn from another build than the
    task's, or a question of the split is in neither file.
    """
    split = round_split(round_number)
    stage = stages.as_stage(stage).value if stage is not None else pool_stage(round_number, pool)
    pool = stage_pool_rows(pool, stage)
    key = stages.question_id_key(stage)
    round_ids = {row["question_id"] for row in pool if row["split"] == split}
    if not round_ids:
        raise SideRoundTestSetError(f"The side pool has no {split} questions in stage {stage}")
    pool_builds = {row.get("build_id") for row in pool}
    if build_id is not None and pool_builds != {build_id}:
        raise SideRoundTestSetError(f"The side pool is from build(s) {sorted(pool_builds)}, the task from build {build_id}")
    pool_ids = {row["question_id"] for row in pool}
    test = question_rows(train_ds, test_ds, round_ids, what=f"{split} questions", key=key)
    train_ids = _ids(train_ds, key)
    train = train_ds.select([index for index, qid in enumerate(train_ids) if qid not in pool_ids])
    return train, test


def question_rows(
    train_ds: Dataset, test_ds: Dataset, ids: set[str], what: str = "questions", key: str = QUESTION_ID_KEY
) -> Dataset:
    """One row per question id of ids, in the test file's columns: the test pool's row first when a question is in both
    files, in file order (test pool rows, then train rows). A round's test set and its extension questions
    (side_tournament.extensions) are cut the same way. Raises SideRoundTestSetError when a question is in neither file."""
    taken: set[str] = set()

    def pick(row_ids: list[str | None]) -> list[int]:
        kept = []
        for index, qid in enumerate(row_ids):
            if qid in ids and qid not in taken:
                taken.add(qid)
                kept.append(index)
        return kept

    from_test = test_ds.select(pick(_ids(test_ds, key)))
    from_train = train_ds.select(pick(_ids(train_ds, key))).select_columns(test_ds.column_names)
    missing = ids - taken
    if missing:
        raise SideRoundTestSetError(f"{len(missing)} of the {len(ids)} {what} are in neither build file")
    return concatenate_datasets([from_test, from_train.cast(from_test.features)]) if len(from_train) else from_test
