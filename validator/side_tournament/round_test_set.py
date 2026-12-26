"""The train and test split of a side tournament round task, from the rows of its Affine GRPO build.

Every row's question id is the `task_id` in its `extra` JSON (the content service's build). The round's test set is its
pool split's questions (r1, r2, r3: 500 each), taken from the build's test pool or its train file (the pool is drawn
from both). Every pool question, of any split, is dropped from the train file the miner gets: its train rows carry the
gold answer.
"""

import json

from datasets import Dataset
from datasets import concatenate_datasets

from validator.db.sql.side_tournament import POOL_SPLITS
from validator.side_tournament.evals import SIDE_FINAL_ROUND_NUMBER


EXTRA_COLUMN = "extra"
QUESTION_ID_KEY = "task_id"


class SideRoundTestSetError(ValueError):
    """The build does not hold every question of the round's split, or the pool is not one build's."""


def round_split(round_number: int) -> str:
    """The pool split a round tests on: r1, r2 or r3; the final (round 4) tests on the final's 2,000 questions."""
    split = "final" if round_number == SIDE_FINAL_ROUND_NUMBER else f"r{round_number}"
    if split not in POOL_SPLITS:
        raise SideRoundTestSetError(f"Side tournament round {round_number} has no test split")
    return split


def extra_dict(extra: object) -> dict:
    """A row's extra column as a dict (it is a JSON object or its string); {} when it is neither."""
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except json.JSONDecodeError:
            return {}
    return extra if isinstance(extra, dict) else {}


def question_id(extra: object) -> str | None:
    """The question id in a row's extra column (a JSON object or its string); None when it has none."""
    value = extra_dict(extra).get(QUESTION_ID_KEY)
    return str(value) if value is not None else None


def _ids(ds: Dataset) -> list[str | None]:
    return [question_id(extra) for extra in ds[EXTRA_COLUMN]]


def test_question_ids(test_ds: Dataset) -> list[str]:
    """The question id of every row of a round's test set, in row order: the order its per-question vector comes in."""
    ids = _ids(test_ds)
    if any(qid is None for qid in ids):
        raise SideRoundTestSetError(f"{sum(qid is None for qid in ids)} test rows have no question id")
    if len(set(ids)) != len(ids):
        raise SideRoundTestSetError("The round's test set holds a question twice")
    return ids


def side_round_split(
    train_ds: Dataset, test_ds: Dataset, round_number: int, pool: list[dict], build_id: int | None
) -> tuple[Dataset, Dataset]:
    """(train, test) of the round: train without any pool question, test exactly the round split's questions (the test
    pool's row first when a question is in both files, in file order: test pool rows, then train rows).

    pool is the tournament's side_pool rows (question_id, split, build_id). Raises SideRoundTestSetError when the round's
    split is empty, the pool was drawn from another build than the task's, or a question of the split is in neither file.
    """
    split = round_split(round_number)
    round_ids = {row["question_id"] for row in pool if row["split"] == split}
    if not round_ids:
        raise SideRoundTestSetError(f"The side pool has no {split} questions")
    pool_builds = {row["build_id"] for row in pool}
    if build_id is not None and pool_builds != {build_id}:
        raise SideRoundTestSetError(f"The side pool is from build(s) {sorted(pool_builds)}, the task from build {build_id}")
    pool_ids = {row["question_id"] for row in pool}
    test = question_rows(train_ds, test_ds, round_ids, what=f"{split} questions")
    train_ids = _ids(train_ds)
    train = train_ds.select([index for index, qid in enumerate(train_ids) if qid not in pool_ids])
    return train, test


def question_rows(train_ds: Dataset, test_ds: Dataset, ids: set[str], what: str = "questions") -> Dataset:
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

    from_test = test_ds.select(pick(_ids(test_ds)))
    from_train = train_ds.select(pick(_ids(train_ds))).select_columns(test_ds.column_names)
    missing = ids - taken
    if missing:
        raise SideRoundTestSetError(f"{len(missing)} of the {len(ids)} {what} are in neither build file")
    return concatenate_datasets([from_test, from_train.cast(from_test.features)]) if len(from_train) else from_test
