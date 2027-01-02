"""The train and test split of a side tournament round task, from the rows of its stage's one questions file.

Every row's question id is a key in its `extra` JSON: the stage's stages.question_id_key (Affine maths and code:
`task_id`; IF: `id` by default). The round's test set is its pool split's questions (legacy: r1, r2, r3, 500 each; the
cascade: r1 of the IF pool, r2 of the maths pool, final of the code pool), taken from the stage's questions file (the pool
is drawn from it). Every pool question of the round's stage, of any split, is dropped from the train file the miner gets:
its rows carry the gold answer; so is every other id whose prompt is the same text as a pool question's after
normalised_prompt (the same question under two ids, prompt_twins). Every other question of the file is trainable. Another
stage's pool rows are never looked at.
"""

import json
from collections.abc import Collection
from collections.abc import Iterable

from datasets import Dataset

from validator.side_tournament import stages
from validator.side_tournament.stages import POOL_SPLITS


EXTRA_COLUMN = "extra"
QUESTION_ID_KEY = "task_id"  # the legacy (maths) key; stages.question_id_key(stage) for a cascade stage


class SideRoundTestSetError(ValueError):
    """The questions file does not hold every question of the round's split, or the pool is not one build's."""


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


PROMPT_COLUMN = "prompt"  # a stage questions file's prompt column


def normalised_prompt(prompt: object) -> str:
    """A prompt compared for identity: lower case, every run of whitespace one space, no leading or trailing space."""
    return " ".join(str(prompt).lower().split())


def prompt_twins(rows: Iterable[tuple[object, str | None]], drawn: Collection[str]) -> set[str]:
    """The ids, not in drawn, of every (prompt, id) row whose normalised prompt is a drawn id's: the same question under
    another id. They leave the week's train file and answers with the drawn ids."""
    by_prompt: dict[str, set[str]] = {}
    for prompt, qid in rows:
        if qid is not None:
            by_prompt.setdefault(normalised_prompt(prompt), set()).add(qid)
    twins: set[str] = set()
    for ids in by_prompt.values():
        if len(ids) > 1 and not ids.isdisjoint(drawn):
            twins.update(ids)
    return twins - set(drawn)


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
    questions_ds: Dataset,
    round_number: int,
    pool: list[dict],
    build_id: int | None,
    stage: str | None = None,
) -> tuple[Dataset, Dataset]:
    """(train, test) of the round from its stage's one questions file: train is the file without any pool question of
    the round's stage and their prompt_twins (every other question is trainable), test exactly the round split's
    questions (the first row of each, in file order), without the stage's training-only columns (test_columns); on a
    stage with a ruled share (maths, code) its seeded share of them carries format rules (stage_rules.rule_dataset, seeded
    by the pool rows' seed). The train file never holds a ruled row.

    pool is the tournament's side_pool rows (question_id, split, build_id, seed and, once the cascade migration ran, stage).
    stage None: the stage whose pool holds the round's split (pool_stage); ids are read under that stage's key.
    Raises SideRoundTestSetError when the round's split is empty, the stage's pool was drawn from another build than the
    task's, or a question of the split is not in the file.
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
    test = question_rows(questions_ds, round_ids, what=f"{split} questions", key=key, stage=stage)
    from validator.side_tournament import stage_rules

    if split in stage_rules.ruled_splits(stage):  # maths r2, code final: the split's ruled share gets its rules
        try:
            test, _ = stage_rules.rule_dataset(
                test, stage, stage_rules.pool_seed(pool, stage), split, key, PROMPT_COLUMN, EXTRA_COLUMN
            )
        except stage_rules.StageRulesError as e:
            raise SideRoundTestSetError(str(e)) from e
    ids = _ids(questions_ds, key)
    if PROMPT_COLUMN in questions_ds.column_names:
        pool_ids |= prompt_twins(zip(questions_ds[PROMPT_COLUMN], ids), pool_ids)
    train = questions_ds.select([index for index, qid in enumerate(ids) if qid not in pool_ids])
    return train, test


def test_columns(ds: Dataset, stage: str | None) -> list[str]:
    """The columns a test row keeps: all of the file's but the stage's training-only ones (maths: the rollouts and SFT
    traces, stages.StageSpec.rollouts_column and sft_column)."""
    if stage is None:
        return list(ds.column_names)
    item = stages.spec(stage)
    training_only = {name for name in (item.rollouts_column, item.sft_column) if name}
    return [name for name in ds.column_names if name not in training_only]


def question_rows(
    questions_ds: Dataset, ids: set[str], what: str = "questions", key: str = QUESTION_ID_KEY, stage: str | None = None
) -> Dataset:
    """One row per question id of ids, the first row of each in file order, in the test columns (test_columns). A
    round's test set and a held-out gate's questions (driver.load_stage_records) are cut the same way. Raises
    SideRoundTestSetError when a question is not in the file."""
    taken: set[str] = set()
    kept = []
    for index, qid in enumerate(_ids(questions_ds, key)):
        if qid in ids and qid not in taken:
            taken.add(qid)
            kept.append(index)
    missing = ids - taken
    if missing:
        raise SideRoundTestSetError(f"{len(missing)} of the {len(ids)} {what} are not in the questions file")
    return questions_ds.select(kept).select_columns(test_columns(questions_ds, stage))
