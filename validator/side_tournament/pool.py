"""Draw of the question pools of a Cascade tournament.

Pure and deterministic: the same candidates and seed always give the same draw. The seed is chosen by the validator after
the miners' answers are revealed, so the draw cannot be known when answers are written.

Two shapes:
  legacy single stage   draw_pool(candidates, seed): one maths pool of POOL_SIZE split r1/r2/r3/final/spare.
  cascade               draw_stage_pool(candidates, seed, stage): one pool per stage (stages.stage_split_sizes: the
                        round's split, spare and the stage's held-out gate splits, all disjoint), each from the stage's
                        own question set with its own seed
                        derive_seed(secret, tournament_id, stage), all from one secret made after the deadline.
                        exclude: ids never drawn; for code the audit's pool exclusions (audit_excluded_ids: cheatable
                        and clustered questions), which stay in the training set.
"""

import hashlib
import random
import secrets
from collections.abc import Collection
from dataclasses import dataclass
from dataclasses import field

from validator.side_tournament import stages
from validator.side_tournament.stages import SPARE_SPLIT


POOL_SIZE = 5000
ROUND_SPLIT_SIZES: dict[str, int] = {"r1": 500, "r2": 500, "r3": 500, "final": 2000}
POOL_SPLITS = stages.POOL_SPLITS  # the legacy splits, then the cascade's held-out gate splits
POOL_SEED_LABEL = "side-pool"


class InsufficientCandidatesError(ValueError):
    """Fewer distinct candidate questions than the pool needs."""


@dataclass(frozen=True)
class Candidate:
    """One question of a stage's question set. extra: the question's grading data (the row's extra: IF constraints, code
    tests), which the stage's grader and scan read; None for maths, whose grading data is the gold answer alone."""

    id: str
    prompt: str
    answer: str
    extra: dict | None = field(default=None, compare=False, hash=False)

    def grading_extra(self) -> dict:
        """The extra the stage's grader (grade.py) and scan (scan.pool_texts) read for this question."""
        return self.extra if self.extra is not None else {"answer": self.answer}


def make_seed() -> str:
    """A fresh validator secret (hex). Keep it private until the draw is stored."""
    return secrets.token_hex(32)


def derive_seed(secret: str, tournament_id: str, stage: stages.Stage | str | None = None) -> str:
    """The stored seed: sha256 of the secret, the tournament id and (cascade) the stage, so one secret gives each stage
    its own draw. stage None is the legacy single-stage seed (sha256 of secret:tournament_id), unchanged."""
    label = f"{secret}:{tournament_id}" if stage is None else f"{secret}:{tournament_id}:{stages.as_stage(stage).value}"
    return hashlib.sha256(label.encode()).hexdigest()


def excluded_ids_sha256(ids: Collection[str]) -> str:
    """The sha256 of a draw's exclude list (its distinct ids sorted, one per line, UTF-8), stored with the pool and
    published with the seed once the tournament is completed, so a recomputed draw can show it left out the same ids."""
    return hashlib.sha256("\n".join(sorted({str(i) for i in ids})).encode()).hexdigest()


def candidate_ids_sha256(candidates: Collection[Candidate]) -> str:
    """The sha256 of a draw's candidate ids, formed as excluded_ids_sha256 (distinct, sorted, one per line), stored with
    the pool and published with the seed, so a recomputed draw can show it drew from the same questions."""
    return excluded_ids_sha256([c.id for c in candidates])


def derive_rng(seed: str) -> random.Random:
    return random.Random(f"{POOL_SEED_LABEL}:{seed}")


def draw_pool(
    candidates: list[Candidate],
    seed: str,
    pool_size: int | None = None,
    sizes: dict[str, int] | None = None,
    exclude: Collection[str] = (),
) -> dict[str, list[str]]:
    """Draw ids and split them; splits are disjoint and come in the order of sizes.

    sizes None (legacy): pool_size (default POOL_SIZE) ids into r1/r2/r3/final (ROUND_SPLIT_SIZES) and spare, the remainder.
    sizes given (a stage pool, stages.stage_split_sizes): exactly sum(sizes) ids, each split its size; pool_size unused.
    exclude: ids never drawn (they stay candidates for training: the caller's train ids are not changed).
    """
    if sizes is None:
        pool_size = POOL_SIZE if pool_size is None else pool_size
        fixed = sum(ROUND_SPLIT_SIZES.values())
        if pool_size < fixed:
            raise ValueError(f"pool_size {pool_size} is smaller than the fixed splits ({fixed})")
        sizes = {**ROUND_SPLIT_SIZES, SPARE_SPLIT: pool_size - fixed}
    if set(sizes) - set(POOL_SPLITS) or any(size < 0 for size in sizes.values()):
        raise ValueError(f"Bad pool split sizes {sizes} (splits: {POOL_SPLITS}, sizes >= 0)")
    total = sum(sizes.values())
    excluded = set(exclude)
    ids = sorted({c.id for c in candidates} - excluded)
    if len(ids) < total:
        raise InsufficientCandidatesError(f"Need {total} distinct candidate questions, got {len(ids)}")
    drawn = derive_rng(seed).sample(ids, total)
    splits: dict[str, list[str]] = {}
    start = 0
    for name, size in sizes.items():
        splits[name] = drawn[start : start + size]
        start += size
    return splits


def draw_stage_pool(
    candidates: list[Candidate], seed: str, stage: stages.Stage | str, exclude: Collection[str] = ()
) -> dict[str, list[str]]:
    """A cascade stage's pool: stages.stage_split_sizes(stage) drawn from that stage's own candidates and seed, never an
    id of exclude (code: the audit's pool exclusions, audit_excluded_ids)."""
    return draw_pool(candidates, seed, sizes=stages.stage_split_sizes(stage), exclude=exclude)


def audit_excluded_ids(audit: dict, questions_sha256: str) -> frozenset[str]:
    """The ids a code question set audit (ops/tools/side_tournament/audit_code_dataset.py, its cheatable.json) keeps out of
    every pool (its pool_excluded): the questions some cheat program passes or that cannot be graded, and every question
    of a cluster of two or more, whose same-problem copy would be in the train file. ValueError unless the audit is
    complete and of this questions file (its sha256, as the stage manifest lists it), so a slice or a stale audit never
    stands in for the real one."""
    if audit.get("questions_sha256") != questions_sha256:
        raise ValueError(f"the audit is of questions file {audit.get('questions_sha256')}, not {questions_sha256}")
    if audit.get("complete") is not True:
        raise ValueError("the audit did not cover every question of the set")
    excluded = audit.get("pool_excluded")
    if not isinstance(excluded, dict):
        raise ValueError("the audit lists no pool exclusions")
    return frozenset(str(qid) for qid in excluded)


def pool_ids(splits: dict[str, list[str]]) -> set[str]:
    return {question_id for ids in splits.values() for question_id in ids}


def pool_rows(splits: dict[str, list[str]]) -> list[tuple[str, str]]:
    """(question_id, split) rows for insert_side_pool."""
    return [(question_id, split) for split, ids in splits.items() for question_id in ids]
