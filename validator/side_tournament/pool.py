"""Draw of the question pool of an Affine answers side tournament.

Pure and deterministic: the same candidates and seed always give the same draw. The seed is chosen by the validator after
the miners' answers are revealed, so the draw cannot be known when answers are written.
"""

import hashlib
import random
import secrets
from dataclasses import dataclass


POOL_SIZE = 5000
ROUND_SPLIT_SIZES: dict[str, int] = {"r1": 500, "r2": 500, "r3": 500, "final": 2000}
SPARE_SPLIT = "spare"
POOL_SPLITS = (*ROUND_SPLIT_SIZES, SPARE_SPLIT)
POOL_SEED_LABEL = "side-pool"


class InsufficientCandidatesError(ValueError):
    """Fewer distinct candidate questions than the pool needs."""


@dataclass(frozen=True)
class Candidate:
    id: str
    prompt: str
    answer: str


def make_seed() -> str:
    """A fresh validator secret (hex). Keep it private until the draw is stored."""
    return secrets.token_hex(32)


def derive_seed(secret: str, tournament_id: str) -> str:
    """The stored per-tournament seed: sha256 of the secret and the tournament id."""
    return hashlib.sha256(f"{secret}:{tournament_id}".encode()).hexdigest()


def derive_rng(seed: str) -> random.Random:
    return random.Random(f"{POOL_SEED_LABEL}:{seed}")


def draw_pool(candidates: list[Candidate], seed: str, pool_size: int = POOL_SIZE) -> dict[str, list[str]]:
    """Draw pool_size ids and split them into r1/r2/r3/final/spare (spare is the remainder). Splits are disjoint."""
    fixed = sum(ROUND_SPLIT_SIZES.values())
    if pool_size < fixed:
        raise ValueError(f"pool_size {pool_size} is smaller than the fixed splits ({fixed})")
    ids = sorted({c.id for c in candidates})
    if len(ids) < pool_size:
        raise InsufficientCandidatesError(f"Need {pool_size} distinct candidate questions, got {len(ids)}")
    drawn = derive_rng(seed).sample(ids, pool_size)
    splits: dict[str, list[str]] = {}
    start = 0
    for name, size in ROUND_SPLIT_SIZES.items():
        splits[name] = drawn[start : start + size]
        start += size
    splits[SPARE_SPLIT] = drawn[start:]
    return splits


def pool_ids(splits: dict[str, list[str]]) -> set[str]:
    return {question_id for ids in splits.values() for question_id in ids}


def pool_rows(splits: dict[str, list[str]]) -> list[tuple[str, str]]:
    """(question_id, split) rows for insert_side_pool."""
    return [(question_id, split) for split, ids in splits.items() for question_id in ids]
