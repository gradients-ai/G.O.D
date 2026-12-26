"""Copy check between miners' cleaned answers, and against public reference rollouts. Flags only, never drops.

Each completion is normalised and cut into word 8-gram shingles; the shingle set is reduced to a fixed-size MinHash signature
(numpy, deterministic), so comparing two completions is a vector comparison instead of a set intersection. For one question id
all miners' signatures are compared as one matrix. A miner may give several rows for one id: two miners count as a near-copy
on an id when their best-matching pair of rows is one. Per miner and id, identical signatures count once and at most
MAX_ROWS_PER_ID distinct ones are compared (the first ones in the file), so the cost is bounded by
ids x (miners x MAX_ROWS_PER_ID)^2 x SIGNATURE_SIZE integer compares.
"""

import hashlib
import re
from collections import defaultdict
from datetime import datetime
from itertools import combinations

import numpy as np
from pydantic import BaseModel


SHINGLE_WORDS = 8
SIGNATURE_SIZE = 128
SIMILARITY_THRESHOLD = 0.8  # estimated Jaccard of two completions' shingle sets at or above which they are near-copies
MIN_WORDS = 20  # shorter completions (a bare number, a letter) are skipped: independent answers legitimately coincide
MIN_SHARED_IDS = 50  # a pair with fewer comparable ids is not judged
PAIR_SHARE_THRESHOLD = 0.3  # a pair is flagged when MORE than this share of its comparable ids are near-copies
MAX_ROWS_PER_ID = 16  # distinct rows per miner and id compared between miners; later rows of that id are not compared
ROLLOUT_SHARE_THRESHOLD = 0.3  # a miner is flagged when MORE than this share of its comparable rows copy a public rollout
_SEED = 20261224
_MASK = (1 << 64) - 1
_NON_WORD = re.compile(r"[^\w\s]|_", re.UNICODE)


def _coefficients() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(_SEED)
    a = rng.integers(1, 2**63, size=SIGNATURE_SIZE, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2**63, size=SIGNATURE_SIZE, dtype=np.uint64)
    return a, b


_A, _B = _coefficients()


def normalise(text: str) -> list[str]:
    return _NON_WORD.sub(" ", text.lower()).split()


def signature(text: str) -> np.ndarray | None:
    """MinHash signature of the text's word 8-grams, or None when the text has fewer than MIN_WORDS words."""
    words = normalise(text)
    if len(words) < MIN_WORDS:
        return None
    grams = {" ".join(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)}
    hashes = np.fromiter(
        (int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little") for g in grams),
        dtype=np.uint64,
        count=len(grams),
    )
    with np.errstate(over="ignore"):  # uint64 arithmetic wraps mod 2**64 by design
        return (hashes[:, None] * _A[None, :] + _B[None, :]).min(axis=0)


def similarity(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float((sig_a == sig_b).mean())


class PairFlag(BaseModel):
    earlier: str  # earliest committed_at; the other hotkey is the suspected copier
    later: str
    shared_ids: int  # ids both miners answered with at least MIN_WORDS words
    near_copy_ids: int
    share: float
    mean_similarity: float  # over the near-copy ids
    tie_on_commit_time: bool = False


class RolloutFlag(BaseModel):
    hotkey: str
    comparable_rows: int  # rows with a rollout reference and at least MIN_WORDS words
    near_copy_rows: int
    share: float
    flagged: bool


def _signatures(answers: dict[str, list[dict]], max_rows_per_id: int = MAX_ROWS_PER_ID) -> dict[str, dict[str, np.ndarray]]:
    """Per miner and id, the stacked distinct signatures of its rows, shape (k, SIGNATURE_SIZE) with k <= max_rows_per_id."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for hotkey, rows in answers.items():
        sigs: dict[str, dict[bytes, np.ndarray]] = defaultdict(dict)
        for row in rows:
            qid = str(row["id"])
            if len(sigs[qid]) >= max_rows_per_id:
                continue
            sig = signature(row.get("completion") or "")
            if sig is not None:
                sigs[qid].setdefault(sig.tobytes(), sig)
        out[hotkey] = {qid: np.stack(list(found.values())) for qid, found in sigs.items() if found}
    return out


def _order(a: str, b: str, committed_at: dict[str, datetime]) -> tuple[str, str, bool]:
    """(earlier, later, tie). A miner without a commit time counts as latest; equal times fall back to hotkey order."""
    ta, tb = committed_at.get(a), committed_at.get(b)
    key_a = (ta is None, ta or datetime.max, a)
    key_b = (tb is None, tb or datetime.max, b)
    tie = ta is not None and ta == tb
    return (a, b, tie) if key_a <= key_b else (b, a, tie)


def find_copy_pairs(
    answers: dict[str, list[dict]],
    committed_at: dict[str, datetime],
    threshold: float = SIMILARITY_THRESHOLD,
    share_threshold: float = PAIR_SHARE_THRESHOLD,
    min_shared_ids: int = MIN_SHARED_IDS,
    max_rows_per_id: int = MAX_ROWS_PER_ID,
) -> list[PairFlag]:
    """Flag miner pairs whose answers are near-copies on more than share_threshold of the ids both answered."""
    sigs = _signatures(answers, max_rows_per_id)
    hotkeys = sorted(sigs)
    index = {h: i for i, h in enumerate(hotkeys)}
    by_id: dict[str, list[str]] = defaultdict(list)
    for hotkey in hotkeys:
        for qid in sigs[hotkey]:
            by_id[qid].append(hotkey)

    n = len(hotkeys)
    shared = np.zeros((n, n), dtype=np.int64)
    copies = np.zeros((n, n), dtype=np.int64)
    sim_sum = np.zeros((n, n), dtype=np.float64)
    for qid, owners in by_id.items():
        if len(owners) < 2:
            continue
        idx = np.array([index[h] for h in owners])
        blocks = [sigs[h][qid] for h in owners]
        starts = np.cumsum([0] + [len(b) for b in blocks[:-1]])
        stack = np.concatenate(blocks)
        row_sims = (stack[:, None, :] == stack[None, :, :]).mean(axis=2)
        # best-matching pair of rows for every pair of owners
        sims = np.maximum.reduceat(np.maximum.reduceat(row_sims, starts, axis=0), starts, axis=1)
        near = sims >= threshold
        grid = np.ix_(idx, idx)
        shared[grid] += 1
        copies[grid] += near
        sim_sum[grid] += np.where(near, sims, 0.0)

    flags = []
    for i, j in combinations(range(n), 2):
        if shared[i, j] < min_shared_ids:
            continue
        share = copies[i, j] / shared[i, j]
        if share <= share_threshold:
            continue
        earlier, later, tie = _order(hotkeys[i], hotkeys[j], committed_at)
        flags.append(
            PairFlag(
                earlier=earlier,
                later=later,
                shared_ids=int(shared[i, j]),
                near_copy_ids=int(copies[i, j]),
                share=float(share),
                mean_similarity=float(sim_sum[i, j] / copies[i, j]),
                tie_on_commit_time=tie,
            )
        )
    return sorted(flags, key=lambda f: -f.share)


def check_against_rollouts(
    answers: dict[str, list[dict]],
    rollouts: dict[str, list[str]],
    threshold: float = SIMILARITY_THRESHOLD,
    share_threshold: float = ROLLOUT_SHARE_THRESHOLD,
) -> list[RolloutFlag]:
    """Per miner, the share of its rows that near-copy any public rollout of the same id (best match over the rollouts)."""
    ref_sigs: dict[str, np.ndarray] = {}
    for qid, texts in rollouts.items():
        sigs = [s for s in (signature(t) for t in texts) if s is not None]
        if sigs:
            ref_sigs[str(qid)] = np.stack(sigs)
    out = []
    for hotkey, rows in answers.items():
        comparable = copied = 0
        for row in rows:
            refs = ref_sigs.get(str(row["id"]))
            sig = signature(row.get("completion") or "") if refs is not None else None
            if sig is None:
                continue
            comparable += 1
            copied += bool((refs == sig[None, :]).mean(axis=1).max() >= threshold)
        share = copied / comparable if comparable else 0.0
        out.append(
            RolloutFlag(
                hotkey=hotkey, comparable_rows=comparable, near_copy_rows=copied, share=share, flagged=share > share_threshold
            )
        )
    return out
