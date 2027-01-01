"""Copy check between miners' cleaned answers, and against public reference rollouts. Flags only, never drops.

Each completion is normalised and cut into word 8-gram shingles; the shingle set is reduced to a fixed-size MinHash signature
(numpy, deterministic), so comparing two completions is a vector comparison instead of a set intersection. A miner may give any
number of rows for one id: two miners count as a near-copy on an id when any pair of their rows is one, and the best-matching
pair's similarity is the id's similarity. Identical signatures of one miner and id count once.

Rows are not compared all against all. MinHash LSH banding picks candidate row pairs (same id, different miners) and only those
are verified with the full signature, so time and memory stay roughly linear in the number of rows; see find_copy_pairs.

Cascade stages (build plan C10): every stage's answers file is checked on its own, before round 1, with the stage's
constants (STAGE_COPY, stage_copy_config) and, where the caller gives them, the stage's question texts: shingles of a row's
own question are not counted, so honest answers that restate their question (an IF "repeat the request" constraint, a
code answer that restates the problem's input format) do not look alike. The rollout check runs for maths only: only
Affine has public rollouts.
"""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations

import numpy as np
from pydantic import BaseModel

from validator.side_tournament import stages


SHINGLE_WORDS = 8
SIGNATURE_SIZE = 128
SIMILARITY_THRESHOLD = 0.8  # estimated Jaccard of two completions' shingle sets at or above which they are near-copies
MIN_WORDS = 20  # shorter completions (a bare number, a letter) are skipped: independent answers legitimately coincide
MIN_SHARED_IDS = 50  # a pair with fewer comparable ids is not judged
PAIR_SHARE_THRESHOLD = 0.3  # a pair is flagged when MORE than this share of its comparable ids are near-copies
ROLLOUT_SHARE_THRESHOLD = 0.3  # a miner is flagged when MORE than this share of its comparable rows copy a public rollout
# LSH banding: the signature is cut into LSH_BANDS bands of LSH_ROWS values; two rows become a candidate pair when all values
# of at least one band agree. For rows at Jaccard s, P(candidate) = 1 - (1 - s**LSH_ROWS) ** LSH_BANDS. With 21 x 6 (126 of
# the 128 values): s = 0.8 gives 1 - (1 - 0.262) ** 21 = 0.998 (>= 0.99; 7 x 18 would give only 0.986), s = 0.5 gives 0.28 and
# s = 0.3 gives 0.015, so unrelated rows rarely cost a verification. Candidates are verified with the full signature.
LSH_BANDS = 21
LSH_ROWS = 6
_VERIFY_CHUNK = 200_000  # candidate pairs verified per numpy step, bounds the (chunk, SIGNATURE_SIZE) compare buffer
_SIGNATURE_CHUNK = 8192  # shingles hashed per numpy step of signature: bounds its (chunk, SIGNATURE_SIZE) buffer to 8 MiB
_SEED = 20261224
_MASK = (1 << 64) - 1
_NON_WORD = re.compile(r"[^\w\s]|_", re.UNICODE)


@dataclass(frozen=True)
class StageCopyConfig:
    min_words: int  # shorter completions are skipped
    similarity_threshold: float
    pair_share_threshold: float
    min_shared_ids: int
    rollout_check: bool  # compare with public rollouts (only Affine, the maths stage, has them)


# Per-stage constants. NOT tuned on real answers yet: defaults checked only on the planted sets of
# tests/validator/side_tournament/test_copy_check.py. maths keeps the single-stage values. if: IF responses are often short
# ("answer in fewer than 40 words"), so shorter ones are compared. code: easy problems have one natural solution, so two
# honest miners' solutions are often near-identical; only closer copies count and a larger share of ids must be copies.
STAGE_COPY: dict[stages.Stage, StageCopyConfig] = {
    stages.Stage.MATHS: StageCopyConfig(MIN_WORDS, SIMILARITY_THRESHOLD, PAIR_SHARE_THRESHOLD, MIN_SHARED_IDS, True),
    stages.Stage.IF: StageCopyConfig(12, SIMILARITY_THRESHOLD, PAIR_SHARE_THRESHOLD, MIN_SHARED_IDS, False),
    stages.Stage.CODE: StageCopyConfig(30, 0.9, 0.5, MIN_SHARED_IDS, False),
}
LEGACY_COPY = STAGE_COPY[stages.Stage.MATHS]  # the single-stage check (stage None)


def stage_copy_config(stage: stages.Stage | str | None) -> StageCopyConfig:
    return LEGACY_COPY if stage is None else STAGE_COPY[stages.as_stage(stage)]


def _coefficients() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(_SEED)
    a = rng.integers(1, 2**63, size=SIGNATURE_SIZE, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2**63, size=SIGNATURE_SIZE, dtype=np.uint64)
    return a, b


_A, _B = _coefficients()


def normalise(text: str) -> list[str]:
    return _NON_WORD.sub(" ", text.lower()).split()


def _shingle_hashes(words: list[str]) -> set[int]:
    grams = {" ".join(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)}
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little") for g in grams}


def question_shingles(text: str) -> frozenset[int]:
    """The shingle hashes of a question's text: not counted in its answers' signatures (signature's skip)."""
    return frozenset(_shingle_hashes(normalise(text)))


def signature(text: str, min_words: int = MIN_WORDS, skip: frozenset[int] = frozenset()) -> np.ndarray | None:
    """MinHash signature of the text's word 8-grams but those in skip (its question's), or None when the text has fewer
    than min_words words or no shingle is left."""
    words = normalise(text)
    if len(words) < min_words:
        return None
    grams = _shingle_hashes(words) - skip if skip else _shingle_hashes(words)
    if not grams:
        return None
    hashes = np.fromiter(grams, dtype=np.uint64, count=len(grams))
    out = np.full(SIGNATURE_SIZE, np.iinfo(np.uint64).max, dtype=np.uint64)
    with np.errstate(over="ignore"):  # uint64 arithmetic wraps mod 2**64 by design
        for start in range(0, len(hashes), _SIGNATURE_CHUNK):  # the same minimum, a chunk of shingles at a time
            chunk = hashes[start : start + _SIGNATURE_CHUNK]
            np.minimum(out, (chunk[:, None] * _A[None, :] + _B[None, :]).min(axis=0), out=out)
    return out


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


class QuestionSkip:
    """Per question id, the shingles of its question text (computed once per id; empty without texts)."""

    def __init__(self, question_texts: Mapping[str, str] | None):
        self.texts = question_texts or {}
        self.cache: dict[str, frozenset[int]] = {}

    def __call__(self, qid: str) -> frozenset[int]:
        if qid not in self.texts:
            return frozenset()
        if qid not in self.cache:
            self.cache[qid] = question_shingles(self.texts[qid])
        return self.cache[qid]


def _signatures(
    answers: dict[str, list[dict]], min_words: int = MIN_WORDS, question_texts: Mapping[str, str] | None = None
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Every distinct (miner, id, signature) row: (hotkeys, qids, sigs (N, SIGNATURE_SIZE), owner (N,), qid index (N,))."""
    skip = QuestionSkip(question_texts)
    hotkeys = sorted(answers)
    qid_index: dict[str, int] = {}
    sigs: list[np.ndarray] = []
    owner: list[int] = []
    qid_of: list[int] = []
    for m, hotkey in enumerate(hotkeys):
        seen: set[tuple[str, bytes]] = set()
        for row in answers[hotkey]:
            qid = str(row["id"])
            # a compacted row (copy_stage.compact_rows) carries its signature, computed with the same skip
            sig = row["sig"] if "sig" in row else signature(row.get("completion") or "", min_words, skip(qid))
            if sig is None:
                continue
            key = (qid, sig.tobytes())
            if key in seen:
                continue
            seen.add(key)
            sigs.append(sig)
            owner.append(m)
            qid_of.append(qid_index.setdefault(qid, len(qid_index)))
    stack = np.stack(sigs) if sigs else np.zeros((0, SIGNATURE_SIZE), dtype=np.uint64)
    return hotkeys, list(qid_index), stack, np.array(owner, dtype=np.int64), np.array(qid_of, dtype=np.int64)


def _band_keys(sigs: np.ndarray, qid_of: np.ndarray, band: int) -> np.ndarray:
    """One uint64 per row for (id, band values). Hash collisions only add candidates; verification removes them."""
    with np.errstate(over="ignore"):
        key = qid_of.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        for col in range(band * LSH_ROWS, (band + 1) * LSH_ROWS):
            key = (key ^ sigs[:, col]) * np.uint64(0x100000001B3)
            key ^= key >> np.uint64(29)
    return key


def _band_candidates(sigs: np.ndarray, owner: np.ndarray, qid_of: np.ndarray, band: int) -> np.ndarray:
    """Candidate row pairs (P, 2) of one band: rows in one bucket with different owners.

    Per bucket and miner only the first row is the miner's representative: every row of the bucket is paired with the
    representative of each OTHER miner in the bucket, never with rows of its own miner. A bucket of k rows from g miners yields
    k * (g - 1) pairs, so one miner with 100k near-identical rows in a bucket costs 100k pairs per other miner there, not 100k^2.
    A near-copy row pair is missed in a band only when both of its rows are non-representatives there; it is caught in any of
    the other bands it shares.
    """
    key = _band_keys(sigs, qid_of, band)
    order = np.lexsort((owner, key))
    k, o = key[order], owner[order]
    n = len(order)
    new_bucket = np.ones(n, dtype=bool)
    new_bucket[1:] = k[1:] != k[:-1]
    new_run = new_bucket.copy()  # a run is one (bucket, miner)
    new_run[1:] |= o[1:] != o[:-1]
    run_of = np.cumsum(new_run) - 1
    bucket_of = np.cumsum(new_bucket) - 1
    run_rep = order[new_run]  # representative row of every run
    run_bucket = bucket_of[new_run]
    runs_per_bucket = np.bincount(run_bucket)
    first_run = np.concatenate(([0], np.cumsum(runs_per_bucket)[:-1]))
    g = runs_per_bucket[bucket_of]
    multi = g > 1
    if not multi.any():
        return np.zeros((0, 2), dtype=np.int64)
    rows, runs, buckets, g = order[multi], run_of[multi], bucket_of[multi], g[multi]
    rows_rep = np.repeat(rows, g)
    offsets = np.arange(len(rows_rep)) - np.repeat(np.cumsum(g) - g, g)
    target_run = np.repeat(first_run[buckets], g) + offsets
    keep = target_run != np.repeat(runs, g)
    return np.stack([rows_rep[keep], run_rep[target_run[keep]]], axis=1)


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
    threshold: float | None = None,
    share_threshold: float | None = None,
    min_shared_ids: int | None = None,
    stage: stages.Stage | str | None = None,
    question_texts: Mapping[str, str] | None = None,
) -> list[PairFlag]:
    """Flag miner pairs whose answers are near-copies on more than share_threshold of the ids both answered.

    stage picks the constants (stage_copy_config; None: the single-stage ones); explicit values override them.
    question_texts (question id -> its question text) removes each question's own shingles from its answers."""
    cfg = stage_copy_config(stage)
    threshold = cfg.similarity_threshold if threshold is None else threshold
    share_threshold = cfg.pair_share_threshold if share_threshold is None else share_threshold
    min_shared_ids = cfg.min_shared_ids if min_shared_ids is None else min_shared_ids
    hotkeys, qids, sigs, owner, qid_of = _signatures(answers, cfg.min_words, question_texts)
    n = len(hotkeys)
    shared = np.zeros((n, n), dtype=np.int64)
    copies = np.zeros((n, n), dtype=np.int64)
    sim_sum = np.zeros((n, n), dtype=np.float64)

    owners_by_id: list[set[int]] = [set() for _ in qids]
    for q, m in zip(qid_of.tolist(), owner.tolist()):
        owners_by_id[q].add(m)
    for owners in owners_by_id:
        if len(owners) > 1:
            idx = np.array(sorted(owners))
            shared[np.ix_(idx, idx)] += 1

    pairs = np.concatenate([_band_candidates(sigs, owner, qid_of, b) for b in range(LSH_BANDS)] or [np.zeros((0, 2), np.int64)])
    lo, hi = np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])
    flat = np.unique(lo * len(sigs) + hi)  # each row pair once, whatever bands it came from
    pairs = np.stack([flat // max(len(sigs), 1), flat % max(len(sigs), 1)], axis=1)
    pairs = pairs[(qid_of[pairs[:, 0]] == qid_of[pairs[:, 1]]) & (owner[pairs[:, 0]] != owner[pairs[:, 1]])]
    sims = np.concatenate(
        [np.zeros(0)]
        + [
            (sigs[c[:, 0]] == sigs[c[:, 1]]).mean(axis=1)
            for c in np.split(pairs, range(_VERIFY_CHUNK, len(pairs), _VERIFY_CHUNK))
        ]
    )
    near = sims >= threshold
    pairs, sims = pairs[near], sims[near]
    if len(pairs):
        # best-matching row pair per (id, miner pair)
        a = np.minimum(owner[pairs[:, 0]], owner[pairs[:, 1]])
        b = np.maximum(owner[pairs[:, 0]], owner[pairs[:, 1]])
        group = (qid_of[pairs[:, 0]] * n + a) * n + b
        order = np.lexsort((-sims, group))
        group, a, b, sims = group[order], a[order], b[order], sims[order]
        first = np.ones(len(group), dtype=bool)
        first[1:] = group[1:] != group[:-1]
        a, b, best = a[first], b[first], sims[first]
        np.add.at(copies, (a, b), 1)
        np.add.at(sim_sum, (a, b), best)

    flags = []
    for i, j in combinations(range(n), 2):  # copies/sim_sum are filled for i < j only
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
    stage: stages.Stage | str | None = None,
) -> list[RolloutFlag]:
    """Per miner, the share of its rows that near-copy any public rollout of the same id (best match over the rollouts).
    Maths (and the single-stage check) only: ValueError for a stage without public rollouts."""
    if not stage_copy_config(stage).rollout_check:
        raise ValueError(f"The {stages.as_stage(stage).value} stage has no public rollouts to compare with")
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
            if refs is None:
                sig = None
            else:
                sig = row["rollout_sig"] if "rollout_sig" in row else signature(row.get("completion") or "")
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
