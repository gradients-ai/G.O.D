"""Draw of the question pools of a Cascade tournament.

Pure and deterministic: the same candidates and seed always give the same draw. The seed is chosen by the validator after
the miners' answers are revealed, so the draw cannot be known when answers are written.

Two shapes:
  legacy single stage   draw_pool(candidates, seed): one maths pool of POOL_SIZE split r1/r2/r3/final/spare.
  cascade               draw_stage_pool(candidates, seed, stage): one pool per stage (stages.stage_split_sizes: the
                        round's split and the stage's held-out gate splits, all disjoint), each from the stage's
                        own question set with its own seed
                        derive_seed(secret, tournament_id, stage), all from one secret made after the deadline.
                        exclude: ids never drawn; for code the audit's pool exclusions (audit_excluded_ids: cheatable
                        and clustered questions), which stay in the training set.

A candidate of tier train_only (synthetic code problems, build_code_dataset.py) is never drawn, in any stage. The code
stage's draw is stratified by test strength (the set's test_strength tag, candidate_tags): every split takes at least
STRONG_MIN_SHARE of its questions with strong tests, more when the eligible questions hold a larger share (the same share
in every split), and all splits together take at most STRONG_MAX_DRAWN_SHARE of the eligible strong questions, so the
rest stay in the training set; StratifiedDrawError when both cannot hold. A code set with no strength tags at all (built
before them) is drawn plainly.

The IF stage's draw gives round 1's test split an exact checkable quota (decision 2027-01-02): CHECKABLE_SHARE of it
(rounded down) from the questions tagged checkable (build_checkable_if.py writes
extra.checkable, candidate_tags), the rest from the plain ones, each split in a seeded order; the held-out splits
(gate_r2, gate_final: 200 standard IF questions each, section 12) are drawn from the plain questions left over, never a
checkable one. CheckableDrawError when either kind is short,
and for an IF set with no checkable tag at all (not the gold-filtered checkable pool: a wrong pin), so the draw holds
with the pool-hold alert and never falls back to the plain draw. The maths stage keeps the plain draw.
"""

import hashlib
import json
import math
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
TIER_TRAIN_ONLY = "train_only"  # build_code_dataset.TIER_TRAIN_ONLY: never drawn
STRONG = "strong"  # build_code_dataset.test_strength
# WanderingWeights, 2027-01-02: each code split at least a third strong-test questions, and enough strong ones left in the
# miners' train file (bot default: the splits take at most half of them).
STRONG_MIN_SHARE = 1 / 3
STRONG_MAX_DRAWN_SHARE = 1 / 2
STRATIFIED_STAGES = frozenset({stages.Stage.CODE})
# The IF stage: round 1's test split (and a spare split, when an override gives one) half checkable, half plain (decision
# 2027-01-02); the held-out splits hold plain questions only (section 12).
CHECKABLE_STAGES = frozenset({stages.Stage.IF})
CHECKABLE_SPLITS = ("r1", SPARE_SPLIT)
CHECKABLE_SHARE = 0.5


class InsufficientCandidatesError(ValueError):
    """Fewer distinct candidate questions than the pool needs."""


class StratifiedDrawError(InsufficientCandidatesError):
    """The stratified draw cannot give every split its strong-test share within the cap on strong questions drawn."""


class CheckableDrawError(InsufficientCandidatesError):
    """The IF draw has too few checkable (or plain) questions for the checkable quota of its splits."""


@dataclass(frozen=True)
class Candidate:
    """One question of a stage's question set. extra: the question's grading data (the row's extra: IF constraints, code
    tests), which the stage's grader and scan read; None for maths, whose grading data is the gold answer alone."""

    id: str
    prompt: str
    answer: str
    extra: dict | None = field(default=None, compare=False, hash=False)
    test_strength: str | None = field(default=None, compare=False, hash=False)  # code: "strong" / "weak"; None untagged
    tier: str | None = field(default=None, compare=False, hash=False)  # code: "main" / "train_only" (never drawn)
    checkable: bool | None = field(default=None, compare=False, hash=False)  # IF: True on a checkable question
    tail: bool | None = field(default=None, compare=False, hash=False)  # IF: True on a checkable question with a tail rule

    def grading_extra(self) -> dict:
        """The extra the stage's grader (grade.py) and scan (scan.pool_texts) read for this question."""
        return self.extra if self.extra is not None else {"answer": self.answer}


def candidate_tags(extra: object) -> dict[str, str | bool | None]:
    """The Candidate fields a question set row's extra (a dict or its JSON text) carries: test_strength and tier, as
    build_code_dataset.question_row writes them, and checkable (True only when the extra's checkable is true, as
    build_checkable_if.py writes it) and tail (True when its primary rule is from the tail, the round record's
    tail_mean); None for a row without them (maths, older code and IF sets)."""
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except ValueError:
            extra = None
    extra = extra if isinstance(extra, dict) else {}
    strength, tier = extra.get("test_strength"), extra.get("tier")
    return {
        "test_strength": strength if isinstance(strength, str) else None,
        "tier": tier if isinstance(tier, str) else None,
        "checkable": True if extra.get("checkable") is True else None,
        "tail": True if extra.get("checkable") is True and extra.get("tail") is True else None,
    }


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
    stratify: bool = False,
    checkable_quota: bool = False,
) -> dict[str, list[str]]:
    """Draw ids and split them; splits are disjoint and come in the order of sizes.

    sizes None (legacy): pool_size (default POOL_SIZE) ids into r1/r2/r3/final (ROUND_SPLIT_SIZES) and spare, the remainder.
    sizes given (a stage pool, stages.stage_split_sizes): exactly sum(sizes) ids, each split its size; pool_size unused.
    exclude: ids never drawn (they stay candidates for training: the caller's train ids are not changed); train_only
    candidates are never drawn either.
    stratify: each split takes its strong_quotas of strong-test candidates (when any candidate is tagged).
    checkable_quota: each split of CHECKABLE_SPLITS takes checkable_quotas of checkable candidates; CheckableDrawError
    when no candidate is tagged checkable (the plain draw is checkable_quota=False, never a fallback).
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
    excluded = set(exclude) | {c.id for c in candidates if c.tier == TIER_TRAIN_ONLY}
    ids = sorted({c.id for c in candidates} - excluded)
    if len(ids) < total:
        raise InsufficientCandidatesError(f"Need {total} distinct candidate questions, got {len(ids)}")
    rng = derive_rng(seed)
    if stratify and any(c.test_strength is not None for c in candidates):
        strong = {c.id for c in candidates if c.test_strength == STRONG} & set(ids)
        return _stratified(rng, ids, strong, sizes)
    if checkable_quota:
        _require_checkable_tags(candidates)
        checkable = {c.id for c in candidates if c.checkable} & set(ids)
        return _checkable_draw(rng, ids, checkable, sizes)
    drawn = rng.sample(ids, total)
    splits: dict[str, list[str]] = {}
    start = 0
    for name, size in sizes.items():
        splits[name] = drawn[start : start + size]
        start += size
    return splits


def min_strong_needed(sizes: dict[str, int]) -> int:
    """The fewest drawable strong-test questions a stratified draw of these split sizes needs (strong_quotas: each split's
    STRONG_MIN_SHARE, within STRONG_MAX_DRAWN_SHARE of the strong ones)."""
    need = sum(math.ceil(size * STRONG_MIN_SHARE - 1e-9) for size in sizes.values())
    n = math.ceil(need / STRONG_MAX_DRAWN_SHARE - 1e-9)
    while math.floor(n * STRONG_MAX_DRAWN_SHARE) < need:
        n += 1
    return n


def checkable_quotas(sizes: dict[str, int]) -> dict[str, int]:
    """Checkable questions per split of an IF draw: CHECKABLE_SHARE of each of CHECKABLE_SPLITS (rounded down), 0 for the
    others (the held-out splits draw from the plain questions left over)."""
    return {name: math.floor(size * CHECKABLE_SHARE + 1e-9) if name in CHECKABLE_SPLITS else 0 for name, size in sizes.items()}


def _require_checkable_tags(candidates: list[Candidate]) -> None:
    """CheckableDrawError for a question set without any checkable question: the IF stage is pinned to a set that is not
    the gold-filtered checkable pool (build_checkable_if.py; stages.CHECKABLE_IF_POOL_PENDING)."""
    if not any(c.checkable for c in candidates):
        raise CheckableDrawError(
            f"the IF question set has no checkable question ({len(candidates)} candidates, none tagged extra.checkable): "
            "it is not the gold-filtered checkable pool (build_checkable_if.py), so round 1 would have no answer-checked "
            "half; pin that pool in stages.py"
        )


def _checkable_counts(sizes: dict[str, int], n_checkable: int, n_eligible: int) -> tuple[int, int]:
    """(checkable, plain) the quota splits need; CheckableDrawError when the set has fewer of either, or too few plain
    questions left for the other splits (the held-out splits: plain only)."""
    quotas = checkable_quotas(sizes)
    need_c = sum(quotas.values())
    need_p = sum(sizes[name] - quotas[name] for name in sizes if name in CHECKABLE_SPLITS)
    need_other = sum(size for name, size in sizes.items() if name not in CHECKABLE_SPLITS)
    n_plain = n_eligible - n_checkable
    if n_checkable < need_c or n_plain < need_p + need_other:
        raise CheckableDrawError(
            f"the splits {sizes} need {need_c} checkable and {need_p} plain questions for "
            f"{', '.join(CHECKABLE_SPLITS)} ({CHECKABLE_SHARE:.0%} checkable) and {need_other} plain ones for the "
            f"held-out splits, the set has {n_checkable} checkable and {n_plain} plain drawable ones"
        )
    if n_eligible < sum(sizes.values()):
        raise InsufficientCandidatesError(f"Need {sum(sizes.values())} distinct candidate questions, got {n_eligible}")
    return need_c, need_p


def _checkable_draw(rng: random.Random, ids: list[str], checkable: set[str], sizes: dict[str, int]) -> dict[str, list[str]]:
    """The IF draw with checkable_quotas: the quota splits' checkable and plain questions, then the other splits (the
    held-out splits) from the plain questions left over, each split in a seeded order."""
    need_c, need_p = _checkable_counts(sizes, len(checkable), len(ids))
    quotas = checkable_quotas(sizes)
    c_drawn = rng.sample([i for i in ids if i in checkable], need_c)
    p_drawn = rng.sample([i for i in ids if i not in checkable], need_p)
    taken = set(c_drawn) | set(p_drawn)
    rest = [i for i in ids if i not in taken and i not in checkable]
    others = rng.sample(rest, sum(size for name, size in sizes.items() if name not in CHECKABLE_SPLITS))
    splits: dict[str, list[str]] = {}
    c = p = o = 0
    for name, size in sizes.items():
        if name in CHECKABLE_SPLITS:
            part = c_drawn[c : c + quotas[name]] + p_drawn[p : p + size - quotas[name]]
            c, p = c + quotas[name], p + size - quotas[name]
            rng.shuffle(part)
        else:
            part = others[o : o + size]
            o += size
        splits[name] = part
    return splits


def stage_draw_check(candidates: list[Candidate], stage: stages.Stage | str, exclude: Collection[str] = ()) -> dict[str, object]:
    """Whether draw_stage_pool can draw these candidates, without drawing (a pin-time check of a question set: the audit
    runs it): {"ok", "error", "sizes", "stratified", "drawable", "strong", "weak", "strong_needed", "checkable_quota",
    "checkable", "checkable_needed"} (strong, weak and strong_needed None unless stratified; checkable and
    checkable_needed None without the checkable quota). error is the InsufficientCandidatesError, StratifiedDrawError or
    CheckableDrawError text, with the numbers, that draw_stage_pool raises for every seed; None when it draws."""
    item = stages.as_stage(stage)
    sizes = stages.stage_split_sizes(item)
    excluded = set(exclude) | {c.id for c in candidates if c.tier == TIER_TRAIN_ONLY}
    ids = {c.id for c in candidates} - excluded
    stratified = item in STRATIFIED_STAGES and any(c.test_strength is not None for c in candidates)
    out: dict[str, object] = {"ok": True, "error": None, "sizes": sizes, "stratified": stratified, "drawable": len(ids)}
    quota = item in CHECKABLE_STAGES
    out.update(strong=None, weak=None, strong_needed=None, checkable_quota=quota, checkable=None, checkable_needed=None)
    if quota:
        n_checkable = len({c.id for c in candidates if c.checkable} & ids)
        out.update(checkable=n_checkable, checkable_needed=sum(checkable_quotas(sizes).values()))
    if stratified:
        n_strong = len({c.id for c in candidates if c.test_strength == STRONG} & ids)
        out.update(strong=n_strong, weak=len(ids) - n_strong, strong_needed=min_strong_needed(sizes))
    try:
        if len(ids) < sum(sizes.values()):
            raise InsufficientCandidatesError(f"Need {sum(sizes.values())} distinct candidate questions, got {len(ids)}")
        if stratified:
            strong_quotas(sizes, n_strong, len(ids))
        if quota:
            _require_checkable_tags(candidates)
            _checkable_counts(sizes, n_checkable, len(ids))
    except InsufficientCandidatesError as e:
        out.update(ok=False, error=str(e))
    return out


def strong_quotas(sizes: dict[str, int], n_strong: int, n_eligible: int) -> dict[str, int]:
    """Strong-test questions per split: each split the larger of STRONG_MIN_SHARE of its size (rounded up) and the
    eligible questions' strong share of it, the total cut back to at most STRONG_MAX_DRAWN_SHARE of n_strong (never below
    the minimum: largest remainder, in split order). StratifiedDrawError when the minimum needs more strong questions than
    the cap allows, or the weak questions cannot fill the rest."""
    cap = math.floor(n_strong * STRONG_MAX_DRAWN_SHARE)
    floor = {name: math.ceil(size * STRONG_MIN_SHARE - 1e-9) for name, size in sizes.items()}
    share = n_strong / n_eligible if n_eligible else 0.0
    target = {name: max(floor[name], min(size, round(size * share))) for name, size in sizes.items()}
    need = sum(floor.values())
    if need > cap:
        raise StratifiedDrawError(
            f"the splits {sizes} need {need} strong-test questions ({STRONG_MIN_SHARE:.0%} each), but at most {cap} of the "
            f"{n_strong} strong ones may be drawn ({STRONG_MAX_DRAWN_SHARE:.0%}): the set needs at least "
            f"{min_strong_needed(sizes)} drawable strong-test questions for these splits"
        )
    if sum(target.values()) > cap:
        extra = {name: target[name] - floor[name] for name in sizes}
        room = cap - need
        total_extra = sum(extra.values())
        exact = {name: extra[name] * room / total_extra for name in sizes}
        quota = {name: floor[name] + math.floor(exact[name]) for name in sizes}
        left = cap - sum(quota.values())
        for name in sorted(sizes, key=lambda n: (-(exact[n] - math.floor(exact[n])), list(sizes).index(n)))[:left]:
            quota[name] += 1
        target = quota
    n_weak = n_eligible - n_strong
    weak_needed = sum(sizes.values()) - sum(target.values())
    short = weak_needed - n_weak
    if short > 0 and sum(target.values()) + short <= cap:  # too few weak ones: more strong ones, within the cap
        for name, size in sizes.items():
            add = min(short, size - target[name])
            target[name] += add
            short -= add
        weak_needed = n_weak
    if weak_needed > n_weak:
        raise StratifiedDrawError(
            f"the splits {sizes} need {weak_needed} weak-test questions beside {sum(target.values())} strong ones, "
            f"the set has {n_weak} (and {n_strong} strong, at most {cap} drawn)"
        )
    return target


def _stratified(rng: random.Random, ids: list[str], strong: set[str], sizes: dict[str, int]) -> dict[str, list[str]]:
    """The split draw with strong_quotas strong-test questions per split; each split's ids in a seeded order."""
    quotas = strong_quotas(sizes, len(strong), len(ids))
    strong_ids = [i for i in ids if i in strong]
    weak_ids = [i for i in ids if i not in strong]
    strong_drawn = rng.sample(strong_ids, sum(quotas.values()))
    weak_drawn = rng.sample(weak_ids, sum(sizes.values()) - sum(quotas.values()))
    splits: dict[str, list[str]] = {}
    s = w = 0
    for name, size in sizes.items():
        part = strong_drawn[s : s + quotas[name]] + weak_drawn[w : w + size - quotas[name]]
        s, w = s + quotas[name], w + size - quotas[name]
        rng.shuffle(part)
        splits[name] = part
    return splits


def draw_stage_pool(
    candidates: list[Candidate], seed: str, stage: stages.Stage | str, exclude: Collection[str] = ()
) -> dict[str, list[str]]:
    """A cascade stage's pool: stages.stage_split_sizes(stage) drawn from that stage's own candidates and seed, never an
    id of exclude (code: the audit's pool exclusions, audit_excluded_ids) or a train_only candidate; stratified by test
    strength for the code stage (STRATIFIED_STAGES); the IF stage's test split half checkable
    (CHECKABLE_STAGES)."""
    item = stages.as_stage(stage)
    sizes = stages.stage_split_sizes(item)
    return draw_pool(
        candidates, seed, sizes=sizes, exclude=exclude, stratify=item in STRATIFIED_STAGES,
        checkable_quota=item in CHECKABLE_STAGES,
    )  # fmt: skip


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
