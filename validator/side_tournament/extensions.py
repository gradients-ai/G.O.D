"""The cut of a side tournament cascade round (R1 keeps 8, R2 2: advance.ROUND_KEEP) and the extra questions an undecided
cut adds (D3, WanderingWeights 26 Dec).

Stages: every pool read here is the round's stage pool only (stages.stage_of_round): the IF, maths and code question sets
have their own ids, so one stage's questions are never another's reserve or "used" set. No boss plays a round; a caller
may still keep models out of the cut (ignore_hotkeys): they are evaluated on every extension, so the round's ranking
(combined_round_vectors) covers the same questions as the cut.

Score terms (score_terms.py, round_terms.py): a round's score is its test score plus each model's term total c. The cut
stays per question on the round's test split (and its extensions); each model's vector is shifted by its stored c
(score_terms.shift_vectors) before ranking and before the paired test, so the paired differences move by the models' term
difference and the ranking is by combined score. The driver stores every player's terms before the cut (round_terms). A
player an operator dropped from the round (round_terms.drop_player) is left out of the cut, its extensions and the ranking.

After a round's evals land, round_cut looks at the cut (advance.cut_round) on every question the round has been tested on
so far. When the paired test does not separate the last kept miner from the first dropped one, the same round's trained
models are evaluated on EXTENSION_QUESTIONS more pool questions never evaluated in this tournament, and the cut is looked
at again on all of the round's questions. This repeats until the cut is decided or the reserve runs out; the last look
keeps the top by mean even without separation.

Reserve (reserve_ids): the pool's spare split first, then the final split only when final_split_available. In a week
with a boss the final split stays held out for the final against the boss; in week 1 (no boss) the caller may allow it.
Questions are handed out in the pool's stored order (get_side_pool: by question id), skipping every question already
in an eval set of this tournament, so a restart hands out the same ones.

Storage: an extension is its own eval set, keyed by extension_key(round, index) (round * 100 + index: 101, 102, ... for
round 1) in the round_number column of side_eval_sets, side_evals and side_eval_shards. It is one shard of the round
task's trained models (sharded_eval, with a shard ledger, so a restart re-attaches or reuses a finished shard), and its
eval-set row names the round task. No new table: rounds 1-4 keep their own keys and nothing else reads keys above 100.

Looks and level: a round may be looked at max_looks times (1 + the reserve left when the round starts, in blocks of
EXTENSION_QUESTIONS); each look runs at advance.look_confidence(max_looks) so the overall chance of a wrong cut stays
about 1%. max_looks only counts questions used by earlier rounds, so it is the same at every look and after a restart.

round_cut is idempotent: everything is read from the database on each call, and each call does at most one thing
(plan the next extension, or evaluate the models still missing on it).
"""

import asyncio
import math
from collections.abc import Awaitable
from collections.abc import Callable
from uuid import UUID

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
from core.constants.credentials import RAYONLABS_HF_USERNAME
from core.logging import get_logger
from validator.app.config import Config
from validator.side_tournament import advance
from validator.side_tournament import evals
from validator.side_tournament import round_terms
from validator.side_tournament import sharded_eval
from validator.side_tournament import stages
from validator.side_tournament.pool import SPARE_SPLIT
from validator.side_tournament.score_terms import shift_vectors


logger = get_logger(__name__)

EXTENSION_QUESTIONS = evals.MAX_SHARD_QUESTIONS  # 500 per extension: one shard
EXTENSION_KEY_BASE = stages.EXTENSION_KEY_BASE  # 100
MAX_EXTENSIONS = EXTENSION_KEY_BASE - 1
FINAL_SPLIT = "final"
CUT_ROUND_NUMBERS = tuple(advance.ROUND_KEEP)

# (config, round task, question ids, stage=...) -> the prepared test records of those questions (the task's test file
# columns), from the stage file set the task was made from. The driver passes the real one (driver.load_extension_records);
# tests replace it.
RecordsLoader = Callable[..., Awaitable[list[dict]]]


def _stage_of(round_number: int) -> str:
    return stages.stage_of_round(round_number).value


def _stage_rounds(round_numbers, stage: str) -> list[int]:
    """The rounds of round_numbers that play this stage (in the cascade: one round per stage)."""
    out = []
    for n in round_numbers:
        try:
            if _stage_of(n) == stage:
                out.append(n)
        except stages.UnknownStageError:
            continue
    return out


def extension_key(round_number: int, extension: int) -> int:
    """The round_number under which extension `extension` (1, 2, ...) of round round_number is stored."""
    if round_number not in CUT_ROUND_NUMBERS:
        raise ValueError(f"Round {round_number} has no cut")
    if not 1 <= extension <= MAX_EXTENSIONS:
        raise ValueError(f"Extension {extension} is not in 1..{MAX_EXTENSIONS}")
    return round_number * EXTENSION_KEY_BASE + extension


def reserve_ids(pool_rows: list[dict], final_split_available: bool) -> list[str]:
    """The questions extensions may use, in the order they are handed out: the spare split, then the final split when
    final_split_available (week 1, no boss). Within a split, the pool's stored order (by question id)."""
    splits = [SPARE_SPLIT, FINAL_SPLIT] if final_split_available else [SPARE_SPLIT]
    out: list[str] = []
    for split in splits:
        out.extend(sorted(row["question_id"] for row in pool_rows if row["split"] == split))
    return out


def next_extension_ids(reserve: list[str], used: set[str], size: int = EXTENSION_QUESTIONS) -> list[str]:
    """The next extension's questions: the first `size` reserve questions never evaluated in this tournament."""
    return [qid for qid in reserve if qid not in used][:size]


def max_looks(reserve: list[str], used_before_round: set[str], size: int = EXTENSION_QUESTIONS) -> int:
    """How many times a round's cut may be looked at: its own test set, plus one look per block of `size` reserve
    questions left after the earlier rounds (a last partial block counts)."""
    left = sum(1 for qid in reserve if qid not in used_before_round)
    return 1 + math.ceil(left / size)


async def _extension_plans(tournament_id: str, round_number: int, db) -> list[tuple[int, list[list[str]]]]:
    """(key, plan) of every extension planned for the round, in order."""
    out = []
    for extension in range(1, MAX_EXTENSIONS + 1):
        key = extension_key(round_number, extension)
        sets = await side_sql.get_side_eval_sets(tournament_id, key, db)
        if not sets:
            break
        out.append((key, [list(row["question_ids"]) for row in sets]))
    return out


async def _used_ids(tournament_id: str, round_numbers: list[int], db) -> set[str]:
    """Every question in an eval set of these rounds or of their extensions."""
    used: set[str] = set()
    for n in round_numbers:
        for row in await side_sql.get_side_eval_sets(tournament_id, n, db):
            used.update(row["question_ids"])
        if n in CUT_ROUND_NUMBERS:
            for _, plan in await _extension_plans(tournament_id, n, db):
                used.update(qid for shard in plan for qid in shard)
    return used


async def last_eval_key(tournament_id: str, round_number: int, db) -> int:
    """The key of the round's latest eval set: its last extension, or the round itself."""
    plans = await _extension_plans(tournament_id, round_number, db)
    return plans[-1][0] if plans else round_number


async def _evaluate_extension(
    tournament_id: str,
    round_number: int,
    key: int,
    plan: list[list[str]],
    task_id: str,
    hotkeys: list[str],
    config: Config,
    load_records: RecordsLoader,
) -> None:
    """Evaluate each of hotkeys' round outputs on the extension, all at once (each shard waits for eval GPU capacity),
    storing each that combines. A failure is logged and retried on the next call."""
    db = config.psql_db
    stage = _stage_of(round_number)
    task = await task_sql.get_task(UUID(task_id), db)
    pool_refs = {row.get("source_ref") for row in await side_sql.get_side_pool(tournament_id, db, stage=stage)}
    if len(pool_refs) != 1 or None in pool_refs:
        raise evals.SideEvalError(f"{tournament_id}'s {stage} pool comes from {sorted(map(str, pool_refs))}, not one set")
    records = await load_records(config, task, [qid for shard in plan for qid in shard], stage=stage)

    async def one(hotkey: str) -> None:
        repo_name = await task_sql.get_expected_repo_name(UUID(task_id), hotkey, db)
        if not repo_name:
            raise evals.SideEvalError(f"{hotkey[:8]} has no output repo on the round {round_number} task")
        ledger = sharded_eval.ShardLedger(tournament_id, key, hotkey, db)
        combined = await sharded_eval.run_sharded_grpo_eval(
            task,
            f"{RAYONLABS_HF_USERNAME}/{repo_name}",
            plan,
            records,
            seed_key=f"{tournament_id}:{key}",
            ledger=ledger,
            eval_key=key,  # the extension's key names its stage's question id key (IF rows: extra.id)
        )
        await sharded_eval.store_sharded_eval(tournament_id, key, hotkey, combined, db)

    results = await asyncio.gather(*(one(hotkey) for hotkey in hotkeys), return_exceptions=True)
    for hotkey, result in zip(hotkeys, results):
        if isinstance(result, BaseException):
            logger.warning(f"Side round {round_number} of {tournament_id}: extension {key} eval of {hotkey[:8]} failed: {result}")


async def combined_round_vectors(tournament_id: str, round_number: int, db) -> dict[str, list[float]]:
    """Every model's vector on the round's own test set followed by each of its extensions, in order, for the models that
    have a vector on all of them (the questions the cut was decided on), each shifted by the model's stored term total (the
    round's score: a model's mean is its combined score)."""
    dropped = await round_terms.dropped_players(tournament_id, round_number, db)
    stored_vectors = await evals.get_round_vectors(tournament_id, round_number, db)
    vectors = {hotkey: list(vec) for hotkey, vec in stored_vectors.items() if hotkey not in dropped}
    if round_number in CUT_ROUND_NUMBERS:
        for key, _ in await _extension_plans(tournament_id, round_number, db):
            stored = await evals.get_round_vectors(tournament_id, key, db)
            vectors = {hotkey: vec + list(stored[hotkey]) for hotkey, vec in vectors.items() if hotkey in stored}
    return shift_vectors(vectors, await round_terms.term_totals(tournament_id, round_number, db))


async def round_cut(
    tournament_id: str,
    round_number: int,
    task_id: str,
    config: Config,
    load_records: RecordsLoader,
    final_split_available: bool = False,
    ignore_hotkeys: frozenset[str] = frozenset(),
) -> advance.CutResult | None:
    """The round's cut once it is settled, or None while an extension is being planned or evaluated (call again).

    Call after the round's own evals are stored. The field is every miner with a vector on the round's test set except
    ignore_hotkeys (evaluated on each extension like the field, never cut); each extension must hold a vector of
    every evaluated model before the next look (a model whose extension eval keeps failing holds the round). A player an
    operator dropped (round_terms.dropped_players) is not in the field and not evaluated. An empty field gives a result
    with nobody advanced."""
    db = config.psql_db
    totals = await round_terms.term_totals(tournament_id, round_number, db)
    keep = advance.ROUND_KEEP[round_number]
    stage = _stage_of(round_number)
    dropped = await round_terms.dropped_players(tournament_id, round_number, db)
    evaluated = {h: v for h, v in (await evals.get_round_vectors(tournament_id, round_number, db)).items() if h not in dropped}
    base = {hotkey: vec for hotkey, vec in evaluated.items() if hotkey not in ignore_hotkeys}
    if not base:
        return advance.CutResult(
            miners=[], advanced=[], keep=keep, status="no_test", confidence=None, lower_bound=None, n_questions=0, runner_up=None
        )
    if len(base) <= keep:
        return advance.cut_round(shift_vectors(base, totals), keep, advance.ACCURACY_RULE.confidence, last_look=True)

    reserve = reserve_ids(await side_sql.get_side_pool(tournament_id, db, stage=stage), final_split_available)
    earlier = await _used_ids(tournament_id, _stage_rounds([n for n in CUT_ROUND_NUMBERS if n < round_number], stage), db)
    looks_allowed = max_looks(reserve, earlier)
    confidence = advance.look_confidence(looks_allowed)

    field = sorted(base)
    to_evaluate = sorted(evaluated)  # the field and the ignored models that played
    vectors = {hotkey: list(base[hotkey]) for hotkey in field}
    plans = await _extension_plans(tournament_id, round_number, db)
    for key, plan in plans:
        stored = await evals.get_round_vectors(tournament_id, key, db)
        missing = [hotkey for hotkey in to_evaluate if hotkey not in stored]
        if missing:
            await _evaluate_extension(tournament_id, round_number, key, plan, task_id, missing, config, load_records)
            return None
        for hotkey in field:
            vectors[hotkey].extend(stored[hotkey])

    looks = 1 + len(plans)
    cut = advance.cut_round(shift_vectors(vectors, totals), keep, confidence, last_look=looks >= looks_allowed)
    logger.info(
        f"Side round {round_number} of {tournament_id}: look {looks} of {looks_allowed} at {confidence:.5f} on "
        f"{cut.n_questions} questions: {cut.status} (lower bound {cut.lower_bound})"
    )
    if cut.decided:
        return cut

    used = await _used_ids(tournament_id, _stage_rounds([*CUT_ROUND_NUMBERS, evals.SIDE_FINAL_ROUND_NUMBER], stage), db)
    ids = next_extension_ids(reserve, used)
    if not ids:  # the reserve went to another eval set since the round started: nothing left to add
        logger.warning(f"Side round {round_number} of {tournament_id}: no reserve question left; cut by mean")
        return advance.cut_round(shift_vectors(vectors, totals), keep, confidence, last_look=True)
    key = extension_key(round_number, len(plans) + 1)
    await sharded_eval.plan_sharded_eval(tournament_id, key, ids, db, task_id=task_id)
    logger.info(f"Side round {round_number} of {tournament_id}: cut undecided, extension {key} of {len(ids)} questions planned")
    return None
