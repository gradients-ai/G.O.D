"""Rules inside the maths and code stages (the design's section 12, step 13): a seeded share of every split's questions
gets rule sentences, attached when the split's test records are cut from the pinned question set. The pool files are not
changed, and the miners' train file never holds a ruled row.

Per split of a stage with a ruled share (stages.StageSpec.ruled_share: maths and code 0.2, so 100 of 500):

    ruled ids    random.Random(f"{seed}:ruled:{split}").sample(the split's ids sorted, round(share x n)), seed the stage's
                 pool seed (side_pool.seed, secret until the tournament is completed, then published)
    an item's    stage_item_rules.draw_stage_rules(stage, prompt, random.Random(f"{seed}:rules:{id}"), gold) (gold: the
    rules        maths row's extra.answer; code reads none)
    the record   the prompt, a blank line and the rule sentences; the extra keeps every field and gains instruction_ids,
                 kwargs, answer_only (0.5), stem (the prompt as it was), tail and ruled
    records_hash sha256 of the canonical JSON of [{"id", "instruction_ids", "kwargs"}] of the ruled ids in sorted order
                 (the same form as the MCQ term's, gates.mcq_records_hash)

Where: the round's test split (round_test_set.side_round_split: maths r2, code final) and the maths pool's held-out
gate_final (gates.build_heldout_gate_set, the final's held-out maths term). The stage reward (stages.StageSpec.
reward_function: validator/tasks/rewards/stage_rules.py) grades a plain row as the stage grader alone and a ruled row as
the grader plus its rules. The round record stores plain_mean and ruled_mean per split (information only; the cut reads
the one mean) and the records_hash; ops/tools/side_tournament/recompute_pool_draw.py --stage-rules prints the ruled ids
and the records_hash from the published seeds.
"""

import hashlib
import json
import random
from collections.abc import Iterable
from dataclasses import dataclass
from dataclasses import field

from core.logging import get_logger
from ops.tools.side_tournament import stage_item_rules as sir
from validator.side_tournament import stages


logger = get_logger(__name__)


STAGE_RULES = {stages.Stage.MATHS: sir.MATHS, stages.Stage.CODE: sir.CODE}


class StageRulesError(ValueError):
    pass


def ruled_share(stage: stages.Stage | str) -> float:
    """The stage's ruled share (0.0: no rules)."""
    return float(stages.spec(stage).ruled_share)


def ruled_splits(stage: stages.Stage | str) -> frozenset[str]:
    """The splits of the stage whose questions get rules: the cascade's (its round's split and its held-out splits: maths
    r2 and gate_final, code final); never the legacy single-stage splits (r1, r3) nor a spare."""
    item = stages.spec(stage)
    if item.ruled_share <= 0:
        return frozenset()
    return frozenset({item.split} | (set(item.split_sizes) & set(stages.GATE_SPLITS)))


def ruled_count(n: int, share: float) -> int:
    """round(share x n) ruled questions of a split of n (100 of 500 at 0.2)."""
    return max(0, min(n, int(round(share * n + 1e-9))))


def ruled_ids(seed: str, split: str, ids: Iterable[str], share: float) -> frozenset[str]:
    """The split's ruled ids: a draw of ruled_count(n, share) of its ids (sorted first), seeded by (seed, split)."""
    ordered = sorted({str(i) for i in ids})
    return frozenset(random.Random(f"{seed}:ruled:{split}").sample(ordered, ruled_count(len(ordered), share)))


def rules_rng(seed: str, question_id: str) -> random.Random:
    return random.Random(f"{seed}:rules:{question_id}")


def tail_of(stage: stages.Stage | str, seed: str, question_id: str) -> bool:
    """Whether the ruled question's primary rule is from the tail (the first draw of its rng)."""
    return sir.tail_drawn(STAGE_RULES[stages.as_stage(stage)], rules_rng(seed, question_id))


def records_hash(entries: list[dict]) -> str:
    """sha256 of the canonical JSON of the ruled records' entries (id, instruction_ids, kwargs), sorted by id."""
    ordered = sorted(entries, key=lambda entry: entry["id"])
    return hashlib.sha256(json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _extra_dict(extra: object) -> dict:
    if isinstance(extra, str):
        extra = json.loads(extra)
    if not isinstance(extra, dict):
        raise StageRulesError("a question's extra is not a JSON object")
    return extra


def rule_question(stage: stages.Stage | str, seed: str, question_id: str, prompt: str, extra: object) -> tuple[str, dict, dict]:
    """(ruled prompt, ruled extra, records_hash entry) of one ruled question."""
    stage = stages.as_stage(stage)
    name = STAGE_RULES[stage]
    extra = dict(_extra_dict(extra))
    gold = extra.get("answer") if stage is stages.Stage.MATHS else None
    draw = sir.draw_stage_rules(name, str(prompt), rules_rng(seed, question_id), None if gold is None else str(gold))
    extra.update(sir.row_extra(str(prompt), draw))
    entry = {"id": str(question_id), "instruction_ids": list(draw.ids), "kwargs": [dict(k) for k in draw.kwargs]}
    return sir.ruled_prompt(prompt, draw), extra, entry


@dataclass(frozen=True)
class RuledSplit:
    """What a split's rule draw gave: its ruled ids, those with a tail primary rule, and the records_hash."""

    stage: str
    split: str
    ruled_ids: frozenset[str]
    tail_ids: frozenset[str] = frozenset()
    records_hash: str | None = None
    entries: tuple = field(default=(), compare=False)

    def record(self) -> dict:
        """The stored form (the round record's test_parts, a held-out term's fingerprint)."""
        return {
            "split": self.split,
            "ruled_n": len(self.ruled_ids),
            "records_hash": self.records_hash,
            "ruled_ids": sorted(self.ruled_ids),
        }


def rule_rows(
    stage: stages.Stage | str, seed: str | None, split: str, rows: list[tuple[str, str, object]]
) -> tuple[list[tuple[str, object]], RuledSplit]:
    """The split's rows (question id, prompt, extra) with rules on its ruled ids: [(prompt, extra)] in the rows' order
    (an extra keeps its type: JSON text stays text) and the RuledSplit. A stage without a ruled share gets its rows back
    unchanged, and so does a split that takes no rules (ruled_splits). StageRulesError without a seed, or for repeated
    ids."""
    stage = stages.as_stage(stage)
    share = ruled_share(stage)
    if share <= 0 or split not in ruled_splits(stage):
        return [(prompt, extra) for _, prompt, extra in rows], RuledSplit(stage.value, split, frozenset())
    if not seed:
        raise StageRulesError(f"the {stage.value} pool's {split} split has no seed: its rules cannot be drawn")
    ids = [str(qid) for qid, _, _ in rows]
    if len(set(ids)) != len(ids):
        raise StageRulesError(f"the {stage.value} {split} split repeats a question")
    chosen = ruled_ids(seed, split, ids, share)
    out, entries, tails = [], [], set()
    for qid, prompt, extra in rows:
        qid = str(qid)
        if qid not in chosen:
            out.append((prompt, extra))
            continue
        ruled_prompt, ruled_extra, entry = rule_question(stage, seed, qid, prompt, extra)
        if ruled_extra.get("tail"):
            tails.add(qid)
        entries.append(entry)
        out.append((ruled_prompt, json.dumps(ruled_extra, ensure_ascii=False) if isinstance(extra, str) else ruled_extra))
    return out, RuledSplit(stage.value, split, chosen, frozenset(tails), records_hash(entries), tuple(entries))


def pool_seed(pool_rows: list[dict], stage: stages.Stage | str) -> str | None:
    """The one seed of a stage's side_pool rows; None when they carry none. StageRulesError for two seeds."""
    stage = stages.as_stage(stage).value
    seeds = {row.get("seed") for row in pool_rows if (row.get("stage") or stages.DEFAULT_STAGE.value) == stage}
    seeds.discard(None)
    if len(seeds) > 1:
        raise StageRulesError(f"the {stage} pool has {len(seeds)} seeds")
    return str(next(iter(seeds))) if seeds else None


def rule_dataset(ds, stage: stages.Stage | str, seed: str | None, split: str, key: str, prompt_column: str, extra_column: str):
    """(the test Dataset with rules on its ruled ids, RuledSplit): a round's test split (round_test_set.side_round_split)."""
    from datasets import Dataset

    from validator.side_tournament.round_test_set import question_id

    if ruled_share(stage) <= 0:
        return ds, RuledSplit(stages.as_stage(stage).value, split, frozenset())
    prompts, extras = ds[prompt_column], ds[extra_column]
    rows = [(question_id(extra, key), prompt, extra) for prompt, extra in zip(prompts, extras)]
    if any(qid is None for qid, _, _ in rows):
        raise StageRulesError(f"a {split} row has no question id")
    ruled, drawn = rule_rows(stage, seed, split, rows)
    data = {name: ds[name] for name in ds.column_names}
    data[prompt_column] = [prompt for prompt, _ in ruled]
    data[extra_column] = [extra for _, extra in ruled]
    return Dataset.from_dict(data, features=ds.features), drawn


def rule_records(
    records: list[dict], stage: stages.Stage | str, seed: str | None, split: str, key: str, prompt_key: str, extra_key: str
) -> tuple[list[dict], RuledSplit]:
    """(prepared eval records with rules on their ruled ids, RuledSplit): a held-out split (gates.build_heldout_gate_set)."""
    if ruled_share(stage) <= 0:
        return records, RuledSplit(stages.as_stage(stage).value, split, frozenset())
    rows = []
    for record in records:
        qid = _extra_dict(record.get(extra_key)).get(key)
        if qid is None:
            raise StageRulesError(f"a {split} record has no question id")
        rows.append((str(qid), record.get(prompt_key), record.get(extra_key)))
    ruled, drawn = rule_rows(stage, seed, split, rows)
    return [{**record, prompt_key: prompt, extra_key: extra} for record, (prompt, extra) in zip(records, ruled)], drawn


def split_parts(plan_ids: list[str], vector: list[float], ruled: Iterable[str], tail: Iterable[str] = ()) -> dict:
    """A split's parts over a vector in the plan's question order: {"plain_mean", "plain_n", "ruled_mean", "ruled_n",
    "tail_mean", "tail_n"} (mean None for a part without questions). Information only: the cut reads the one mean.
    ValueError when the vector and the plan differ in length."""
    if len(plan_ids) != len(vector):
        raise ValueError(f"the vector has {len(vector)} entries, the plan {len(plan_ids)} questions")
    ruled, tail = set(ruled), set(tail)
    out = {}
    for name, keep in (("plain", False), ("ruled", True)):
        values = [value for qid, value in zip(plan_ids, vector) if (qid in ruled) == keep]
        out[f"{name}_mean"] = sum(values) / len(values) if values else None
        out[f"{name}_n"] = len(values)
    values = [value for qid, value in zip(plan_ids, vector) if qid in tail]
    out["tail_mean"], out["tail_n"] = (sum(values) / len(values) if values else None), len(values)
    return out


async def split_draw(tournament_id: str, stage: stages.Stage | str, split: str, db) -> RuledSplit | None:
    """The rule draw of a split of the tournament's pool, as the split's records were cut (the stage's question set at its
    pinned version, read again): None for a stage without a ruled share or a split without questions."""
    import validator.db.sql.side_tournament as side_sql
    from validator.side_tournament import stage_data
    from validator.side_tournament.round_test_set import EXTRA_COLUMN
    from validator.side_tournament.round_test_set import PROMPT_COLUMN
    from validator.side_tournament.round_test_set import question_id
    from validator.side_tournament.round_test_set import question_rows

    stage = stages.as_stage(stage)
    if ruled_share(stage) <= 0:
        return None
    pool_rows = await side_sql.get_side_pool(tournament_id, db, split=split, stage=stage.value)
    ids = {str(row["question_id"]) for row in pool_rows}
    if not ids:
        return None
    files = await stage_data.stage_files(stage)
    ds = question_rows(await stage_data.load_stage_dataset(files), ids, f"{split} questions", stages.question_id_key(stage),
                       stage.value)  # fmt: skip
    key = stages.question_id_key(stage)
    rows = [(question_id(extra, key), prompt, extra) for prompt, extra in zip(ds[PROMPT_COLUMN], ds[EXTRA_COLUMN])]
    _, drawn = rule_rows(stage, pool_seed(pool_rows, stage), split, rows)
    return drawn


_DRAWS: dict[tuple[str, str, str], RuledSplit] = {}


async def round_test_parts(tournament_id: str, round_number: int, vectors: dict[str, list[float]], db) -> dict | None:
    """hotkey -> its test_parts (split_parts plus the split's records_hash) for a round whose stage has a ruled share;
    None for any other round. Information only: an error is the caller's to log (the round is not held on it)."""
    import validator.db.sql.side_tournament as side_sql

    stage = stages.stage_of_round(round_number)
    if ruled_share(stage) <= 0:
        return None
    split = stages.spec(stage).split
    cache_key = (tournament_id, stage.value, split)
    if cache_key not in _DRAWS:
        drawn = await split_draw(tournament_id, stage, split, db)
        if drawn is None:
            return None
        while len(_DRAWS) >= 8:
            _DRAWS.pop(next(iter(_DRAWS)))
        _DRAWS[cache_key] = drawn
    drawn = _DRAWS[cache_key]
    plan = [qid for shard in await side_sql.get_side_eval_sets(tournament_id, round_number, db) for qid in shard["question_ids"]]
    extra = {"records_hash": drawn.records_hash, "split": split}
    return {hotkey: {**split_parts(plan, vector, drawn.ruled_ids, drawn.tail_ids), **extra} for hotkey, vector in vectors.items()}


async def logged_round_test_parts(tournament_id: str, round_number: int, vectors: dict[str, list[float]], db) -> dict | None:
    """round_test_parts, or None when they cannot be read (logged: information only, the round never waits on them)."""
    try:
        return await round_test_parts(tournament_id, round_number, vectors, db)
    except Exception as e:  # noqa: BLE001 - information only
        logger.error(f"Side round {round_number} of {tournament_id}: no ruled / plain parts stored: {type(e).__name__}: {e}")
        return None
