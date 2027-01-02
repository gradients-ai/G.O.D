"""Round and final evals of the Cascade tournament: per-question vectors keyed by question id, shards, and the
public aggregates.

Scores here are accuracies, higher is better: 1 - the GRPO absolute evaluator's per-prompt loss (grpo_scoring: the loss is
1 - the prompt's mean sample score over GRPO_EVAL_SAMPLES_PER_PROMPT samples, D9). A round's cut and
ranking read each vector's mean (round_cut, advance.rank); the crown pairs a finalist's and the boss's vectors question
by question.

Eval sets (side_eval_sets). A round's set is its task's test file, one shard: prep records its question ids in file
order (preparation: record_side_round_eval_set), the order the evaluator returns the vector in. The final's 2,000
questions are planned as N shards of at most MAX_SHARD_QUESTIONS (split_into_shards) and each shard is its own eval job
(sharded_eval). question_set_sha256 (stored as test_set_sha256) hashes the whole plan: every shard's ids, in order.

Rules, all enforced before any vector is used:
- every planned question appears exactly once in a model's combined vector; a missing or failed shard fails the model's
  combine (no partial scores), and a model's shards are stored in one transaction;
- every shard of one model's eval carries the same run fingerprint (model, revision, decoding, set hash);
- every model's vector on a shard carries the same GRPO eval-set fingerprint (reward functions, decoding, system prompt,
  chat template, rows: model independent), so all models were scored the same way on the same questions;
- vectors are aligned by question id, in plan order, whatever order a model's rows were stored in.

Only aggregates are public (public_round_scores: mean and n per miner); the per-question vectors stay in side_evals.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from uuid import UUID

from pydantic import BaseModel

import validator.db.sql.side_tournament as side_sql
from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.db.sql.submissions_and_scoring import get_per_example_losses_for_task
from validator.db.sql.tasks import get_nodes_assigned_to_task
from validator.evaluation.errors import RepoEvaluationFailed
from validator.side_tournament.stages import SIDE_FINAL_ROUND_NUMBER  # noqa: F401 - re-exported, the one definition


logger = get_logger(__name__)

MAX_SHARD_QUESTIONS = 500


class SideEvalError(RuntimeError):
    """The stored evals of a round cannot be used as they are."""


class ShardCombineError(SideEvalError):
    """A model's shards do not combine into one vector over the planned questions: nothing of it is used."""


def question_set_sha256(shards: list[list[str]]) -> str:
    """sha256 of an eval set's plan: every shard's question ids, in shard and file order."""
    return hashlib.sha256(json.dumps(shards, separators=(",", ":")).encode()).hexdigest()


def _check_unique(question_ids: list[str], what: str) -> None:
    if len(set(question_ids)) != len(question_ids):
        raise SideEvalError(f"{what} holds a question twice")


def split_into_shards(question_ids: list[str], max_per_shard: int = MAX_SHARD_QUESTIONS) -> list[list[str]]:
    """The fewest contiguous shards of at most max_per_shard questions, sizes differing by at most one, in order."""
    if max_per_shard < 1:
        raise ValueError(f"max_per_shard must be at least 1, got {max_per_shard}")
    if not question_ids:
        raise SideEvalError("No questions to shard")
    _check_unique(question_ids, "The eval set")
    n_shards = math.ceil(len(question_ids) / max_per_shard)
    base, extra = divmod(len(question_ids), n_shards)
    shards, start = [], 0
    for index in range(n_shards):
        size = base + (1 if index < extra else 0)
        shards.append(list(question_ids[start : start + size]))
        start += size
    return shards


class EvalFingerprint(BaseModel):
    """What one model's sharded eval must share across its shards."""

    repo: str
    revision: str
    decoding: str  # canonical JSON of the generation settings the evaluator reports (grpo_scoring.canonical_settings_json)
    test_set_sha256: str

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class ShardResult(BaseModel):
    shard: int
    question_ids: list[str]
    scores: list[float]  # accuracies, one per question id
    eval_set_fingerprint: str | None
    test_set_sha256: str
    run_fingerprint: str | None  # EvalFingerprint.digest(); None only for an unsharded vector read from a task eval


class CombinedEval(BaseModel):
    question_ids: list[str]  # plan order
    scores: list[float]
    run_fingerprint: str | None
    shards: list[ShardResult]

    @property
    def mean(self) -> float:
        return sum(self.scores) / len(self.scores)


def accuracies_from_losses(losses: list[float]) -> list[float]:
    """1 - each per-prompt loss. A non-finite or out-of-range entry is an error: an absolute GRPO vector has none."""
    scores = []
    for index, loss in enumerate(losses):
        if not math.isfinite(loss) or not 0.0 <= loss <= 1.0:
            raise SideEvalError(f"Per-prompt loss {index} is {loss!r}, not in [0, 1]")
        scores.append(1.0 - loss)
    return scores


def combine_shards(plan: list[list[str]], results: Mapping[int, ShardResult | BaseException | None]) -> CombinedEval:
    """One model's vector over the whole plan, in plan order, or ShardCombineError. results maps shard index to that
    shard's result, or to the exception / None of a shard that failed or never ran."""
    if not plan or any(not shard for shard in plan):
        raise ShardCombineError("The eval plan has no shards or an empty shard")
    _check_unique([qid for shard in plan for qid in shard], "The eval plan")
    expected_hash = question_set_sha256(plan)
    unknown = sorted(set(results) - set(range(len(plan))))
    if unknown:
        raise ShardCombineError(f"Results for shards {unknown}, which the plan of {len(plan)} shards does not have")

    # A failed shard is the error's cause (raise ... from), so a caller can tell the repo's own failure
    # (RepoEvaluationFailed) from ours; when shards failed for both kinds of reason, the cause is one that is not the repo's.
    failed = [(index, result) for index, result in sorted(results.items()) if isinstance(result, BaseException)]
    if failed:
        index, error = next(((i, e) for i, e in failed if not isinstance(e, RepoEvaluationFailed)), failed[0])
        raise ShardCombineError(f"Shard {index} of {len(plan)} failed: {error}") from error

    shard_results: list[ShardResult] = []
    for index, planned in enumerate(plan):
        result = results.get(index)
        if result is None:
            raise ShardCombineError(f"Shard {index} of {len(plan)} has no result")
        if result.shard != index:
            raise ShardCombineError(f"Shard {index}'s result is labelled shard {result.shard}")
        if len(result.scores) != len(result.question_ids):
            raise ShardCombineError(f"Shard {index}: {len(result.scores)} scores for {len(result.question_ids)} questions")
        if len(set(result.question_ids)) != len(result.question_ids):
            raise ShardCombineError(f"Shard {index} scored a question twice")
        if set(result.question_ids) != set(planned):
            missing = len(set(planned) - set(result.question_ids))
            stray = len(set(result.question_ids) - set(planned))
            raise ShardCombineError(f"Shard {index}: {missing} planned questions missing, {stray} not in the shard")
        if any(not math.isfinite(score) for score in result.scores):
            raise ShardCombineError(f"Shard {index} has a non-finite score")
        if result.test_set_sha256 != expected_hash:
            raise ShardCombineError(f"Shard {index} was run for another eval set ({result.test_set_sha256[:12]})")
        shard_results.append(result)

    run_fingerprints = {result.run_fingerprint for result in shard_results}
    if len(run_fingerprints) != 1:
        raise ShardCombineError(f"The shards ran with {len(run_fingerprints)} different run fingerprints")
    run_fingerprint = run_fingerprints.pop()
    if run_fingerprint is None and len(plan) > 1:
        raise ShardCombineError("A sharded eval's shards carry no run fingerprint")

    question_ids: list[str] = []
    scores: list[float] = []
    for planned, result in zip(plan, shard_results):
        by_id = dict(zip(result.question_ids, result.scores))
        question_ids.extend(planned)
        scores.extend(by_id[qid] for qid in planned)
    return CombinedEval(question_ids=question_ids, scores=scores, run_fingerprint=run_fingerprint, shards=shard_results)


def align_by_question_id(per_model: Mapping[str, tuple[list[str], list[float]]], order: list[str]) -> dict[str, list[float]]:
    """{key: scores in `order`} from each model's (question ids, scores), in whatever order they were stored. Every model
    must hold exactly the questions of `order`, each once."""
    _check_unique(order, "The question order")
    expected = set(order)
    aligned: dict[str, list[float]] = {}
    for key, (question_ids, scores) in per_model.items():
        if len(question_ids) != len(scores):
            raise SideEvalError(f"{key}: {len(scores)} scores for {len(question_ids)} questions")
        if len(set(question_ids)) != len(question_ids):
            raise SideEvalError(f"{key} holds a question twice")
        if set(question_ids) != expected:
            raise SideEvalError(
                f"{key}: {len(expected - set(question_ids))} questions missing, {len(set(question_ids) - expected)} extra"
            )
        by_id = dict(zip(question_ids, scores))
        aligned[key] = [by_id[qid] for qid in order]
    return aligned


class PublicMinerScore(BaseModel):
    """What is published per miner: the mean accuracy and the number of questions, never a per-question result."""

    hotkey: str
    mean: float
    n: int


def public_aggregates(vectors: Mapping[str, list[float]]) -> list[PublicMinerScore]:
    """Mean and n per miner, best first (ties by hotkey)."""
    rows = [
        PublicMinerScore(hotkey=hotkey, mean=sum(vector) / len(vector) if vector else 0.0, n=len(vector))
        for hotkey, vector in vectors.items()
    ]
    return sorted(rows, key=lambda row: (-row.mean, row.hotkey))


class RoundEvals(BaseModel):
    question_ids: list[str]
    vectors: dict[str, list[float]]
    # Players on the round task with no stored vector (their evaluation failed or has not run): not in vectors.
    missing: list[str]


def _plan(eval_sets: list[dict]) -> tuple[list[list[str]], str]:
    if not eval_sets:
        raise SideEvalError("The round has no eval set recorded")
    if [row["shard"] for row in eval_sets] != list(range(len(eval_sets))):
        raise SideEvalError(f"The eval set's shards are {[row['shard'] for row in eval_sets]}, not 0..{len(eval_sets) - 1}")
    plan = [list(row["question_ids"]) for row in eval_sets]
    hashes = {row["test_set_sha256"] for row in eval_sets}
    if hashes != {question_set_sha256(plan)}:
        raise SideEvalError("The eval set's stored hash does not match its question ids")
    return plan, question_set_sha256(plan)


async def collect_round_evals(tournament_id: str, round_number: int, psql_db: PSQLDB) -> RoundEvals:
    """Copy every player's per-question vector of a scored round task into side_evals, keyed by question id, and return
    the aligned vectors. Call once the round task is scored (its task_nodes carry the vectors). The round's eval set is
    the one shard prep recorded for the task; every vector must have one entry per question and the same eval-set
    fingerprint, else SideEvalError and nothing is stored."""
    eval_sets = await side_sql.get_side_eval_sets(tournament_id, round_number, psql_db)
    plan, set_hash = _plan(eval_sets)
    if len(plan) != 1 or eval_sets[0]["task_id"] is None:
        raise SideEvalError(f"Round {round_number} of {tournament_id} is not one task's test set; use the sharded eval")
    task_id = eval_sets[0]["task_id"]
    question_ids = plan[0]

    stored = await get_per_example_losses_for_task(task_id if isinstance(task_id, UUID) else UUID(str(task_id)), psql_db)
    fingerprints = {losses.fingerprint for losses in stored.values()}
    if None in fingerprints or len(fingerprints) > 1:
        raise SideEvalError(f"Round {round_number} task {task_id}: {len(fingerprints)} eval-set fingerprints, expected one")
    rows, per_model = [], {}
    for hotkey, losses in stored.items():
        if len(losses.losses) != len(question_ids):
            raise SideEvalError(f"{hotkey}: {len(losses.losses)} per-prompt losses for {len(question_ids)} test questions")
        scores = accuracies_from_losses(losses.losses)
        per_model[hotkey] = (question_ids, scores)
        rows.append(
            dict(
                tournament_id=tournament_id,
                round_number=round_number,
                hotkey=hotkey,
                shard=0,
                score=sum(scores) / len(scores),
                example_scores=scores,
                question_ids=question_ids,
                eval_set_fingerprint=losses.fingerprint,
                test_set_sha256=set_hash,
                run_fingerprint=None,
            )
        )
    await side_sql.insert_side_evals(rows, psql_db)

    players = [node.hotkey for node in await get_nodes_assigned_to_task(str(task_id), psql_db)]
    missing = sorted(hotkey for hotkey in players if hotkey not in stored)
    if missing:
        logger.warning(f"Side round {round_number} of {tournament_id}: no vector for {[h[:8] for h in missing]}")
    return RoundEvals(question_ids=question_ids, vectors=align_by_question_id(per_model, question_ids), missing=missing)


def combine_stored_evals(plan: list[list[str]], rows: list[dict]) -> tuple[list[str], dict[str, list[float]]]:
    """(question ids in plan order, {hotkey: aligned vector}) from a round's side_evals rows. Every hotkey's shards must
    combine (combine_shards), and every hotkey's vector on a shard must carry the same eval-set fingerprint."""
    by_hotkey: dict[str, dict[int, ShardResult]] = {}
    for row in rows:
        if row.get("question_ids") is None:
            raise SideEvalError(f"{row['hotkey']} shard {row['shard']}: stored without its question ids")
        by_hotkey.setdefault(row["hotkey"], {})[row["shard"]] = ShardResult(
            shard=row["shard"],
            question_ids=list(row["question_ids"]),
            scores=list(row["example_scores"]),
            eval_set_fingerprint=row.get("eval_set_fingerprint"),
            test_set_sha256=row.get("test_set_sha256") or "",
            run_fingerprint=row.get("run_fingerprint"),
        )
    for index in range(len(plan)):
        fingerprints = {shards[index].eval_set_fingerprint for shards in by_hotkey.values() if index in shards}
        if None in fingerprints or len(fingerprints) > 1:
            raise SideEvalError(f"Shard {index}: {len(fingerprints)} eval-set fingerprints across miners, expected one")
    order = [qid for shard in plan for qid in shard]
    per_model = {}
    for hotkey, shards in by_hotkey.items():
        try:
            combined = combine_shards(plan, shards)
        except ShardCombineError as error:
            raise ShardCombineError(f"{hotkey}: {error}") from error
        per_model[hotkey] = (combined.question_ids, combined.scores)
    return order, align_by_question_id(per_model, order)


async def get_round_vectors(tournament_id: str, round_number: int, psql_db: PSQLDB) -> dict[str, list[float]]:
    """{hotkey: per-question accuracy vector} of a round (or the final, SIDE_FINAL_ROUND_NUMBER), every vector over the
    same question ids in the same order: the test means round_cut ranks on."""
    plan, _ = _plan(await side_sql.get_side_eval_sets(tournament_id, round_number, psql_db))
    _, vectors = combine_stored_evals(plan, await side_sql.get_side_evals(tournament_id, round_number, psql_db))
    return vectors


async def public_round_scores(tournament_id: str, round_number: int, psql_db: PSQLDB) -> list[PublicMinerScore]:
    """The public view of a round: mean and n per miner only, on the round's own test split (the score terms and the
    combined score are stored apart, round_terms)."""
    return public_aggregates(await get_round_vectors(tournament_id, round_number, psql_db))
