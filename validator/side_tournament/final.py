"""Boss, final and verdict of the affine answers side tournament (plan steps 16 and 18).

run_final_step advances the final one step per call from what the database holds, and returns True once the verdict is
recorded (a later call returns True at once, so the driver may call it every loop):

1. the boss is entered: the reigning text champion's GRPO training script (get_base_contestant, hotkey
   EMISSION_BURN_HOTKEY), run on the plain train file with no answers file, under the finalists' rules (D4 default);
2. the final task is created (rounds.create_side_round_task, round 4): SIDE_FINAL_HOURS on 8xH100 (gpu_requirements) for the
   boss and every finalist. A finalist starts from its round 3 output, the boss from the original base model;
3. once every player's training has settled, each trained model is evaluated on the final's 2,000 questions
   (sharded_eval, one model per call), keeping the same questions, decoding and eval-set fingerprint for all of them;
4. every finalist is paired against the boss with advance.final_beats_boss (99% lower bound of finalist - boss above 0);
5. the finalists that beat the boss, best lower bound first, go through the benchmark gates, one per call
   (ops.tools.benchmarks.gates.run_benchmark_gates, imported when needed);
6. the verdict: the best finalist that beat the boss and passed every gate wins; otherwise the boss holds. It is stored with
   a payout row for the winner (no transfer, no weights change; D7 default). The text lists lower bounds and gates only.

A step that cannot complete (a failed eval or benchmark run, a boss that did not train) is logged and left for the next call.
"""

from uuid import UUID

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
from core.constants.credentials import RAYONLABS_HF_USERNAME
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.app.config import Config
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.side_tournament import evals
from validator.side_tournament import rounds
from validator.side_tournament import sharded_eval
from validator.side_tournament.advance import final_beats_boss
from validator.side_tournament.evals import SIDE_FINAL_ROUND_NUMBER
from validator.side_tournament.evals import SideEvalError
from validator.tournament.gpu_requirements import SIDE_FINAL_HOURS
from validator.tournament.models import TrainingStatus
from validator.tournament.models import generate_round_id
from validator.tournament.participants import get_base_contestant


logger = get_logger(__name__)

BOSS_HOTKEY = EMISSION_BURN_HOTKEY
PRIZE = 1.0  # D7 default (fixed prize, no emission share), waits on WanderingWeights; placeholder amount
GATE_FIELDS = ("lower_bound", "margin", "passed")


def _repo(expected_repo_name: str) -> str:
    return f"{RAYONLABS_HF_USERNAME}/{expected_repo_name}"


def _gate_view(gates: dict | None) -> dict:
    """The gates as stored and published: per benchmark the lower bound, the margin and the pass flag only."""
    return {name: {key: row[key] for key in GATE_FIELDS if key in row} for name, row in (gates or {}).items()}


def verdict_text(tournament_id: str, winner: str | None, candidates: list[dict], absent: dict[str, str]) -> str:
    """The public verdict: lower bounds and gates, never a point estimate."""
    lines = [f"Final of {tournament_id}: the 2,000-question set, paired against the boss at 99%."]
    lines.append(f"Winner: {winner}." if winner else "The boss holds.")
    for candidate in candidates:
        beat = "beats the boss" if candidate["beats_boss"] else "does not beat the boss"
        lines.append(f"- {candidate['hotkey']}: lower bound vs boss {candidate['lower_bound']:+.4f}, {beat}")
        passed = candidate["gates_passed"]
        if passed is not None:
            lines.append(f"  gates: {'all passed' if passed else 'failed'}")
            for name, row in sorted((candidate["gates"] or {}).items()):
                lines.append(
                    f"  {name}: lower bound {row.get('lower_bound')}, margin {row.get('margin')}, "
                    f"{'pass' if row.get('passed') else 'fail'}"
                )
    for hotkey, reason in sorted(absent.items()):
        lines.append(f"- {hotkey}: not compared ({reason})")
    return "\n".join(lines)


async def _ensure_boss_participant(tournament_id: str, config: Config) -> None:
    db = config.psql_db
    if await tournament_sql.get_tournament_participant(tournament_id, BOSS_HOTKEY, db) is not None:
        return
    boss = await get_base_contestant(db, TournamentType.TEXT, config)
    if boss is None or not boss.training_repo:
        raise RuntimeError(f"No text champion script to run as the boss of {tournament_id}")
    await tournament_sql.add_tournament_participants([boss.model_copy(update={"tournament_id": tournament_id})], db)
    logger.info(f"Side final {tournament_id}: boss runs {boss.training_repo}")


async def _final_task_id(tournament_id: str, config: Config) -> str | None:
    tasks = await tournament_sql.get_tournament_tasks(generate_round_id(tournament_id, SIDE_FINAL_ROUND_NUMBER), config.psql_db)
    return str(tasks[0].task_id) if tasks else None


async def _evaluate_one(tournament_id: str, task_id: str, trained: list[str], config: Config) -> bool:
    """Evaluate the first trained model with no stored final eval; True when every trained model has one."""
    db = config.psql_db
    done = {row["hotkey"] for row in await side_sql.get_side_evals(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)}
    todo = [hotkey for hotkey in trained if hotkey not in done]
    if not todo:
        return True
    task = await task_sql.get_task(UUID(task_id), db)
    records = await sharded_eval.fetch_test_records(task.test_data)
    ids = [sharded_eval.record_question_id(record) for record in records]
    final_ids = {row["question_id"] for row in await side_sql.get_side_pool(tournament_id, db, split="final")}
    if None in ids or set(ids) != final_ids or len(set(ids)) != len(ids):
        raise SideEvalError(f"The final task's test file is not the {len(final_ids)} questions of the pool's final split")
    expected = evals.split_into_shards(ids)
    stored = [list(row["question_ids"]) for row in await side_sql.get_side_eval_sets(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)]
    if stored != expected:
        if done:
            raise SideEvalError("The final's eval plan changed after models were evaluated on it")
        plan = await sharded_eval.plan_sharded_eval(tournament_id, SIDE_FINAL_ROUND_NUMBER, ids, db, task_id=task_id)
    else:
        plan = expected
    hotkey = todo[0]
    repo = _repo(await task_sql.get_expected_repo_name(UUID(task_id), hotkey, db))
    # One ledger per model keeps the finished shards of its eval, so a retry of this step reruns only the missing ones.
    ledger = sharded_eval.ShardLedger(tournament_id, SIDE_FINAL_ROUND_NUMBER, hotkey, db)
    combined = await sharded_eval.run_sharded_grpo_eval(task, repo, plan, records, seed_key=tournament_id, ledger=ledger)
    await sharded_eval.store_sharded_eval(tournament_id, SIDE_FINAL_ROUND_NUMBER, hotkey, combined, db)
    logger.info(f"Side final {tournament_id}: evaluated {hotkey[:8]} ({len(todo) - 1} left)")
    return len(todo) == 1


async def _run_gates(challenger_repo: str, boss_repo: str, config: Config) -> tuple[bool, dict]:
    from ops.tools.benchmarks.gates import run_benchmark_gates

    results = await run_benchmark_gates(challenger_repo, boss_repo, config)
    return bool(results.passed), _gate_view(results.per_benchmark)


async def _conclude(tournament_id: str, winner: str | None, absent: dict[str, str], config: Config) -> bool:
    db = config.psql_db
    text = verdict_text(tournament_id, winner, await side_sql.get_side_final_candidates(tournament_id, db), absent)
    await side_sql.record_side_final_verdict(tournament_id, winner, text, PRIZE, db)
    logger.info(f"Side final {tournament_id}: {text}")
    return True


async def run_final_step(tournament_id: str, finalists: list[str], config: Config) -> bool:
    """Advance the final by one step; True once the verdict is recorded. Idempotent: every step reads the database first."""
    db = config.psql_db
    if await side_sql.get_side_final_verdict(tournament_id, db) is not None:
        return True
    finalists = [hotkey for hotkey in dict.fromkeys(finalists) if hotkey != BOSS_HOTKEY]
    if not finalists:
        raise ValueError(f"{tournament_id} has no finalist")

    await _ensure_boss_participant(tournament_id, config)
    task_id = await _final_task_id(tournament_id, config)
    if task_id is None:
        try:
            await rounds.create_side_round_task(
                tournament_id,
                SIDE_FINAL_ROUND_NUMBER,
                [*finalists, BOSS_HOTKEY],
                config,
                hours=SIDE_FINAL_HOURS,
                fresh_start_hotkeys=frozenset({BOSS_HOTKEY}),
            )
        except rounds.SideRoundError as error:
            logger.error(f"Side final {tournament_id}: cannot create the final task: {error}")
        return False

    assigned = {node.hotkey for node in await task_sql.get_nodes_assigned_to_task(task_id, db)}
    statuses = await tournament_sql.get_training_status_for_task(task_id, db)
    absent = {hotkey: "not on the final task" for hotkey in finalists if hotkey not in assigned}
    players = [hotkey for hotkey in [BOSS_HOTKEY, *finalists] if hotkey in assigned]
    unsettled = [h for h in players if statuses.get(h) not in (TrainingStatus.SUCCESS.value, TrainingStatus.FAILURE.value)]
    if unsettled:
        return False
    trained = [h for h in players if statuses[h] == TrainingStatus.SUCCESS.value]
    absent.update({h: "its final training failed" for h in players if h not in trained and h != BOSS_HOTKEY})
    if BOSS_HOTKEY not in trained:
        logger.error(f"Side final {tournament_id}: the boss did not train (not assigned or failed); needs an operator")
        return False

    candidates = await side_sql.get_side_final_candidates(tournament_id, db)
    if not candidates:
        try:
            if not await _evaluate_one(tournament_id, task_id, trained, config):
                return False
        except SideEvalError as error:
            logger.error(f"Side final {tournament_id}: final eval failed, will retry: {error}")
            return False
        vectors = await evals.get_round_vectors(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)
        rows = []
        for hotkey in trained:
            if hotkey == BOSS_HOTKEY:
                continue
            verdict = final_beats_boss(vectors[hotkey], vectors[BOSS_HOTKEY])
            repo = _repo(await task_sql.get_expected_repo_name(UUID(task_id), hotkey, db))
            rows.append(dict(hotkey=hotkey, repo=repo, lower_bound=verdict.lower_bound, beats_boss=verdict.passed))
        await side_sql.insert_side_final_candidates(tournament_id, rows, db)
        candidates = await side_sql.get_side_final_candidates(tournament_id, db)

    # Best lower bound first; the first that passed its gates wins, and each failure is final.
    contenders = [c for c in candidates if c["beats_boss"] and c["gates_passed"] is not False]
    for index, candidate in enumerate(contenders):
        if candidate["gates_passed"] is True:
            return await _conclude(tournament_id, candidate["hotkey"], absent, config)
        boss_repo = _repo(await task_sql.get_expected_repo_name(UUID(task_id), BOSS_HOTKEY, db))
        try:
            passed, gates = await _run_gates(candidate["repo"], boss_repo, config)
        except Exception as error:  # a benchmark run that cannot finish is retried, never a verdict
            logger.error(f"Side final {tournament_id}: gates of {candidate['hotkey'][:8]} failed to run, will retry: {error}")
            return False
        await side_sql.update_side_final_gates(tournament_id, candidate["hotkey"], passed, gates, db)
        if passed:
            return await _conclude(tournament_id, candidate["hotkey"], absent, config)
        return False if index + 1 < len(contenders) else await _conclude(tournament_id, None, absent, config)
    return await _conclude(tournament_id, None, absent, config)
