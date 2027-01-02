"""Final (the code round), crown and verdict of the Cascade tournament (plan steps 16 and 18, decisions D4, D6 and D7, the
crown and the round shape of 2027-01-01).

run_final_step(tournament_id, finalists, config, start_model_repo) takes round 2's advancers (stages.FINAL_FIELD, 3, best
first; the cascade in stages.py: R1 IF, R2 maths, the final code). start_model_repo is the relay's start model (round 2's
published winner, or its start carried forward). It advances the final one step per call from what the database holds,
and returns True once the verdict is recorded (a later call returns True at once, so the driver may call it every loop):

1. the boss plays no round and does not train (WanderingWeights, 2027-01-01): it is the previous champion's final model
   (boss_reference_repo) and its stored benchmark scores;
2. the final task is created (rounds.create_side_round_task, round 4, the code stage) for the finalists: SIDE_FINAL_HOURS
   on 2 x H100 each, all at once (gpu_requirements), from start_model_repo, each with its code answers file;
3. once its training has settled, every finalist that trained is evaluated on the code pool's final split (sharded_eval),
   all at once; a finalist whose eval fails FINAL_EVAL_ATTEMPTS times is out, as a failed training is (every one failing
   parks the final for an operator);
4. the finalists' score terms (round_terms.run_terms_step on StageSpec.score_terms: the held-out IF and held-out maths
   accuracies, the 3 finalists in parallel, each term a challenger-only gates.run_round_gates). A failure on our side
   never counts against a finalist: it is retried, then parked, and the final is not ranked until every finalist has its
   terms or an operator drops it (final_operator terms-drop); only a failure the evaluator charges to the model counts 0
   (round_terms). The round score is the code test mean plus each weight times its accuracy
   (score_terms.py); the best by round score is the challenger (ties by hotkey), the second the runner-up. No regression
   check runs;
5. the challenger's held-out uplift over the final's start model (week 2+, for the crown hold: gates.run_round_gates with
   the start model as the reference on the two held-out terms; challenger_mean - boss_mean per benchmark), then
   the crown (week 2+): gates.run_round_gates on gates.boss_benchmarks (the seven: IFEval, maths,
   BeyondAIME, LCB, MMLU-Pro, TB2 and IFBench) against the boss reference model
   (boss_reference_repo: the champion's final model of the tournament it won). The boss's vector on each benchmark is its
   first stored measurement (gates: reused from any tournament on the same fixed set), so only the challenger is evaluated
   (and the boss where it has no valid stored vector: it is measured again on this final).
   gates.crown_rule decides: the main tournaments' crown rule (validator/tournament/crown.py), each benchmark an absolutely
   scored paired head-to-head (per item the mean over its samples), over all seven. From week 2 the uplift run and the crown
   run in park mode (gates module docstring): a benchmark without a result, on either side, is retried, the operators
   are alerted and it is parked; no verdict is recorded until every result exists or an operator retries, concludes or
   fails the final (final_operator). A missing result never decides the crown. A crown
   won with a jump over the boss's stored scores that the final's held-out gates (our own test splits) do not show
   (crown_mismatch, thresholds CROWN_MISMATCH_* in ops/tools/benchmarks/constants.py) is HELD for human review: the
   candidate's gates get crown_hold (status pending, the reason), no verdict is recorded and an operator is told, until
   `python -m ops.tools.side_tournament.crown_hold award|deny` decides (the driver keeps calling this step, past its
   budget too: driver.final_stage_hours is an alert only);
6. week 1 (no champion) and a week whose champion has no final model: no crown. The challenger's crown benchmark vectors
   are evaluated alone (run_round_gates with no boss, fail closed: a benchmark that cannot be measured is only recorded,
   and measured for the boss on its first defence; TB2 is skipped, its set being the tournament's own) and stored, so
   they are the boss's stored scores once it holds. Week 1 with no finalist trained: no winner, no payout, no champion;
7. the verdict, with the champion it leaves (the next edition's boss) and two payout rows (D7, place_payouts: the main
   tournaments' rule, 2nd place plus a bonus per crown benchmark the challenger won against the boss's stored scores, see
   place_payouts). Week 1: the challenger wins and becomes the champion, the runner-up is 2nd. Week 2+: a challenger that
   took the crown wins and becomes the champion; otherwise the boss holds and its owner
   stays champion. The text lists per-benchmark outcomes and differences, never a model's own score.

A step that cannot complete (a failed eval or benchmark run) is logged and left for the next call. Nothing here stops a
benchmark for time: the final's budget (driver.final_stage_hours) is an alert, and the final keeps running past it. An
operator may retry its parked benchmarks (retry_final_benchmarks), conclude it from what it holds
(conclude_final_by_operator) or fail it (fail_final_by_operator), through ops/tools/side_tournament/final_operator.py, only
while no benchmark run of it is live (live_benchmark_runs: a Runpod shard eval still running, or a live Cascade pod on
Lium); all three refuse otherwise. The final eval, the gate evals and the Lium runs are background runs
(benchmark_jobs): a step never waits on one.
"""

import json
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from uuid import UUID

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
import validator.evaluation.constants as vcst
from core.constants.credentials import RAYONLABS_HF_USERNAME
from core.logging import get_logger
from ops.tools.benchmarks import constants as bcst
from validator.app.config import Config
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.constants import EMISSION_CASCADE_SHARE
from validator.scoring.constants import TOURNAMENT_SECOND_PLACE_MAX_SHARE
from validator.side_tournament import advance
from validator.side_tournament import benchmark_jobs
from validator.side_tournament import evals
from validator.side_tournament import gates
from validator.side_tournament import round_cut
from validator.side_tournament import round_terms
from validator.side_tournament import rounds
from validator.side_tournament import sharded_eval
from validator.side_tournament import stage_rules
from validator.side_tournament import stages
from validator.side_tournament.evals import SIDE_FINAL_ROUND_NUMBER
from validator.side_tournament.evals import SideEvalError
from validator.tournament.gpu_requirements import SIDE_FINAL_HOURS
from validator.tournament.models import HeadToHeadOutcome
from validator.tournament.models import TrainingStatus
from validator.tournament.models import generate_round_id


logger = get_logger(__name__)

BOSS_HOTKEY = EMISSION_BURN_HOTKEY

# D7 (WanderingWeights 2026-12-26) and the emission split of 2027-01-01: a fixed emission to 1st and 2nd. SIDE_PRIZE_SHARE is
# the share of miner emissions the side tournament pays, the Cascade pool (EMISSION_CASCADE_SHARE, 22.5%). The places split it
# 95/5 like the other tournaments' base shares. Each payout row records its place share times SIDE_PRIZE_SHARE; weight
# setting pays the latest completed Cascade tournament's rows from the Cascade pool
# (validator.scoring.tournaments.get_cascade_tournament_weights_from_data) once the Cascade split is on, and burns the pool
# when there is no verdict.
SIDE_PRIZE_SHARE = EMISSION_CASCADE_SHARE
SIDE_PLACE_SHARES = (0.95, 0.05)  # 1st, 2nd: the base shares
# Decision 2027-01-01 (WanderingWeights): the main tournaments' rule (docs/miner.md, "Split over the paid places"): 2nd place
# adds SIDE_SECOND_PLACE_WIN_BONUS for each head-to-head the overall challenger won against the boss, out of 1st's share.
# The boss plays no round, so the only head-to-heads are the crown's: one per crown benchmark (gates.crown_record, outcome
# "win"), the challenger against the boss's stored scores. Only the overall challenger earns it, and only when the boss
# holds. Capped as in the main tournaments (TOURNAMENT_SECOND_PLACE_MAX_SHARE, 25%: 4 wins).
SIDE_SECOND_PLACE_WIN_BONUS = 0.05
SIDE_SECOND_PLACE_MAX_SHARE = TOURNAMENT_SECOND_PLACE_MAX_SHARE


CROWN_HOLD_PENDING, CROWN_HOLD_AWARDED, CROWN_HOLD_DENIED = "pending", "awarded", "denied"
_CROWN_HOLD_ALERTED: set[str] = set()  # process-local: a restart alerts again


def crown_mismatch(crown: dict, uplifts: dict[str, float] | None) -> dict | None:
    """Why a won crown is held for human review, or None: the finalist's crown benchmark improvements over the boss's
    stored scores jump (mean >= CROWN_MISMATCH_MEAN_JUMP, or one >= CROWN_MISMATCH_SPIKE_JUMP) but the final's held-out
    sets (uplifts: heldout:* name -> the finalist's accuracy minus the start model's, see _heldout_uplifts) show no matching
    jump (below CROWN_MISMATCH_HELDOUT_SHARE of the mean jump, or below CROWN_MISMATCH_SPIKE_HELDOUT_MIN for a spike; no
    held-out measurement counts as none)."""
    improvements = {
        name: float(row["improvement"])
        for name, row in ((crown or {}).get("benchmarks") or {}).items()
        if row.get("improvement") is not None
    }
    if not improvements:
        return None
    mean_jump = sum(improvements.values()) / len(improvements)
    top = max(improvements, key=improvements.get)
    needed = []
    if mean_jump >= bcst.CROWN_MISMATCH_MEAN_JUMP:
        needed.append(bcst.CROWN_MISMATCH_HELDOUT_SHARE * mean_jump)
    if improvements[top] >= bcst.CROWN_MISMATCH_SPIKE_JUMP:
        needed.append(bcst.CROWN_MISMATCH_SPIKE_HELDOUT_MIN)
    if not needed:
        return None
    heldout = [float(value) for name, value in (uplifts or {}).items() if name.startswith(gates.HELDOUT_PREFIX)]
    heldout_jump = sum(heldout) / len(heldout) if heldout else None
    if heldout_jump is not None and heldout_jump >= max(needed):
        return None
    shown = "no held-out measurement" if heldout_jump is None else f"held-out {heldout_jump * 100:+.2f} points"
    return {
        "reason": (
            f"crown benchmarks {mean_jump * 100:+.2f} points on average over the boss ({top} {improvements[top] * 100:+.2f}), "
            f"{shown} (needs {max(needed) * 100:+.2f})"
        ),
        "crown_mean_jump": mean_jump,
        "crown_max_jump": improvements[top],
        "crown_max_benchmark": top,
        "heldout_jump": heldout_jump,
        "heldout_needed": max(needed),
    }


def gates_view(candidate: dict) -> dict:
    """A final candidate's stored gates as a dict (update_side_final_gates writes JSON text to a JSONB column)."""
    value = candidate.get("gates") or {}
    if isinstance(value, str):
        value = json.loads(value)
    return value if isinstance(value, dict) else {}


async def crown_hold_status(tournament_id: str, db) -> str | None:
    """The status of the final's crown hold (pending, awarded, denied), None when the crown was not held."""
    for row in await side_sql.get_side_final_candidates(tournament_id, db):
        hold = gates_view(row).get("crown_hold")
        if hold:
            return hold.get("status")
    return None


def resolve_crown_hold(view: dict, award: bool, note: str = "") -> tuple[bool, dict]:
    """An operator's decision on a pending crown hold: (gates_passed, gates view). award: the crown stands (the reason the
    crown rule gave); deny: the boss holds. ValueError unless the hold is pending."""
    hold = dict(view.get("crown_hold") or {})
    if hold.get("status") != CROWN_HOLD_PENDING:
        raise ValueError(f"no pending crown hold (status {hold.get('status')})")
    hold.update(status=CROWN_HOLD_AWARDED if award else CROWN_HOLD_DENIED, note=note)
    if award:
        reason = f"{hold.get('crown_reason') or 'crown'} (held for review, awarded)"
    else:
        reason = f"crown withheld after human review: {hold.get('reason')}"
    return award, {**view, "passed": award, "reason": reason, "crown_hold": hold}


async def _alert_crown_hold(tournament_id: str, hotkey: str, hold: dict, config: Config) -> None:
    message = (
        f"Side final {tournament_id}: the crown of {hotkey} is HELD for human review ({hold.get('reason')}). Decide with "
        f"python -m ops.tools.side_tournament.crown_hold award|deny {tournament_id} {hotkey}"
    )
    logger.warning(message)
    if tournament_id in _CROWN_HOLD_ALERTED or not getattr(config, "discord_url", None):
        return
    _CROWN_HOLD_ALERTED.add(tournament_id)
    from validator.tournament.notifications import send_to_discord

    try:
        await send_to_discord(config.discord_url, message)
    except Exception as e:  # noqa: BLE001 - the log line is the record
        logger.error(f"Failed to send the crown hold alert: {e}")


def _repo(expected_repo_name: str) -> str:
    return f"{RAYONLABS_HF_USERNAME}/{expected_repo_name}"


def second_place_share(boss_wins: int) -> float:
    """2nd place's share of the side prize: the base plus the bonus per crown benchmark won against the boss, capped."""
    return min(SIDE_PLACE_SHARES[1] + SIDE_SECOND_PLACE_WIN_BONUS * max(0, int(boss_wins)), SIDE_SECOND_PLACE_MAX_SHARE)


def place_payouts(
    challenger: str,
    runner_up: str | None,
    week_one: bool,
    challenger_won: bool,
    boss_owner: str | None,
    challenger_boss_wins: int = 0,
) -> list[tuple[int, str, float]]:
    """The payout rows (place, hotkey, share of miner emissions).

    Week 1 (no champion): 1st the challenger (the code round's best finalist), 2nd the runner-up (the second best) at the
    base share. Week 2+, the challenger takes the crown: 1st the challenger, 2nd the old boss's owner at the base share
    (bot default of 2027-01-01, as in the main tournaments where the old boss holds 2nd). Week 2+, the boss holds: 1st the
    boss's owner, 2nd the challenger at the base share plus SIDE_SECOND_PLACE_WIN_BONUS per crown benchmark it won against
    the boss's stored scores (challenger_boss_wins, crown_wins), out of 1st's share. Only the overall challenger earns the
    bonus; when it is 1st the bonus would come out of its own share, so there is none. An unfilled place is not paid; 1st
    is paid what 2nd leaves."""
    if week_one:
        places = [(challenger, None), (runner_up, SIDE_PLACE_SHARES[1])]
    elif challenger_won:
        places = [(challenger, None), (boss_owner, SIDE_PLACE_SHARES[1])]
    else:
        places = [(boss_owner, None), (challenger, second_place_share(challenger_boss_wins))]
    second = places[1][1]
    shares = [1.0 - second, second]
    return [
        (place, hotkey, SIDE_PRIZE_SHARE * share)
        for place, ((hotkey, _), share) in enumerate(zip(places, shares), start=1)
        if hotkey is not None
    ]


def crown_wins(gate_view: dict | str | None) -> dict[str, bool]:
    """crown benchmark -> whether the challenger won it against the boss's stored scores (gates.crown_record outcome
    "win"), from its stored gate view. Empty when no crown ran (week 1 or no boss model)."""
    if isinstance(gate_view, str):  # update_side_final_gates passes json.dumps(...) to a JSONB column with a JSON codec
        gate_view = json.loads(gate_view)
    crown = (gate_view or {}).get("crown") or {}
    return {name: row.get("outcome") == HeadToHeadOutcome.WIN.value for name, row in (crown.get("benchmarks") or {}).items()}


def verdict_text(
    tournament_id: str,
    winner: str | None,
    week_one: bool,
    candidates: list[dict],
    absent: dict[str, str],
    payouts: list[tuple[int, str, float]],
    head_to_heads: dict[str, bool] | None = None,
) -> str:
    """The public verdict: per crown benchmark its outcome and the challenger's difference from the boss, never a model's
    own score. head_to_heads: crown_wins of the challenger."""
    lines = [f"Final of {tournament_id}: the code round's challenger against the boss's stored benchmark scores (the crown)."]
    if week_one:
        lines.append(f"Week 1: no champion yet, no crown. Winner: {winner}.")
    else:
        lines.append(f"Winner: {winner}." if winner else "The boss holds.")
    for candidate in candidates:
        gates = candidate.get("gates") or {}
        if isinstance(gates, str):  # update_side_final_gates passes json.dumps(...) to a JSONB column with a JSON codec
            gates = json.loads(gates)
        if candidate["gates_passed"] is None:
            continue
        lines.append(f"- {candidate['hotkey']}: {'passed' if candidate['gates_passed'] else 'failed'} ({gates.get('reason')})")
        crown = gates.get("crown") or {}
        for name, row in (crown.get("benchmarks") or {}).items():
            improvement = row.get("improvement")
            measured = "" if improvement is None else f", {improvement * 100:+.2f} points vs the boss"
            lines.append(f"  {name}: {row.get('outcome')}{measured}")
        if gates.get("crown_hold"):
            hold = gates["crown_hold"]
            lines.append(f"  crown held for human review ({hold.get('status')}): {hold.get('reason')}")
        if gates.get("stored"):
            lines.append(f"  benchmark scores stored for the boss: {gates['stored'].get('reason')}")
    for hotkey, reason in sorted(absent.items()):
        lines.append(f"- {hotkey}: not compared ({reason})")
    if head_to_heads:
        won = sum(head_to_heads.values())
        lines.append(f"Crown benchmarks the challenger won against the boss: {won} of {len(head_to_heads)}")
    for place, hotkey, amount in payouts:
        lines.append(f"Place {place}: {hotkey}, {amount:.4f} of miner emissions (recorded, not paid yet)")
    return "\n".join(lines)


async def _final_task_id(tournament_id: str, config: Config) -> str | None:
    tasks = await tournament_sql.get_tournament_tasks(generate_round_id(tournament_id, SIDE_FINAL_ROUND_NUMBER), config.psql_db)
    return str(tasks[0].task_id) if tasks else None


# A finalist's final eval fails either through the finalist's own model (the evaluator reported an error for the repo:
# it does not load, its weights are not full or not finite, RepoEvaluationFailed) or through ours (no GPU offers or
# capacity, a pod or hub error, the code grader down, a bug: anything else). Each kind has its own attempt row, keyed
# (SIDE_FINAL_ROUND_NUMBER, label), with the gates' backoff, so a restart keeps the counts:
# - final_eval_label(hotkey), the finalist's own failures: after FINAL_EVAL_ATTEMPTS of them that finalist is out of the
#   final ("its final eval failed"), as a failed training is, the operators are told, and the other finalists are judged
#   without it. When every trained finalist is out this way the final is parked for an operator (final_operator retry resets
#   the counts, or fail).
# - final_eval_infra_label(hotkey), our failures: never count against the finalist. Retried for ever with the backoff
#   (doubling up to gates.GATE_RETRY_MAX_S); the operators are told from the FINAL_EVAL_ATTEMPTS-th on, once per try. The
#   final waits: no verdict is drawn on the other finalists while one's eval fails through us. When it keeps failing and
#   another finalist's eval finished on the same path, the alert says so: an operator may then drop that finalist
#   (drop_finalist_by_operator, final_operator drop): it is out as after its own failures, and the final goes on.
FINAL_EVAL_ATTEMPTS = bcst.GATE_EVAL_ATTEMPTS
FINAL_EVAL_LABEL_PREFIX = "final-eval:"
FINAL_EVAL_INFRA_LABEL_PREFIX = "final-eval-infra:"
OPERATOR_DROP_KEY = "operator_drop"  # in a final_eval_label attempt row: an operator took the finalist out
_FINAL_EVAL_PARK_ALERTED: set[str] = set()  # process-local: a restart alerts again


def final_eval_label(hotkey: str) -> str:
    return f"{FINAL_EVAL_LABEL_PREFIX}{hotkey}"


def final_eval_infra_label(hotkey: str) -> str:
    return f"{FINAL_EVAL_INFRA_LABEL_PREFIX}{hotkey}"


def is_finalist_fault(error: BaseException | str | None) -> bool:
    """True only when the evaluator judged the finalist's repo and reported it failing (gates.is_repo_fault); anything else
    is ours."""
    return gates.is_repo_fault(error)


async def _evaluate_finalists(
    tournament_id: str, task_id: str, trained: list[str], config: Config
) -> tuple[bool, dict[str, str]]:
    """Start or poll the final eval of every trained finalist without a stored one, all at once (one finalist never waits
    on another's). (done, failed): failed maps a finalist whose own eval failed FINAL_EVAL_ATTEMPTS times to why; done is
    True once every trained finalist is evaluated or failed. A failure that is not the finalist's is retried with backoff
    and alerted, never counted toward failed. SideEvalError when the final's test file or plan is wrong (the task's
    fault, not a finalist's: retried)."""
    db = config.psql_db
    done = {row["hotkey"] for row in await side_sql.get_side_evals(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)}
    attempts = await gates._attempts(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)
    now = gates._now()
    failed: dict[str, str] = {}
    due: list[str] = []
    for hotkey in trained:
        if hotkey in done:
            continue
        state = attempts.get((SIDE_FINAL_ROUND_NUMBER, final_eval_label(hotkey)))
        gate, _ = gates._attempt_gate(state, False, now, "the final eval")
        infra_state = attempts.get((SIDE_FINAL_ROUND_NUMBER, final_eval_infra_label(hotkey)))
        if gate == "closed":
            failed[hotkey] = f"its final eval failed {FINAL_EVAL_ATTEMPTS} times (last: {(state or {}).get('last_error')})"
        elif gate == "go" and gates._due(infra_state, now):
            due.append(hotkey)
    todo = [hotkey for hotkey in trained if hotkey not in done and hotkey not in failed]
    if not todo:
        return True, failed
    if not due:  # every remaining finalist is in its backoff
        return False, failed
    plan, records, task = await _final_plan(tournament_id, task_id, bool(done), db)
    for hotkey in due:
        polled = await _poll_final_eval(tournament_id, task_id, hotkey, task, plan, records, db)
        if polled.state == benchmark_jobs.FAILED and is_finalist_fault(polled.error):
            state = await gates.record_failure(
                tournament_id, SIDE_FINAL_ROUND_NUMBER, SIDE_FINAL_ROUND_NUMBER, final_eval_label(hotkey), polled.error,
                config, False, f"the final eval of {hotkey[:8]}", attempts,
            )  # fmt: skip
            if int(state.get("failures") or 0) >= FINAL_EVAL_ATTEMPTS:
                failed[hotkey] = f"its final eval failed {FINAL_EVAL_ATTEMPTS} times (last: {state.get('last_error')})"
                await gates.alert_operators(
                    config,
                    f"Side final {tournament_id}: finalist {hotkey} is OUT of the final: its model failed its final eval "
                    f"{FINAL_EVAL_ATTEMPTS} times, each reported by the evaluator as the repo's own failure (last: "
                    f"{state.get('last_error')}). The other finalists are judged without it. To evaluate it again: python -m "
                    f"ops.tools.side_tournament.final_operator retry {tournament_id} --final-evals",
                )
        elif polled.state == benchmark_jobs.FAILED:
            state = await gates.record_failure(
                tournament_id, SIDE_FINAL_ROUND_NUMBER, SIDE_FINAL_ROUND_NUMBER, final_eval_infra_label(hotkey),
                polled.error, config, False, f"the final eval of {hotkey[:8]} (not the finalist's fault)", attempts,
            )  # fmt: skip
            failures = int(state.get("failures") or 0)
            if failures >= FINAL_EVAL_ATTEMPTS:
                others = sorted(h[:8] for h in done if h != hotkey)
                same_path = (
                    f" The final evals of {', '.join(others)} finished on the same path, so the fault may be this model's "
                    f"after all: to go on without it, python -m ops.tools.side_tournament.final_operator drop "
                    f"{tournament_id} --hotkey {hotkey} --reason TEXT."
                    if others
                    else ""
                )
                await gates.alert_operators(
                    config,
                    f"Side final {tournament_id}: the final eval of {hotkey} failed {failures} times through no fault of "
                    f"the finalist (last: {state.get('last_error')}). It is not counted against the finalist; the final "
                    f"waits and retries it (next in {gates.retry_delay_s(failures) / 60:.0f} min).{same_path} Operators: "
                    f"python -m ops.tools.side_tournament.final_operator show|retry|drop|fail {tournament_id}",
                )
        elif polled.state == benchmark_jobs.DONE:
            done.add(hotkey)
            logger.info(f"Side final {tournament_id}: evaluated {hotkey[:8]}")
    return all(hotkey in done or hotkey in failed for hotkey in trained), failed


async def _alert_final_evals_parked(tournament_id: str, failed: dict[str, str], config: Config) -> None:
    """Every trained finalist's final eval failed FINAL_EVAL_ATTEMPTS times: likely ours, not theirs, so no verdict is drawn
    from it. The operators are told once (per process); final_operator retry or fail decides."""
    if tournament_id in _FINAL_EVAL_PARK_ALERTED:
        return
    _FINAL_EVAL_PARK_ALERTED.add(tournament_id)
    reasons = "; ".join(f"{hotkey[:8]}: {reason}" for hotkey, reason in sorted(failed.items()))
    await gates.alert_operators(
        config,
        f"Side final {tournament_id}: the final is PARKED: every trained finalist's final eval failed ({reasons}). "
        f"Operators: python -m ops.tools.side_tournament.final_operator show|retry|fail {tournament_id}",
    )


async def _final_plan(tournament_id: str, task_id: str, any_done: bool, db):
    """(plan, records, task) of the final eval: the final task's test file, checked to be the pool's final split."""
    task = await task_sql.get_task(UUID(task_id), db)
    records = await sharded_eval.fetch_test_records(task.test_data)
    ids = [sharded_eval.record_question_id(record, SIDE_FINAL_ROUND_NUMBER) for record in records]
    final_ids = {
        row["question_id"]
        for row in await side_sql.get_side_pool(
            tournament_id, db, split="final", stage=stages.stage_of_round(SIDE_FINAL_ROUND_NUMBER).value
        )
    }
    if None in ids or set(ids) != final_ids or len(set(ids)) != len(ids):
        raise SideEvalError(f"The final task's test file is not the {len(final_ids)} questions of the pool's final split")
    expected = evals.split_into_shards(ids)
    stored = [list(row["question_ids"]) for row in await side_sql.get_side_eval_sets(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)]
    if stored != expected:
        if any_done:
            raise SideEvalError("The final's eval plan changed after models were evaluated on it")
        plan = await sharded_eval.plan_sharded_eval(tournament_id, SIDE_FINAL_ROUND_NUMBER, ids, db, task_id=task_id)
    else:
        plan = expected
    return plan, records, task


async def _poll_final_eval(tournament_id: str, task_id: str, hotkey: str, task, plan, records, db):
    """Start or poll one finalist's final eval, a background run (benchmark_jobs): the step never waits on it."""
    repo = _repo(await task_sql.get_expected_repo_name(UUID(task_id), hotkey, db))

    async def run() -> None:
        # One ledger per model keeps the finished shards of its eval, so a retry reruns only the missing ones.
        ledger = sharded_eval.ShardLedger(tournament_id, SIDE_FINAL_ROUND_NUMBER, hotkey, db)
        combined = await sharded_eval.run_sharded_grpo_eval(
            task, repo, plan, records, seed_key=tournament_id, ledger=ledger, eval_key=SIDE_FINAL_ROUND_NUMBER
        )
        await sharded_eval.store_sharded_eval(tournament_id, SIDE_FINAL_ROUND_NUMBER, hotkey, combined, db)

    return await benchmark_jobs.poll(f"final-eval:{tournament_id}:{hotkey}", run)


async def boss_reference_repo(previous: dict | None, config: Config) -> str | None:
    """The boss model of the crown: the champion's final model in the tournament it won (its side_final_candidates repo
    there, the model whose benchmark scores were stored when it took the crown), so its stored first scores are reused every
    week it holds. None in week 1, or when that tournament has no candidate row for it (its final training failed)."""
    if previous is None:
        return None
    rows = await side_sql.get_side_final_candidates(previous["champion_tournament_id"], config.psql_db)
    row = next((r for r in rows if r["hotkey"] == previous["champion_hotkey"] and r.get("repo")), None)
    return row["repo"] if row is not None else None


async def _heldout_uplifts(tournament_id: str, challenger_repo: str, start_repo: str, config: Config) -> dict[str, float] | None:
    """The challenger's uplift over the final's start model on each held-out term (gates.run_round_gates with the start model
    as the reference: challenger_mean - boss_mean per benchmark), for crown_mismatch. The finalist's vectors are already
    stored by its term evals; the start model's are evaluated once and reused. Park mode (a missing result is retried, then
    parked for an operator). None while the evals run or while parked."""
    names = tuple(term.benchmark for term in round_terms.round_terms(SIDE_FINAL_ROUND_NUMBER))
    run = await gates.run_round_gates(
        tournament_id, SIDE_FINAL_ROUND_NUMBER, start_repo, challenger_repo, config, benchmarks=names, park=True
    )
    if run is None:
        return None
    if run.failed is not None:  # park mode gives none; a measurement without a result decides nothing
        logger.error(f"Side final {tournament_id}: the held-out uplift has no result ({run.closed_reason()}): waiting")
        return None
    return {
        name: float(run.per_benchmark[name]["challenger_mean"]) - float(run.per_benchmark[name]["boss_mean"]) for name in names
    }


async def _benchmark_scores(
    tournament_id: str, challenger_repo: str, boss_repo: str | None, config: Config
) -> gates.GateRun | None:
    """One step of the crown benchmarks (gates.run_round_gates on gates.boss_benchmarks): the challenger against the boss
    reference, whose stored vectors are reused; boss_repo None: the challenger alone, its vectors stored for later weeks.
    None while the runs run. With a boss it is park mode: a benchmark without a result for either side is retried, then
    parked for an operator, never counted.

    bcst.CROWN_RUNNER "lium": first the challenger's vectors come from a rented Lium node (lium.crown_benchmarks_step,
    graded here and checked on a Runpod slice), and the boss's too when it has no stored vector on a crown benchmark from
    any tournament (its first measurement failed or never ran: it is measured again on this final, so a champion is never
    kept by a benchmark that broke on its model); run_round_gates then finds them stored. TB2 runs meanwhile (its own
    rentals). None while that runs, is parked (awaiting_benchmarks) or held. Week 1 (no boss): a parked or held crown run
    does not hold the final (nothing is decided on it): the stored record says so and the boss is measured on its first
    final."""
    from ops.tools.benchmarks import constants as bcst
    from validator.side_tournament import lium

    names = gates.boss_benchmarks(SIDE_FINAL_ROUND_NUMBER)
    park = boss_repo is not None
    if bcst.CROWN_RUNNER == "lium":
        original = gates.GATE_ORIGINAL_MODEL  # the tokenizer and chat template: never a miner-trained repo's
        done = await lium.crown_benchmarks_step(tournament_id, SIDE_FINAL_ROUND_NUMBER, challenger_repo, original, names, config)
        if boss_repo is not None:
            boss_done = await lium.crown_benchmarks_step(
                tournament_id, SIDE_FINAL_ROUND_NUMBER, boss_repo, original, names, config, other_tournaments=True
            )
            done = done and boss_done
        if not done:
            if boss_repo is None:
                state = await lium.crown_state(tournament_id, SIDE_FINAL_ROUND_NUMBER, challenger_repo, config.psql_db)
                if state in (lium.AWAITING_BENCHMARKS, lium.BENCHMARKS_HELD):
                    why = f"the crown runner is {state}: the boss is measured on its first final"
                    run = gates.GateRun(round_number=SIDE_FINAL_ROUND_NUMBER, benchmarks=list(names))
                    return gates._closed(run, names[0], why)
            elif gates.TB2_BENCHMARK in names:  # TB2 on its own rentals while the crown runner runs
                await gates.run_round_gates(
                    tournament_id,
                    SIDE_FINAL_ROUND_NUMBER,
                    boss_repo,
                    challenger_repo,
                    config,
                    benchmarks=(gates.TB2_BENCHMARK,),
                    park=True,
                )
            return None
    return await gates.run_round_gates(
        tournament_id, SIDE_FINAL_ROUND_NUMBER, boss_repo, challenger_repo, config, benchmarks=names, park=park
    )


async def _run_gates(
    tournament_id: str, challenger_repo: str, start_repo: str | None, boss_repo: str | None, config: Config
) -> tuple[bool, dict] | None:
    """The challenger's checks, one step per call; None while a pass's evals still run.

    boss_repo set: the crown against the boss reference (gates.crown_rule) is the result; start_repo set (week 2+): first
    the challenger's held-out uplift over the start model (_heldout_uplifts), which crown_mismatch reads. boss_repo None
    (no boss model: week 1, or a champion without a final model): the challenger's crown benchmark vectors are evaluated and
    stored, and the result is a pass whatever that run shows (a benchmark that fails closed there is only recorded). The
    view holds "heldout_uplifts", "crown" and "stored" (each None when not run), never a model's own score. No regression
    check runs: the held-out terms are part of the round score (round_terms)."""
    uplifts = None
    if start_repo is not None and boss_repo is not None:
        uplifts = await _heldout_uplifts(tournament_id, challenger_repo, start_repo, config)
        if uplifts is None:
            return None
    run = await _benchmark_scores(tournament_id, challenger_repo, boss_repo, config)
    if run is None:
        return None
    if boss_repo is None:
        skipped = sorted(name for name, row in run.per_benchmark.items() if row.get("skipped"))
        reason = run.closed_reason() or "every crown benchmark stored" + (f" ({', '.join(skipped)} skipped)" if skipped else "")
        stored = {"benchmarks": run.benchmarks, "reason": reason}
        reason = "no boss model: the challenger takes the title, its benchmark scores are stored as the boss's"
        return True, {"passed": True, "reason": reason, "heldout_uplifts": uplifts, "crown": None, "stored": stored}
    verdict, results, missing = gates.crown_rule(run)
    if run.failed is not None or missing:  # park mode gives none; a crown benchmark without a result decides nothing
        logger.error(f"Side final {tournament_id}: crown benchmarks without a result ({run.closed_reason() or missing}): waiting")
        return None
    crown = gates.crown_record(verdict, results, missing)
    passed = verdict.crowned and run.failed is None
    reason = f"crown: {run.closed_reason() or verdict.reason}"
    view = {"passed": passed, "reason": reason, "heldout_uplifts": uplifts, "crown": crown, "stored": None}
    hold = crown_mismatch(crown, uplifts) if passed else None
    if hold is not None:  # not awarded until a person looks: stored as not passed, with the hold pending
        hold.update(status=CROWN_HOLD_PENDING, crown_reason=reason)
        return False, {**view, "passed": False, "reason": f"crown held for human review: {hold['reason']}", "crown_hold": hold}
    return passed, view


async def _conclude(
    tournament_id: str,
    challenger: str,
    runner_up: str | None,
    previous: dict | None,
    won: bool,
    absent: dict[str, str],
    config: Config,
) -> bool:
    db = config.psql_db
    week_one = previous is None
    if week_one or won:
        winner, champion, champion_tid = challenger, challenger, tournament_id
    else:
        winner, champion, champion_tid = None, previous["champion_hotkey"], previous["champion_tournament_id"]
    candidates = await side_sql.get_side_final_candidates(tournament_id, db)
    row = next((c for c in candidates if c["hotkey"] == challenger), None)
    head_to_heads = {} if week_one or row is None else crown_wins(row.get("gates"))
    payouts = place_payouts(
        challenger,
        runner_up,
        week_one,
        won,
        None if week_one else previous["champion_hotkey"],
        challenger_boss_wins=sum(head_to_heads.values()),
    )
    text = verdict_text(tournament_id, winner, week_one, candidates, absent, payouts, head_to_heads)
    await side_sql.record_side_final_verdict(tournament_id, winner, text, payouts, champion, champion_tid, week_one, db)
    logger.info(f"Side final {tournament_id}: {text}")
    return True


async def _rank_finalists(tournament_id: str, hotkeys: list[str], raw: dict[str, list[float]], db) -> list[str]:
    """The finalists best first by round score (the code test mean plus the stored term total), ties by the code test
    mean, then the draw seeded by the code pool's seed (advance.rank)."""
    totals = await round_terms.term_totals(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)
    test_means = {h: _mean(raw.get(h) or []) for h in hotkeys}
    scores = {h: test_means[h] + totals.get(h, 0.0) for h in hotkeys}
    return advance.rank(scores, test_means, await round_cut.tie_seed(tournament_id, stages.Stage.CODE, db))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


async def run_final_step(
    tournament_id: str,
    finalists: list[str],
    config: Config,
    start_model_repo: str | None = None,
    answers_urls: dict[str, str] | None = None,
) -> bool:
    """Advance the final by one step; True once the verdict is recorded. Idempotent: every step reads the database first.
    finalists: round 2's advancers, best first (at most stages.FINAL_FIELD are played); each trains the code round from
    start_model_repo (None: the task's own model); the boss does not train. answers_urls: hotkey -> its cleaned code-stage
    answers file, set on the final task when it is created. The challenger is the finalist that trained with the best
    round score (the final split's mean plus the score terms), the runner-up the second (a finalist whose training failed
    ranks after one that trained)."""
    db = config.psql_db
    if await side_sql.get_side_final_verdict(tournament_id, db) is not None:
        return True
    placed = [hotkey for hotkey in dict.fromkeys(finalists) if hotkey != BOSS_HOTKEY][: stages.FINAL_FIELD]
    if not placed:
        raise ValueError(f"{tournament_id} has no finalist")
    previous = await side_sql.get_previous_side_champion(tournament_id, db)
    week_one = previous is None

    task_id = await _final_task_id(tournament_id, config)
    if task_id is None:
        try:
            await rounds.create_side_round_task(
                tournament_id,
                SIDE_FINAL_ROUND_NUMBER,
                placed,
                config,
                start_model_repo=start_model_repo,
                hours=SIDE_FINAL_HOURS,
                answers_urls={h: url for h, url in (answers_urls or {}).items() if h in placed},
            )
        except rounds.SideRoundError as error:
            logger.error(f"Side final {tournament_id}: cannot create the final task: {error}")
        return False

    assigned = {node.hotkey for node in await task_sql.get_nodes_assigned_to_task(task_id, db)}
    statuses = await tournament_sql.get_training_status_for_task(task_id, db)
    done = (TrainingStatus.SUCCESS.value, TrainingStatus.FAILURE.value)
    if any(hotkey in assigned and statuses.get(hotkey) not in done for hotkey in placed):
        return False
    trained = [h for h in placed if h in assigned and statuses.get(h) == TrainingStatus.SUCCESS.value]
    absent = {
        h: "not on the final task" if h not in assigned else "its final training failed" for h in placed if h not in trained
    }
    if not trained:
        if week_one:  # no finalist has a model: no winner and no payout (the pool burns), still no champion
            text = f"Side final {tournament_id}: week 1 and no finalist trained: no winner, no payout, no champion."
            text += "".join(f"\n- {hotkey}: not compared ({reason})" for hotkey, reason in sorted(absent.items()))
            await side_sql.record_side_final_verdict(tournament_id, None, text, [], None, None, True, db)
            logger.warning(text)
            return True
        return await _conclude(tournament_id, placed[0], placed[1] if len(placed) > 1 else None, previous, False, absent, config)

    candidates = await side_sql.get_side_final_candidates(tournament_id, db)
    missing = [h for h in trained if not any(c["hotkey"] == h for c in candidates)]
    if missing:
        try:
            evaluated_all, failed = await _evaluate_finalists(tournament_id, task_id, trained, config)
        except SideEvalError as error:
            logger.error(f"Side final {tournament_id}: final eval failed, will retry: {error}")
            return False
        if not evaluated_all:
            return False
        if failed and all(h in failed for h in trained):
            await _alert_final_evals_parked(tournament_id, failed, config)
            return False
        new = [h for h in missing if h not in failed]
        if new:
            rows = [dict(hotkey=h, repo=_repo(await task_sql.get_expected_repo_name(UUID(task_id), h, db))) for h in new]
            await side_sql.insert_side_final_candidates(tournament_id, rows, db)
            candidates = await side_sql.get_side_final_candidates(tournament_id, db)
        absent.update(failed)
        trained = [h for h in trained if h not in failed]

    raw = await evals.get_round_vectors(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)
    repos = {h: _repo(await task_sql.get_expected_repo_name(UUID(task_id), h, db)) for h in trained}
    vectors = {h: raw[h] for h in trained if raw.get(h)}
    parts = await stage_rules.logged_round_test_parts(tournament_id, SIDE_FINAL_ROUND_NUMBER, vectors, db)
    if not await round_terms.run_terms_step(
        tournament_id,
        SIDE_FINAL_ROUND_NUMBER,
        repos,
        {h: _mean(raw.get(h) or []) for h in trained},
        config,
        week_one=week_one,
        test_parts=parts,
    ):
        return False  # the finalists' held-out term evals run at once (or are held: never ranked on a missing term)
    dropped = await round_terms.dropped_players(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)
    if dropped:
        absent.update({h: f"dropped by an operator: {why}" for h, why in dropped.items() if h in trained})
        trained = [h for h in trained if h not in dropped]
        if not trained:
            logger.error(f"Side final {tournament_id}: every evaluated finalist was dropped: nothing to rank (use fail)")
            return False
    ranked = await _rank_finalists(tournament_id, trained, raw, db)
    ranked += [h for h in placed if h not in trained]
    challenger, runner_up = ranked[0], (ranked[1] if len(ranked) > 1 else None)

    candidate = next(c for c in candidates if c["hotkey"] == challenger)
    if candidate["gates_passed"] is None:
        try:
            reference = await boss_reference_repo(previous, config)
            start_repo = None
            if not week_one:  # week 1: the challenger takes the title, no crown, no uplift run
                start_repo = start_model_repo or (await task_sql.get_task(UUID(task_id), db)).model_id
            outcome = await _run_gates(tournament_id, candidate["repo"], start_repo, reference, config)
        except Exception as error:  # a benchmark run that cannot finish is retried, never a verdict
            logger.error(f"Side final {tournament_id}: gates of {challenger[:8]} failed to run, will retry: {error}")
            return False
        if outcome is None:  # the gate evals are still running
            return False
        passed, gate_view = outcome
        await side_sql.update_side_final_gates(tournament_id, challenger, passed, gate_view, db)
        candidate = {**candidate, "gates_passed": passed, "gates": gate_view}
    hold = gates_view(candidate).get("crown_hold") or {}
    if hold.get("status") == CROWN_HOLD_PENDING:  # no verdict until an operator decides (resolve_crown_hold)
        await _alert_crown_hold(tournament_id, challenger, hold, config)
        return False
    return await _conclude(tournament_id, challenger, runner_up, previous, bool(candidate["gates_passed"]), absent, config)


# --- The operator path (ops/tools/side_tournament/final_operator.py), only while no benchmark run is live ---------------


class FinalOperatorError(RuntimeError):
    """The operator's command cannot apply to this final (the message says why and what to run instead)."""


async def live_benchmark_runs(tournament_id: str, db) -> list[str]:
    """The final's benchmark runs that are live now, one line each: the tournament's Runpod shard evals still running
    (side_eval_shards, any round: the final eval, the term evals, the crown's Runpod slice) and every live Cascade
    pod on Lium (crown benchmarks, TB2; lium.live_cascade_pods: one Cascade tournament rents at a time). The round 1
    winner's rule-cost audit shards are left out: information only, nothing waits on them. Raises when Lium
    cannot be asked: that is never taken as "none"."""
    from validator.side_tournament import lium

    rule_cost_key = gates.gate_key(round_terms.RULE_COST_ROUND, round_terms.RULE_COST_BENCHMARK)
    runs = [
        f"Runpod shard eval: round {row['round_number']}, {row['hotkey']}, shard {row['shard']} "
        f"(deployment {row.get('deployment_id') or 'starting'})"
        for row in await side_sql.get_running_side_eval_shards(tournament_id, db)
        if row["round_number"] != rule_cost_key  # the rule-cost audit decides nothing: it never holds the operator
    ]
    runs += [f"Lium pod {pod.id} ({pod.pod_name}, {pod.status})" for pod in await lium.live_cascade_pods()]
    return runs


async def shard_rows(tournament_id: str, db, listing=None) -> list[dict]:
    """The tournament's running shard rows (side_eval_shards), each with stale: True when no live deployment backs it, so
    no job can finish it (final_operator release-shards may drop it). Stale: its deployment id is not in a fresh listing
    of its provider (Runpod or Basilica) and the row was not updated for EVAL_GHOST_GRACE_SECONDS (the id is stamped
    before the deployment is created, and a job between attempts still carries its last id for a while), or it has no
    deployment id and was not updated for EVAL_ORPHAN_GRACE_SECONDS (a launch that died before its deployment was
    stamped). A row on a provider that could not be listed is never stale.
    listing: reconcile.list_live_eval_deployments() (tests pass their own)."""
    from validator.evaluation import reconcile
    from validator.evaluation.runpod import is_runpod_deployment_id

    rows = await side_sql.get_running_side_eval_shards(tournament_id, db)
    if not rows:
        return []
    listing = listing if listing is not None else await reconcile.list_live_eval_deployments()
    live = {deployment.name for deployment in listing.live}
    now = datetime.now(timezone.utc)
    grace = timedelta(seconds=vcst.EVAL_ORPHAN_GRACE_SECONDS)
    ghost_grace = timedelta(seconds=vcst.EVAL_GHOST_GRACE_SECONDS)
    out = []
    for row in rows:
        deployment_id = row.get("deployment_id")
        updated = row.get("updated_at")
        if deployment_id:
            listed = listing.runpod_available if is_runpod_deployment_id(deployment_id) else listing.basilica_available
            stale = listed and deployment_id not in live and updated is not None and now - updated >= ghost_grace
        else:
            stale = updated is not None and now - updated >= grace
        out.append({**row, "stale": bool(stale)})
    return out


async def release_stale_shard_rows(tournament_id: str, db, listing=None) -> list[dict]:
    """Drop the tournament's stale running shard rows (shard_rows: no live deployment backs them): their GPU
    reservation stops counting against the eval cap, and the final's next step runs the shard again. A row with a live
    deployment is never touched: delete the deployment first if it is stuck. Returns the rows dropped."""
    dropped = []
    for row in await shard_rows(tournament_id, db, listing):
        if row["stale"] and await side_sql.drop_stale_side_eval_shard(
            tournament_id, row["round_number"], row["hotkey"], row["shard"], row.get("deployment_id"), db
        ):
            dropped.append(row)
    if dropped:
        logger.warning(f"Side final {tournament_id}: {len(dropped)} stale running shard rows dropped by an operator")
    return dropped


async def final_state(tournament_id: str, finalists: list[str], db) -> dict:
    """What the final holds now, for the operator: the verdict, the candidates (gates passed, a crown hold), the
    evaluated finalists by round score and the live benchmark runs. Never a model's own score beyond the finalists' order."""
    verdict = await side_sql.get_side_final_verdict(tournament_id, db)
    candidates = await side_sql.get_side_final_candidates(tournament_id, db)
    vectors = await evals.get_round_vectors(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)
    terms = await round_terms.terms_state(tournament_id, SIDE_FINAL_ROUND_NUMBER, [h for h in finalists if vectors.get(h)], db)
    evaluated = await _rank_finalists(
        tournament_id, [h for h in finalists if vectors.get(h) and h not in terms["dropped"]], vectors, db
    )
    return {
        "verdict": None if verdict is None else verdict.get("verdict_text"),
        "finalists": finalists,
        "evaluated": evaluated,
        "terms": terms,
        "candidates": [
            {"hotkey": c["hotkey"], "gates_passed": c.get("gates_passed"), "crown_hold": gates_view(c).get("crown_hold")}
            for c in candidates
        ],
        "live_benchmark_runs": await live_benchmark_runs(tournament_id, db),
        "benchmark_attempts": [
            {"round": row["round_number"], "key": row["key"], "label": row["label"], **(row["details"] or {})}
            for row in await side_sql.get_side_gate_attempts(tournament_id, db)
            if (row["details"] or {}).get("failures") or (row["details"] or {}).get("parked")
        ],
        "benchmark_status": [
            {
                "benchmark": row["benchmark"],
                "label": row["hotkey"],
                **{k: v for k, v in (row.get("details") or {}).items() if k in _SHOWN},
            }
            for name in (CROWN_STATUS_BENCHMARK, gates.TB2_VERIFY_BENCHMARK)
            for row in await side_sql.get_side_benchmarks(tournament_id, db, benchmark=name, round_number=SIDE_FINAL_ROUND_NUMBER)
        ],
    }


CROWN_STATUS_BENCHMARK = "crown_runner"  # lium.CROWN_STATUS_BENCHMARK (lium imports this package's gates)
_SHOWN = ("status", "reason", "lium_failures", "finish_failures", "last_error", "next_retry_at", "results_path")


async def _refuse_while_live(tournament_id: str, db) -> None:
    live = await live_benchmark_runs(tournament_id, db)
    if live:
        raise FinalOperatorError(
            "a benchmark run of the final is live (it is never stopped before it is done; wait for it): "
            + "; ".join(live)
            + ". A running shard row whose deployment is gone: final_operator shards / release-shards."
        )


async def conclude_final_by_operator(tournament_id: str, finalists: list[str], config: Config) -> str:
    """Record the verdict from what the final holds now, for a final past its budget. The challenger is the evaluated
    finalist with the best round score; it takes the crown only if its checks passed (week 2+: gates_passed True; a crown
    never decided is not won, the boss holds); week 1 it wins. FinalOperatorError when no finalist was evaluated (use
    fail), a crown hold is still pending (decide it with crown_hold first), an evaluated finalist's score terms are not
    stored yet (still running, retrying or parked: the ranking would be on a missing term; wait, terms-retry, or drop the
    finalist with terms-drop) or a benchmark run is live (live_benchmark_runs). Returns the verdict text."""
    db = config.psql_db
    if await side_sql.get_side_final_verdict(tournament_id, db) is not None:
        raise FinalOperatorError("a verdict is already recorded")
    await _refuse_while_live(tournament_id, db)
    placed = [h for h in dict.fromkeys(finalists) if h != BOSS_HOTKEY][: stages.FINAL_FIELD]
    state = await final_state(tournament_id, placed, db)
    if any((c["crown_hold"] or {}).get("status") == CROWN_HOLD_PENDING for c in state["candidates"]):
        raise FinalOperatorError("a crown hold is pending: decide it with ops.tools.side_tournament.crown_hold first")
    evaluated = [h for h in state["evaluated"] if any(c["hotkey"] == h for c in state["candidates"])]
    missing = [h for h in state["terms"]["missing"] if h in evaluated]
    if missing:
        raise FinalOperatorError(
            f"the score terms of {', '.join(missing)} are not stored yet (running, retrying or parked), so the finalists "
            "cannot be ranked: wait, measure again with final_operator terms-retry, or take a finalist out with terms-drop"
        )
    if not evaluated:
        raise FinalOperatorError("no finalist was evaluated on the final split: nothing to conclude from, use fail")
    previous = await side_sql.get_previous_side_champion(tournament_id, db)
    challenger = evaluated[0]
    runner_up = next((h for h in evaluated[1:] + placed if h != challenger), None)
    candidate = next(c for c in state["candidates"] if c["hotkey"] == challenger)
    won = candidate["gates_passed"] is True
    absent = {h: "not evaluated when an operator concluded the final" for h in placed if h not in evaluated}
    absent.update({h: f"dropped by an operator: {why}" for h, why in state["terms"]["dropped"].items()})
    await _conclude(tournament_id, challenger, runner_up, previous, won, absent, config)
    verdict = await side_sql.get_side_final_verdict(tournament_id, db)
    return (verdict or {}).get("verdict_text") or ""


async def drop_finalist_by_operator(tournament_id: str, finalists: list[str], hotkey: str, reason: str, config: Config) -> str:
    """Take one finalist out of the final (review M2, f040663b): its final eval keeps failing in a way the evaluator does
    not charge to the model, so the final would wait for ever. The finalist's own eval attempt row (final_eval_label) is
    set to FINAL_EVAL_ATTEMPTS failures with the operator's reason, so the final treats it as out, as after its own
    failures, writes the others' candidate rows and goes on (and conclude works). A later retry keeps the drop unless
    --final-evals is given. FinalOperatorError with a verdict recorded, a benchmark run live, a hotkey that is not a
    finalist, or one already evaluated. Returns what was done."""
    db = config.psql_db
    if await side_sql.get_side_final_verdict(tournament_id, db) is not None:
        raise FinalOperatorError("a verdict is already recorded")
    await _refuse_while_live(tournament_id, db)
    placed = [h for h in dict.fromkeys(finalists) if h != BOSS_HOTKEY][: stages.FINAL_FIELD]
    if hotkey not in placed:
        raise FinalOperatorError(f"{hotkey} is not a finalist of {tournament_id} (finalists: {', '.join(placed) or 'none'})")
    if any(row["hotkey"] == hotkey for row in await side_sql.get_side_evals(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)):
        raise FinalOperatorError(f"{hotkey} is already evaluated on the final split: nothing to drop")
    state = {
        "failures": FINAL_EVAL_ATTEMPTS,
        "last_error": f"dropped by an operator: {reason}"[:500],
        "last_failure_at": gates._now().isoformat(),
        OPERATOR_DROP_KEY: True,
    }
    label = final_eval_label(hotkey)
    await side_sql.set_side_gate_attempt(tournament_id, SIDE_FINAL_ROUND_NUMBER, SIDE_FINAL_ROUND_NUMBER, label, state, db)
    text = f"Side final {tournament_id}: finalist {hotkey} dropped by an operator ({reason}); the final goes on without it."
    logger.warning(text)
    return text


def _term_players_round(round_number: int) -> int:
    if round_number not in stages.CASCADE_ROUND_NUMBERS or not round_terms.round_terms(round_number):
        raise FinalOperatorError(f"round {round_number} has no score terms")
    return round_number


async def _term_players(tournament_id: str, round_number: int, db) -> list[str]:
    """The round's players with a test vector (those whose terms the round needs)."""
    return sorted(h for h in await evals.get_round_vectors(tournament_id, round_number, db) if h != BOSS_HOTKEY)


async def _refuse_once_decided(tournament_id: str, round_number: int, db) -> None:
    if round_number == SIDE_FINAL_ROUND_NUMBER:
        if await side_sql.get_side_final_verdict(tournament_id, db) is not None:
            raise FinalOperatorError("a verdict is already recorded")
    else:
        result = await side_sql.get_side_round_result(tournament_id, round_number, db)
        if result is not None and result.get("published_at"):
            raise FinalOperatorError(f"round {round_number} is already published")


async def terms_state_for_operator(tournament_id: str, round_number: int, db) -> dict:
    """final_operator terms-show: the round's players with stored, dropped and missing terms and the term attempt rows."""
    _term_players_round(round_number)
    return await round_terms.terms_state(tournament_id, round_number, await _term_players(tournament_id, round_number, db), db)


async def retry_terms_by_operator(tournament_id: str, round_number: int, config: Config, hotkey: str = "") -> str:
    """final_operator terms-retry: the round's held or parked term evals start again (round_terms.retry_terms); with hotkey,
    that player's stored score row is deleted so its terms are measured again. Refused once the round is published (the
    final: a verdict recorded) or while a benchmark run is live."""
    db = config.psql_db
    _term_players_round(round_number)
    await _refuse_once_decided(tournament_id, round_number, db)
    await _refuse_while_live(tournament_id, db)
    if hotkey and hotkey not in await _term_players(tournament_id, round_number, db):
        raise FinalOperatorError(f"{hotkey} has no test vector in round {round_number}: not a player of its terms")
    reset, deleted = await round_terms.retry_terms(tournament_id, round_number, db, hotkey=hotkey or None)
    text = f"Cascade {tournament_id} round {round_number}: {reset} term attempt rows reset"
    text += f", the score row of {hotkey} deleted ({deleted}): measured again" if hotkey else ""
    logger.warning(text)
    return text


async def drop_term_player_by_operator(
    tournament_id: str, round_number: int, hotkey: str, reason: str, config: Config, force: bool = False
) -> str:
    """final_operator terms-drop: take one player out of the round because its score terms cannot be measured on our side
    (round_terms.drop_player): it is out of the cut and the ranking (the final: of the ranking, as an absent finalist), and
    the round goes on. Refused once the round is published (the final: a verdict recorded), while a benchmark run is live,
    for a hotkey without a test vector in the round, or (unless force) for a player whose terms are stored: only a player
    still missing its terms (running, retrying or parked) is dropped, so a wrong hotkey cannot cut a measured player."""
    db = config.psql_db
    _term_players_round(round_number)
    await _refuse_once_decided(tournament_id, round_number, db)
    await _refuse_while_live(tournament_id, db)
    if hotkey not in await _term_players(tournament_id, round_number, db):  # a mistyped hotkey: never dropped, forced or not
        raise FinalOperatorError(
            f"{hotkey} has no test vector in round {round_number}: not an entrant of the round, not a player of its terms "
            "(a wrong hotkey? terms-show lists the players)"
        )
    stored = (await round_terms.get_term_rows(tournament_id, round_number, db)).get(hotkey)
    if stored is not None and not stored.get(round_terms.DROPPED_KEY) and not force:
        raise FinalOperatorError(
            f"{hotkey}'s terms are stored in round {round_number} (term total {stored.get('term_total')}): not held, so not "
            "dropped (--force to drop it anyway)"
        )
    await round_terms.drop_player(tournament_id, round_number, hotkey, reason, db)
    text = f"Cascade {tournament_id} round {round_number}: {hotkey} dropped by an operator ({reason}); the round goes on."
    logger.warning(text)
    return text


async def fail_final_by_operator(tournament_id: str, reason: str, config: Config) -> str:
    """Record a verdict with no winner and no payout rows, for a final that cannot finish: the Cascade pool burns for this
    edition, and the sitting champion (none in week 1) stays champion. FinalOperatorError while a benchmark run is live
    (live_benchmark_runs). Returns the verdict text."""
    db = config.psql_db
    if await side_sql.get_side_final_verdict(tournament_id, db) is not None:
        raise FinalOperatorError("a verdict is already recorded")
    await _refuse_while_live(tournament_id, db)
    previous = await side_sql.get_previous_side_champion(tournament_id, db)
    champion = None if previous is None else previous["champion_hotkey"]
    champion_tid = None if previous is None else previous["champion_tournament_id"]
    text = f"Side final {tournament_id}: failed by an operator, no winner and no payout ({reason})."
    if champion:
        text += f" The champion {champion} holds."
    await side_sql.record_side_final_verdict(tournament_id, None, text, [], champion, champion_tid, previous is None, db)
    logger.warning(text)
    return text


async def retry_final_benchmarks(
    tournament_id: str, config: Config, rerun_tb2: bool = False, rerun_final_evals: bool = False
) -> str:
    """An operator retry of a parked final: every gate attempt row back to no failure (gates.reset_gate_attempts; a
    finalist's own final eval failures (final_eval_label) only with rerun_final_evals or while no finalist has a candidate
    row, so a retry for another reason never puts a dropped finalist back in the middle of the crown), every
    held or parked crown run started over (lium.reset_crown_status: a held run's results file moved aside and its node
    never rented again for it), the Lium rentals' failed-node lists cleared (lium.clear_failed_nodes: a node whose run
    failed for a reason not its own may be rented again; a held node stays excluded) and, with rerun_tb2, the final's TB2
    runs and their verifications dropped, so TB2 is run again on new rentals (after a held verification, too few scored
    tasks or different tooling; the node of a held verification's runs is not rented again, lium.hold_tb2_nodes).
    FinalOperatorError with a verdict recorded or a benchmark run live. Returns what was reset."""
    from validator.side_tournament import lium

    db = config.psql_db
    if await side_sql.get_side_final_verdict(tournament_id, db) is not None:
        raise FinalOperatorError("a verdict is already recorded")
    await _refuse_while_live(tournament_id, db)
    keep_drops = not rerun_final_evals and bool(await side_sql.get_side_final_candidates(tournament_id, db))
    operator_drops = set()
    if not rerun_final_evals:  # an operator's drop is kept unless --final-evals
        rows = await side_sql.get_side_gate_attempts(tournament_id, db, round_number=SIDE_FINAL_ROUND_NUMBER)
        operator_drops = {row["label"] for row in rows if (row.get("details") or {}).get(OPERATOR_DROP_KEY)}
    attempts = await gates.reset_gate_attempts(
        tournament_id,
        db,
        skip=lambda label: label in operator_drops or (keep_drops and label.startswith(FINAL_EVAL_LABEL_PREFIX)),
    )
    crown = await lium.reset_crown_status(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)
    dropped, tb2_held = 0, []
    if rerun_tb2:
        tb2_held = await lium.hold_tb2_nodes(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)
        for name in (gates.TB2_BENCHMARK, gates.TB2_VERIFY_BENCHMARK):
            dropped += await side_sql.delete_side_benchmarks(tournament_id, name, db, round_number=SIDE_FINAL_ROUND_NUMBER)
    cleared = await lium.clear_failed_nodes(db)
    text = (
        f"Side final {tournament_id}: {attempts} attempt rows reset, crown runs restarted: {crown or 'none'}, "
        f"failed-node lists cleared on {cleared} Lium rental records"
    )
    if rerun_tb2:
        text += f", {dropped} TB2 rows dropped (TB2 runs again; held TB2 nodes not rented again: {tb2_held or 'none'})"
    logger.warning(text)
    return text
