"""Boss, final, crown and verdict of the Cascade tournament (plan steps 16 and 18, decisions D4, D6 and D7, and the crown
of 2027-01-01).

run_final_step(tournament_id, finalists, config, start_model_repo) takes the round 2 placings of the cascade (stages.py: R1 IF,
R2 maths, the final code), best first: finalists[0] is the round 2 winner of the cut (the finalist, the challenger),
finalists[1], when there is one, the runner-up. start_model_repo is the relay's start model (round 2's published winner, or its
start carried forward). It advances the final one step per call from what the database holds, and returns True once the
verdict is recorded (a later call returns True at once, so the driver may call it every loop):

1. the boss (BOSS_HOTKEY) plays rounds 1 and 2 as an entrant (ensure_boss_participant, called by the driver before round 1;
   D4): from week 2 the previous edition's champion's script at its commit (side_sql.get_previous_side_champion), in week 1
   the reigning text champion's GRPO script (get_base_contestant), a baseline only. It does not train in the final;
2. the final task is created (rounds.create_side_round_task, round 4, the code stage) for the finalist only:
   SIDE_FINAL_HOURS on 8xH100 (gpu_requirements), from start_model_repo, with its code answers file;
3. once its training has settled, the finalist is evaluated on the code pool's final split (sharded_eval), the round's
   held-out set among its entrants; its candidate row has no lower bound (no boss trained);
4. the finalist's regression checks against the final's start model (gates.run_round_gates on StageSpec.gate_benchmarks:
   heldout:if and maths, no_regression_rule, as round 2), from week 2;
5. the crown (week 2+, regression checks passed): gates.run_round_gates on gates.boss_benchmarks (IFEval, AIME, BeyondAIME,
   LCB, MMLU-Pro, plus TB2 when GATE_TB2_ENABLED and a 7th still to choose) against the boss reference model
   (boss_reference_repo: the champion's final model of the tournament it won). The boss's vector on each benchmark is its
   first stored measurement (gates: reused from any tournament on the same fixed set), so only the finalist is evaluated.
   gates.crown_rule decides: the main tournaments' crown rule (validator/tournament/crown.py), each benchmark an absolutely
   scored paired head-to-head (per item the mean over its samples). A crown won with a jump over the boss's stored scores
   that the final's held-out gates (our own test splits) do not show (crown_mismatch, thresholds CROWN_MISMATCH_* in
   ops/tools/benchmarks/constants.py) is HELD for human review: the candidate's gates get crown_hold (status pending, the
   reason), no verdict is recorded and an operator is told, until `python -m ops.tools.side_tournament.crown_hold
   award|deny` decides; the driver keeps calling this step past SIDE_FINAL_STAGE_HOURS while a hold exists;
6. week 1 (no champion) and a week whose champion has no final model: no crown. The finalist's crown benchmark vectors are
   evaluated alone (run_round_gates with no boss) and stored, so they are the boss's stored scores once it holds;
7. the verdict, with the champion it leaves (the next edition's boss) and two payout rows (D7, place_payouts: the main
   tournaments' rule, 2nd place plus a bonus per task the overall challenger won against the boss, see place_payouts). Week 1:
   the finalist wins and becomes the champion. Week 2+: a finalist that passed the regression checks and took the crown wins
   and becomes the champion; otherwise the boss holds and its owner stays champion. The text lists per-benchmark outcomes and
   differences, never a model's own score.

A step that cannot complete (a failed eval or benchmark run) is logged and left for the next call.
"""

import json
from uuid import UUID

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
from core.constants.credentials import RAYONLABS_HF_USERNAME
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from ops.tools.benchmarks import constants as bcst
from validator.app.config import Config
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.constants import EMISSION_CASCADE_SHARE
from validator.side_tournament import evals
from validator.side_tournament import gates
from validator.side_tournament import rounds
from validator.side_tournament import sharded_eval
from validator.side_tournament import stages
from validator.side_tournament.evals import SIDE_FINAL_ROUND_NUMBER
from validator.side_tournament.evals import SideEvalError
from validator.tournament.gpu_requirements import SIDE_FINAL_HOURS
from validator.tournament.models import TournamentParticipant
from validator.tournament.models import TrainingStatus
from validator.tournament.models import generate_round_id
from validator.tournament.participants import get_base_contestant


logger = get_logger(__name__)

BOSS_HOTKEY = EMISSION_BURN_HOTKEY

# D7 (WanderingWeights 2026-12-26) and the emission split of 2027-01-01: a fixed emission to 1st and 2nd. SIDE_PRIZE_SHARE is
# the share of miner emissions the side tournament pays, the Cascade pool (EMISSION_CASCADE_SHARE, 20%). The places split it
# 95/5 like the other tournaments' base shares. Each payout row records its place share times SIDE_PRIZE_SHARE; weight
# setting pays the latest completed Cascade tournament's rows from the Cascade pool
# (validator.scoring.tournaments.get_cascade_tournament_weights_from_data) once the Cascade split is on, and burns the pool
# when there is no verdict.
SIDE_PRIZE_SHARE = EMISSION_CASCADE_SHARE
SIDE_PLACE_SHARES = (0.95, 0.05)  # 1st, 2nd: the base shares
# Decision 2027-01-01 (WanderingWeights): the main tournaments' rule (docs/miner.md, "Split over the paid places"): 2nd place
# adds SIDE_SECOND_PLACE_WIN_BONUS for each task the overall challenger (the finalist) won head-to-head against the boss,
# out of 1st's share. Only the overall challenger earns it. Tasks that count (bot default): round 1 (IF), round 2 (maths) and
# the final, so 2nd is at most 5% + 3 x 5 = 20%. The boss does not train in the final: the final counts as won when the
# finalist took the crown (gates.crown_rule).
SIDE_SECOND_PLACE_WIN_BONUS = 0.05
SIDE_BONUS_ROUND_NUMBERS = stages.CASCADE_ROUND_NUMBERS  # (1, 2, 4)
SIDE_SECOND_PLACE_MAX_SHARE = SIDE_PLACE_SHARES[1] + SIDE_SECOND_PLACE_WIN_BONUS * len(SIDE_BONUS_ROUND_NUMBERS)


CROWN_HOLD_PENDING, CROWN_HOLD_AWARDED, CROWN_HOLD_DENIED = "pending", "awarded", "denied"
_CROWN_HOLD_ALERTED: set[str] = set()  # process-local: a restart alerts again


def crown_mismatch(crown: dict, regression: dict | None) -> dict | None:
    """Why a won crown is held for human review, or None: the finalist's crown benchmark improvements over the boss's
    stored scores jump (mean >= CROWN_MISMATCH_MEAN_JUMP, or one >= CROWN_MISMATCH_SPIKE_JUMP) but the final's held-out
    gates (regression uplifts of heldout:*, over the start model) show no matching jump (below CROWN_MISMATCH_HELDOUT_SHARE
    of the mean jump, or below CROWN_MISMATCH_SPIKE_HELDOUT_MIN for a spike; no held-out measurement counts as none)."""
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
    uplifts = ((regression or {}).get("uplifts")) or {}
    heldout = [float(value) for name, value in uplifts.items() if name.startswith(gates.HELDOUT_PREFIX)]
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
    """2nd place's share of the side prize: the base plus the bonus per task won against the boss, capped."""
    wins = max(0, min(int(boss_wins), len(SIDE_BONUS_ROUND_NUMBERS)))
    return min(SIDE_PLACE_SHARES[1] + SIDE_SECOND_PLACE_WIN_BONUS * wins, SIDE_SECOND_PLACE_MAX_SHARE)


def place_payouts(
    challenger: str,
    runner_up: str | None,
    week_one: bool,
    challenger_won: bool,
    boss_owner: str | None,
    challenger_boss_wins: int = 0,
) -> list[tuple[int, str, float]]:
    """The payout rows (place, hotkey, share of miner emissions).

    Week 1 (no champion): 1st the challenger (the round 2 winner), 2nd the round 2 runner-up at the base share.
    Week 2+, the challenger takes the crown: 1st the challenger, 2nd the old boss's owner at the base share (bot default of
    2027-01-01, as in the main tournaments where the old boss holds 2nd). Week 2+, the boss holds: 1st the boss's owner, 2nd
    the challenger at the base share plus SIDE_SECOND_PLACE_WIN_BONUS per task it won against the boss
    (challenger_boss_wins: rounds 1, 2 and the final), out of 1st's share. Only the overall challenger earns the bonus; when
    it is 1st the bonus would come out of its own share, so there is none. An unfilled place is not paid; 1st is paid what
    2nd leaves."""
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


async def challenger_head_to_heads(
    tournament_id: str, challenger: str, final_won: bool | None, config: Config
) -> dict[int, bool]:
    """round number -> whether the challenger won its head-to-head against the boss there: rounds 1 and 2 from the round
    results (side_round_results.boss_head_to_heads, written when the driver publishes the round), the final whether it took
    the crown. A round without a record (the boss had no result, the challenger did not play) is not a win."""
    out: dict[int, bool] = {}
    for result in await side_sql.get_side_round_results(tournament_id, config.psql_db):
        number = result.get("round_number")
        if number not in SIDE_BONUS_ROUND_NUMBERS or number == SIDE_FINAL_ROUND_NUMBER:
            continue
        record = (result.get("boss_head_to_heads") or {}).get(challenger) or {}
        out[number] = bool(record.get("beats_boss"))
    out[SIDE_FINAL_ROUND_NUMBER] = bool(final_won)
    return out


def verdict_text(
    tournament_id: str,
    winner: str | None,
    week_one: bool,
    candidates: list[dict],
    absent: dict[str, str],
    payouts: list[tuple[int, str, float]],
    head_to_heads: dict[int, bool] | None = None,
) -> str:
    """The public verdict: per crown benchmark its outcome and the finalist's difference from the boss, never a model's own
    score."""
    lines = [f"Final of {tournament_id}: the finalist against the boss's stored benchmark scores (the crown)."]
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
        regression = gates.get("regression") or {}
        if regression:
            lines.append(f"  regression check against the start model: {regression.get('reason')}")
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
        names = {SIDE_FINAL_ROUND_NUMBER: "final (crown)"}
        won = ", ".join(f"{names.get(n, f'round {n}')} {'won' if head_to_heads[n] else 'not won'}" for n in sorted(head_to_heads))
        lines.append(f"Challenger against the boss: {won}")
    for place, hotkey, amount in payouts:
        lines.append(f"Place {place}: {hotkey}, {amount:.4f} of miner emissions (recorded, not paid yet)")
    return "\n".join(lines)


async def _boss_participant(tournament_id: str, previous: dict | None, config: Config) -> TournamentParticipant:
    db = config.psql_db
    if previous is None:  # week 1: the text champion's script, a baseline only
        boss = await get_base_contestant(db, TournamentType.TEXT, config)
        if boss is None or not boss.training_repo:
            raise RuntimeError(f"No text champion script to run as the baseline boss of {tournament_id}")
        return boss
    champion = await tournament_sql.get_tournament_participant(
        previous["champion_tournament_id"], previous["champion_hotkey"], db
    )
    if champion is None or not champion.training_repo or not champion.training_commit_hash:
        raise RuntimeError(f"No script of champion {previous['champion_hotkey']} to run as the boss of {tournament_id}")
    return TournamentParticipant(
        tournament_id="",
        hotkey=BOSS_HOTKEY,
        training_repo=champion.training_repo,
        training_commit_hash=champion.training_commit_hash,
        github_token=champion.github_token,
    )


async def ensure_boss_participant(tournament_id: str, previous: dict | None, config: Config) -> None:
    """The boss's participant row (BOSS_HOTKEY), added once. The driver calls it before round 1: the boss plays rounds 1
    and 2 as an entrant (not the final)."""
    await _ensure_boss_participant(tournament_id, previous, config)


async def _ensure_boss_participant(tournament_id: str, previous: dict | None, config: Config) -> None:
    db = config.psql_db
    if await tournament_sql.get_tournament_participant(tournament_id, BOSS_HOTKEY, db) is not None:
        return
    boss = await _boss_participant(tournament_id, previous, config)
    await tournament_sql.add_tournament_participants([boss.model_copy(update={"tournament_id": tournament_id})], db)
    logger.info(f"Side final {tournament_id}: boss runs {boss.training_repo} ({'baseline' if previous is None else 'champion'})")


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
        if done:
            raise SideEvalError("The final's eval plan changed after models were evaluated on it")
        plan = await sharded_eval.plan_sharded_eval(tournament_id, SIDE_FINAL_ROUND_NUMBER, ids, db, task_id=task_id)
    else:
        plan = expected
    hotkey = todo[0]
    repo = _repo(await task_sql.get_expected_repo_name(UUID(task_id), hotkey, db))
    # One ledger per model keeps the finished shards of its eval, so a retry of this step reruns only the missing ones.
    ledger = sharded_eval.ShardLedger(tournament_id, SIDE_FINAL_ROUND_NUMBER, hotkey, db)
    combined = await sharded_eval.run_sharded_grpo_eval(
        task, repo, plan, records, seed_key=tournament_id, ledger=ledger, eval_key=SIDE_FINAL_ROUND_NUMBER
    )
    await sharded_eval.store_sharded_eval(tournament_id, SIDE_FINAL_ROUND_NUMBER, hotkey, combined, db)
    logger.info(f"Side final {tournament_id}: evaluated {hotkey[:8]} ({len(todo) - 1} left)")
    return len(todo) == 1


async def boss_reference_repo(previous: dict | None, config: Config) -> str | None:
    """The boss model of the crown: the champion's final model in the tournament it won (its side_final_candidates repo
    there, the model whose benchmark scores were stored when it took the crown), so its stored first scores are reused every
    week it holds. None in week 1, or when that tournament has no candidate row for it (its final training failed)."""
    if previous is None:
        return None
    rows = await side_sql.get_side_final_candidates(previous["champion_tournament_id"], config.psql_db)
    row = next((r for r in rows if r["hotkey"] == previous["champion_hotkey"] and r.get("repo")), None)
    return row["repo"] if row is not None else None


async def _regression_scores(tournament_id: str, challenger_repo: str, start_repo: str, config: Config) -> gates.GateRun | None:
    """One step of the final's regression checks: gates.run_round_gates on the final's gate_benchmarks, the challenger
    against the final's start model. None while the gate evals run."""
    return await gates.run_round_gates(tournament_id, SIDE_FINAL_ROUND_NUMBER, start_repo, challenger_repo, config)


async def _benchmark_scores(
    tournament_id: str, challenger_repo: str, boss_repo: str | None, config: Config
) -> gates.GateRun | None:
    """One step of the crown benchmarks (gates.run_round_gates on gates.boss_benchmarks): the challenger against the boss
    reference, whose stored vectors are reused; boss_repo None: the challenger alone, its vectors stored for later weeks.
    None while the gate evals run."""
    return await gates.run_round_gates(
        tournament_id,
        SIDE_FINAL_ROUND_NUMBER,
        boss_repo,
        challenger_repo,
        config,
        benchmarks=gates.boss_benchmarks(SIDE_FINAL_ROUND_NUMBER),
    )


def _regression_view(rule: dict) -> dict:
    return {key: rule.get(key) for key in ("passed", "reason", "uplifts", "allowances", "dropped", "regressed")}


async def _run_gates(
    tournament_id: str, challenger_repo: str, start_repo: str | None, boss_repo: str | None, config: Config
) -> tuple[bool, dict] | None:
    """The finalist's checks, one step per call; None while a pass's gate evals still run.

    start_repo set: first the regression checks against it (no_regression_rule); a failure is the result. boss_repo set:
    then the crown against the boss reference (gates.crown_rule), which is the result. boss_repo None (no boss model: week 1,
    or a champion without a final model): the finalist's crown benchmark vectors are evaluated and stored, and the result
    is a pass whatever that run shows (a benchmark that fails closed there is only recorded). The view holds "regression",
    "crown" and "stored" (each None when not run), never a model's own score."""
    from ops.tools.benchmarks.gates import no_regression_rule

    regression = None
    if start_repo is not None and gates.round_benchmarks(SIDE_FINAL_ROUND_NUMBER):
        run = await _regression_scores(tournament_id, challenger_repo, start_repo, config)
        if run is None:
            return None
        check = no_regression_rule(run.per_benchmark, run.allowances, benchmarks=tuple(run.benchmarks))
        if run.failed is not None:
            check = check.model_copy(update={"passed": False, "reason": run.closed_reason()})
        regression = _regression_view(check.model_dump())
        if not check.passed:
            reason = f"regression check: {check.reason}"
            return False, {"passed": False, "reason": reason, "regression": regression, "crown": None, "stored": None}
    run = await _benchmark_scores(tournament_id, challenger_repo, boss_repo, config)
    if run is None:
        return None
    if boss_repo is None:
        stored = {"benchmarks": run.benchmarks, "reason": run.closed_reason() or "every crown benchmark stored"}
        reason = "no boss model: the finalist takes the title, its benchmark scores are stored as the boss's"
        return True, {"passed": True, "reason": reason, "regression": regression, "crown": None, "stored": stored}
    verdict, results = gates.crown_rule(run)
    crown = gates.crown_record(verdict, results)
    passed = verdict.crowned_if_complete and run.failed is None
    reason = f"crown: {run.closed_reason() or verdict.reason}"
    view = {"passed": passed, "reason": reason, "regression": regression, "crown": crown, "stored": None}
    hold = crown_mismatch(crown, regression) if passed else None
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
    head_to_heads = await challenger_head_to_heads(tournament_id, challenger, won and not week_one, config)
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


async def run_final_step(
    tournament_id: str,
    finalists: list[str],
    config: Config,
    start_model_repo: str | None = None,
    answers_urls: dict[str, str] | None = None,
) -> bool:
    """Advance the final by one step; True once the verdict is recorded. Idempotent: every step reads the database first.
    finalists: the round 2 placings, best first ([winner, runner-up]); only the winner (the finalist) plays the final, from
    start_model_repo (None: the task's own model); the boss does not train. answers_urls: hotkey -> its cleaned code-stage
    answers file, set on the final task when it is created."""
    db = config.psql_db
    if await side_sql.get_side_final_verdict(tournament_id, db) is not None:
        return True
    placed = [hotkey for hotkey in dict.fromkeys(finalists) if hotkey != BOSS_HOTKEY]
    if not placed:
        raise ValueError(f"{tournament_id} has no finalist")
    challenger, runner_up = placed[0], (placed[1] if len(placed) > 1 else None)
    previous = await side_sql.get_previous_side_champion(tournament_id, db)
    week_one = previous is None

    task_id = await _final_task_id(tournament_id, config)
    if task_id is None:
        try:
            await rounds.create_side_round_task(
                tournament_id,
                SIDE_FINAL_ROUND_NUMBER,
                [challenger],
                config,
                start_model_repo=start_model_repo,
                hours=SIDE_FINAL_HOURS,
                answers_urls={h: url for h, url in (answers_urls or {}).items() if h == challenger},
            )
        except rounds.SideRoundError as error:
            logger.error(f"Side final {tournament_id}: cannot create the final task: {error}")
        return False

    assigned = {node.hotkey for node in await task_sql.get_nodes_assigned_to_task(task_id, db)}
    status = (await tournament_sql.get_training_status_for_task(task_id, db)).get(challenger)
    if challenger in assigned and status not in (TrainingStatus.SUCCESS.value, TrainingStatus.FAILURE.value):
        return False
    if challenger not in assigned or status != TrainingStatus.SUCCESS.value:
        reason = "not on the final task" if challenger not in assigned else "its final training failed"
        return await _conclude(tournament_id, challenger, runner_up, previous, False, {challenger: reason}, config)

    candidates = await side_sql.get_side_final_candidates(tournament_id, db)
    if not any(c["hotkey"] == challenger for c in candidates):
        try:
            if not await _evaluate_one(tournament_id, task_id, [challenger], config):
                return False
        except SideEvalError as error:
            logger.error(f"Side final {tournament_id}: final eval failed, will retry: {error}")
            return False
        repo = _repo(await task_sql.get_expected_repo_name(UUID(task_id), challenger, db))
        await side_sql.insert_side_final_candidates(tournament_id, [dict(hotkey=challenger, repo=repo)], db)
        candidates = await side_sql.get_side_final_candidates(tournament_id, db)

    candidate = next(c for c in candidates if c["hotkey"] == challenger)
    if candidate["gates_passed"] is None:
        try:
            reference = await boss_reference_repo(previous, config)
            start_repo = None
            if not week_one:  # week 1: the finalist takes the title, no regression check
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
    return await _conclude(tournament_id, challenger, runner_up, previous, bool(candidate["gates_passed"]), {}, config)
