"""Boss, final and verdict of the Cascade tournament (plan steps 16 and 18, decisions D4, D6 and D7).

run_final_step(tournament_id, finalists, config, start_model_repo) takes the round 2 placings of the cascade (stages.py: R1 IF,
R2 maths, the final code), best first: finalists[0] is the round 2 winner of the cut (the challenger), finalists[1], when there
is one, the runner-up. start_model_repo is the relay's start model (round 2's published winner, or its start carried forward):
the boss and the challenger both start from it. It advances the final one step per call from what the database
holds, and returns True once the verdict is recorded (a later call returns True at once, so the driver may call it every loop):

1. the boss is entered under BOSS_HOTKEY (D4). From week 2 it is the previous edition's champion: that miner's script at its
   commit (its participant row in the tournament it won, side_sql.get_previous_side_champion). In week 1 (no champion yet) it is
   the reigning text champion's GRPO script (get_base_contestant), a baseline only: nobody must beat it. Either way it runs on
   the plain train file with no answers file;
2. the final task is created (rounds.create_side_round_task, round 4, the code stage): SIDE_FINAL_HOURS on 8xH100
   (gpu_requirements) for the boss and the challenger, both from start_model_repo;
3. once both trainings have settled, each trained model is evaluated on the code pool's final split (sharded_eval, one model
   per call), keeping the same questions, decoding and eval-set fingerprint for both;
4. the challenger is paired against the boss with advance.final_beats_boss (99% lower bound of challenger - boss above 0);
5. from week 2, a challenger that beat the boss goes through two gate passes of gates.run_round_gates (GRPO eval path, one
   step per call; a benchmark that cannot run fails the gate closed). First the regression checks against the final's
   start model (start_model_repo; StageSpec.gate_benchmarks: heldout:if and maths, no_regression_rule, as round 2). If
   they pass, the boss benchmarks (StageSpec.boss_benchmarks: ifeval, mmlu_pro, lcb; uplift_rule, D6) against the boss
   reference model (boss_reference_repo: the champion's final model of the tournament it won, the model gated when it
   took the crown). The boss reference's vector on each is its first stored measurement (gates: reused from any
   tournament on the same fixed set), so after the first week it is not evaluated again; only the challenger is. The boss
   retrained this week plays the code head-to-head only;
6. the verdict, with the champion it leaves (the next edition's boss) and two payout rows (D7, place_payouts: the main
   tournaments' rule, 2nd place plus a bonus per task the overall challenger won against the boss, see place_payouts). Week 1: the
   challenger wins and becomes the champion, the boss's result is recorded as a baseline. Week 2+: a challenger that beat the
   boss and passed the gates wins and becomes the champion; otherwise the boss holds and its owner stays champion. The text
   lists lower bounds and benchmark uplifts, never a model's own score.

A step that cannot complete (a failed eval or benchmark run, a week-2 boss that did not train) is logged and left for the next
call.
"""

import json
from uuid import UUID

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
from core.constants.credentials import RAYONLABS_HF_USERNAME
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.app.config import Config
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.constants import EMISSION_BURN_SHARE
from validator.side_tournament import evals
from validator.side_tournament import gates
from validator.side_tournament import rounds
from validator.side_tournament import sharded_eval
from validator.side_tournament import stages
from validator.side_tournament.advance import final_beats_boss
from validator.side_tournament.evals import SIDE_FINAL_ROUND_NUMBER
from validator.side_tournament.evals import SideEvalError
from validator.tournament.gpu_requirements import SIDE_FINAL_HOURS
from validator.tournament.models import TournamentParticipant
from validator.tournament.models import TrainingStatus
from validator.tournament.models import generate_round_id
from validator.tournament.participants import get_base_contestant


logger = get_logger(__name__)

BOSS_HOTKEY = EMISSION_BURN_HOTKEY

# D7 (WanderingWeights 2026-12-26): a fixed emission to 1st and 2nd, funded from the burn share for now; the value is decided
# later. SIDE_PRIZE_SHARE is the share of miner emissions the side tournament pays: for now the whole 30% burn share
# (EMISSION_BURN_SHARE, validator/scoring/constants.py:79). The places split it 95/5 like the other tournaments' base shares
# (TOURNAMENT_SECOND_PLACE_BASE_SHARE = 0.05, validator/scoring/constants.py:87). The rows are only recorded: weight setting
# does not read them yet. It would take them out of the burn node's weight, which validator/scoring/weights.py:332 sets to the
# burn share plus the undistributed weight; until it does, the side tournament pays nothing on chain.
SIDE_PRIZE_SHARE = EMISSION_BURN_SHARE
SIDE_PLACE_SHARES = (0.95, 0.05)  # 1st, 2nd: the base shares
# Decision 2027-01-01 (WanderingWeights): the main tournaments' rule (docs/miner.md, "Split over the paid places"): 2nd place
# adds SIDE_SECOND_PLACE_WIN_BONUS for each task the overall challenger (the finalist) won head-to-head against the boss,
# out of 1st's share. Only the overall challenger earns it. Tasks that count (bot default): round 1 (IF), round 2 (maths) and
# the final's code task, so 2nd is at most 5% + 3 x 5 = 20%. A win is the crown margin of the final: advance.final_beats_boss.
SIDE_SECOND_PLACE_WIN_BONUS = 0.05
SIDE_BONUS_ROUND_NUMBERS = stages.CASCADE_ROUND_NUMBERS  # (1, 2, 4)
SIDE_SECOND_PLACE_MAX_SHARE = SIDE_PLACE_SHARES[1] + SIDE_SECOND_PLACE_WIN_BONUS * len(SIDE_BONUS_ROUND_NUMBERS)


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
    tournament_id: str, challenger: str, final_beats_boss: bool | None, config: Config
) -> dict[int, bool]:
    """round number -> whether the challenger won its head-to-head against the boss there: rounds 1 and 2 from the round
    results (side_round_results.boss_head_to_heads, written when the driver publishes the round), the final from its own
    comparison. A round without a record (the boss had no result, the challenger did not play) is not a win."""
    out: dict[int, bool] = {}
    for result in await side_sql.get_side_round_results(tournament_id, config.psql_db):
        number = result.get("round_number")
        if number not in SIDE_BONUS_ROUND_NUMBERS or number == SIDE_FINAL_ROUND_NUMBER:
            continue
        record = (result.get("boss_head_to_heads") or {}).get(challenger) or {}
        out[number] = bool(record.get("beats_boss"))
    out[SIDE_FINAL_ROUND_NUMBER] = bool(final_beats_boss)
    return out


def _gate_view(rule: dict | None) -> dict:
    """The gate as stored and published: the average uplift, per benchmark the uplift and allowance, the regressions and the
    reason. No model's own score."""
    if not rule:
        return {}
    return {key: rule.get(key) for key in ("passed", "reason", "average_uplift", "uplifts", "allowances", "regressed")}


def verdict_text(
    tournament_id: str,
    winner: str | None,
    week_one: bool,
    candidates: list[dict],
    absent: dict[str, str],
    payouts: list[tuple[int, str, float]],
    head_to_heads: dict[int, bool] | None = None,
) -> str:
    """The public verdict: lower bounds and benchmark uplifts, never a model's own score."""
    lines = [f"Final of {tournament_id}: the code stage's final set, paired against the boss at 99%."]
    if week_one:
        lines.append(f"Week 1: no champion yet, the boss is a baseline only. Winner: {winner}.")
    else:
        lines.append(f"Winner: {winner}." if winner else "The boss holds.")
    for candidate in candidates:
        beat = "beats the boss" if candidate["beats_boss"] else "does not beat the boss"
        lines.append(f"- {candidate['hotkey']}: lower bound vs boss {candidate['lower_bound']:+.4f}, {beat}")
        gates = candidate.get("gates") or {}
        if isinstance(gates, str):  # update_side_final_gates passes json.dumps(...) to a JSONB column with a JSON codec
            gates = json.loads(gates)
        if candidate["gates_passed"] is not None:
            lines.append(f"  gates: {'passed' if candidate['gates_passed'] else 'failed'} ({gates.get('reason')})")
            if gates.get("average_uplift") is not None:
                lines.append(f"  average uplift {gates['average_uplift']:+.4f}")
            for name, uplift in sorted((gates.get("uplifts") or {}).items()):
                allowance = (gates.get("allowances") or {}).get(name)
                lines.append(f"  {name}: uplift {uplift:+.4f}, allowance {allowance}")
    for hotkey, reason in sorted(absent.items()):
        lines.append(f"- {hotkey}: not compared ({reason})")
    if head_to_heads:
        names = {SIDE_FINAL_ROUND_NUMBER: "final"}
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
    """The boss's participant row (BOSS_HOTKEY), added once. The driver calls it before round 1: the boss plays every
    round as an entrant."""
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


async def boss_reference_repo(previous: dict | None, boss_repo: str, config: Config) -> str:
    """The boss model of the boss benchmarks: the champion's final model in the tournament it won (its side_final_candidates
    repo there, the model gated when it took the crown), so its stored first scores are reused every week it holds. When
    that tournament has no candidate row for it (a week-1 champion whose baseline boss did not train): boss_repo, this
    week's trained boss."""
    if previous is not None:
        rows = await side_sql.get_side_final_candidates(previous["champion_tournament_id"], config.psql_db)
        row = next((r for r in rows if r["hotkey"] == previous["champion_hotkey"] and r.get("repo")), None)
        if row is not None:
            return row["repo"]
    return boss_repo


async def _regression_scores(tournament_id: str, challenger_repo: str, start_repo: str, config: Config) -> gates.GateRun | None:
    """One step of the final's regression checks: gates.run_round_gates on the final's gate_benchmarks, the challenger
    against the final's start model. None while the gate evals run."""
    return await gates.run_round_gates(tournament_id, SIDE_FINAL_ROUND_NUMBER, start_repo, challenger_repo, config)


async def _benchmark_scores(tournament_id: str, challenger_repo: str, boss_repo: str, config: Config) -> gates.GateRun | None:
    """One step of the final's boss benchmarks (gates.run_round_gates on gates.boss_benchmarks, the challenger against the
    boss reference, whose stored vectors are reused): per benchmark {challenger_mean, boss_mean} or an error (fail closed).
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
    tournament_id: str, challenger_repo: str, start_repo: str, boss_repo: str, config: Config
) -> tuple[bool, dict] | None:
    """The final gate: the regression checks against start_repo (no_regression_rule), then, if they pass, the boss
    benchmarks against boss_repo (D6, uplift_rule). None while either pass's gate evals still run. The view is the boss
    pass's (_gate_view) with the regression pass under "regression"; a failed regression pass is the reason."""
    from ops.tools.benchmarks.gates import no_regression_rule
    from ops.tools.benchmarks.gates import uplift_rule

    if gates.round_benchmarks(SIDE_FINAL_ROUND_NUMBER):
        run = await _regression_scores(tournament_id, challenger_repo, start_repo, config)
        if run is None:
            return None
        check = no_regression_rule(run.per_benchmark, run.allowances, benchmarks=tuple(run.benchmarks))
        if run.failed is not None:
            check = check.model_copy(update={"passed": False, "reason": run.closed_reason()})
        regression = _regression_view(check.model_dump())
        if not check.passed:
            return False, {"passed": False, "reason": f"regression check: {check.reason}", "regression": regression}
    else:
        regression = None
    run = await _benchmark_scores(tournament_id, challenger_repo, boss_repo, config)
    if run is None:
        return None
    allowances = {name: value for name, value in run.allowances.items() if value is not None}  # None: fails closed
    rule = uplift_rule(run.per_benchmark, tuple(run.benchmarks), allowances)
    if run.failed is not None:
        rule = rule.model_copy(update={"passed": False, "reason": run.closed_reason()})
    return rule.passed, {**_gate_view(rule.model_dump()), "regression": regression}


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
    final_candidate = next((c for c in candidates if c["hotkey"] == challenger), None)
    head_to_heads = await challenger_head_to_heads(
        tournament_id, challenger, final_candidate["beats_boss"] if final_candidate else None, config
    )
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
    finalists: the round 2 placings, best first ([winner, runner-up]); only the winner plays the final, against the boss,
    both from start_model_repo (None: the task's own model). answers_urls: hotkey -> its cleaned code-stage answers file,
    set on the final task when it is created (the boss has none)."""
    db = config.psql_db
    if await side_sql.get_side_final_verdict(tournament_id, db) is not None:
        return True
    placed = [hotkey for hotkey in dict.fromkeys(finalists) if hotkey != BOSS_HOTKEY]
    if not placed:
        raise ValueError(f"{tournament_id} has no finalist")
    challenger, runner_up = placed[0], (placed[1] if len(placed) > 1 else None)
    previous = await side_sql.get_previous_side_champion(tournament_id, db)
    week_one = previous is None

    await _ensure_boss_participant(tournament_id, previous, config)
    task_id = await _final_task_id(tournament_id, config)
    if task_id is None:
        try:
            await rounds.create_side_round_task(
                tournament_id,
                SIDE_FINAL_ROUND_NUMBER,
                [challenger, BOSS_HOTKEY],
                config,
                start_model_repo=start_model_repo,
                hours=SIDE_FINAL_HOURS,
                answers_urls={h: url for h, url in (answers_urls or {}).items() if h == challenger},
            )
        except rounds.SideRoundError as error:
            logger.error(f"Side final {tournament_id}: cannot create the final task: {error}")
        return False

    assigned = {node.hotkey for node in await task_sql.get_nodes_assigned_to_task(task_id, db)}
    statuses = await tournament_sql.get_training_status_for_task(task_id, db)
    players = [hotkey for hotkey in [BOSS_HOTKEY, challenger] if hotkey in assigned]
    unsettled = [h for h in players if statuses.get(h) not in (TrainingStatus.SUCCESS.value, TrainingStatus.FAILURE.value)]
    if unsettled:
        return False
    trained = [h for h in players if statuses[h] == TrainingStatus.SUCCESS.value]
    absent = {}
    if challenger not in trained:
        absent[challenger] = "not on the final task" if challenger not in assigned else "its final training failed"
    if BOSS_HOTKEY not in trained:
        if not week_one:
            logger.error(f"Side final {tournament_id}: the boss did not train (not assigned or failed); needs an operator")
            return False
        absent[BOSS_HOTKEY] = "the baseline boss did not train"  # week 1: no baseline, the challenger still wins

    candidates = await side_sql.get_side_final_candidates(tournament_id, db)
    if not candidates and not absent:
        try:
            if not await _evaluate_one(tournament_id, task_id, trained, config):
                return False
        except SideEvalError as error:
            logger.error(f"Side final {tournament_id}: final eval failed, will retry: {error}")
            return False
        vectors = await evals.get_round_vectors(tournament_id, SIDE_FINAL_ROUND_NUMBER, db)
        verdict = final_beats_boss(vectors[challenger], vectors[BOSS_HOTKEY])
        repo = _repo(await task_sql.get_expected_repo_name(UUID(task_id), challenger, db))
        row = dict(hotkey=challenger, repo=repo, lower_bound=verdict.lower_bound, beats_boss=verdict.passed)
        await side_sql.insert_side_final_candidates(tournament_id, [row], db)
        candidates = await side_sql.get_side_final_candidates(tournament_id, db)

    candidate = next((c for c in candidates if c["hotkey"] == challenger), None)
    if week_one or candidate is None or not candidate["beats_boss"]:
        return await _conclude(tournament_id, challenger, runner_up, previous, False, absent, config)
    if candidate["gates_passed"] is None:
        try:
            boss_repo = _repo(await task_sql.get_expected_repo_name(UUID(task_id), BOSS_HOTKEY, db))
            reference = await boss_reference_repo(previous, boss_repo, config)
            start_repo = start_model_repo or (await task_sql.get_task(UUID(task_id), db)).model_id
            outcome = await _run_gates(tournament_id, candidate["repo"], start_repo, reference, config)
        except Exception as error:  # a benchmark run that cannot finish is retried, never a verdict
            logger.error(f"Side final {tournament_id}: gates of {challenger[:8]} failed to run, will retry: {error}")
            return False
        if outcome is None:  # the gate evals are still running
            return False
        passed, gate_view = outcome
        await side_sql.update_side_final_gates(tournament_id, challenger, passed, gate_view, db)
        candidate = {**candidate, "gates_passed": passed}
    return await _conclude(tournament_id, challenger, runner_up, previous, bool(candidate["gates_passed"]), absent, config)
