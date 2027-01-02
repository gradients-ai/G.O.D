"""The score terms of a Cascade round, evaluated and stored per model (WanderingWeights, 2027-01-02; the rule, the weights and
their caps are in score_terms.py).

run_terms_step is one driver step between a round's evals and its cut (driver step "r{n}-terms"; the final calls it for its
finalists before ranking them). Every player of the round with a test vector needs its term evals: round 1 every entrant
(no cap), round 2 up to 9, the final 3, all at once. A term is one benchmark (stages.StageSpec.score_terms) evaluated for the
player's trained repo alone (gates.run_round_gates with no reference: the challenger-only run, its challenger_mean is the
accuracy), as a background run (benchmark_jobs), so every (player, term) runs in parallel. A player's repo that is not full
weights has no test vector (its eval fails), so it has no terms and is not a player here.

Storage: once every term of a player has a result, one side_benchmarks row (benchmark SCORE_TERMS_BENCHMARK, round, hotkey)
holds the player's own parts, so the weights can be calibrated again: details carry the test mean and test_n (the round's
own test split), each term's accuracy, weight and constant (a pooled term: pooled, n_items), the term total c and the
combined score (score_terms.round_score; c = combined score - test mean); the row's score is the combined score. Round 1's
combined score is the mean over its 750 questions (the IF test's 300 and the pooled MCQ items' 450). The cut and the
winner read the totals (term_totals). Round 1 also stores test_parts: the test split's mean and n over its checkable and
its plain questions (test_parts); its MCQ term entry carries the MCQ cells.

A failure on our side never counts against a player. The term evals run in park mode with charge_repo
(gates.run_round_gates): a failure the evaluator charges to the model itself (gates.is_repo_fault: no model, an adapter,
weights that are not full or not finite) counts toward GATE_EVAL_ATTEMPTS, after which the term has no result and counts 0
(the reason is stored in its entry, the operators are alerted once when the row is written). Any other failure (no eval
GPU, a pod or hub error, the grader, a set that cannot be built) is retried with the gates' backoff, the operators are
alerted from the GATE_EVAL_ATTEMPTS-th failure, and after gates.GATE_PARK_AFTER it is parked. Either way the player has no
row, so the step returns False: the round is not cut and the final is not ranked. An operator then re-measures
(retry_terms: the round's term attempt rows reset, optionally one player's row deleted) or drops the player (drop_player:
a row marked dropped, the player is out of the round's cut and ranking), through ops/tools/side_tournament/final_operator.py
terms-retry / terms-drop. Restart-safe: everything is read from the database, a player with a row is never evaluated
again, and a player's unfinished term evals go on from the gates' attempt rows.
"""

import asyncio

import validator.db.sql.side_tournament as side_sql
from core.logging import get_logger
from validator.side_tournament import gates
from validator.side_tournament import stages
from validator.side_tournament.score_terms import ScoreTerm
from validator.side_tournament.score_terms import round_score


logger = get_logger(__name__)

SCORE_TERMS_BENCHMARK = "score_terms"  # side_benchmarks: one row per (round, hotkey)
# What a term's entry records of the set it was measured on (the gate row's): its draw seed, the set hash of its ids'
# shard plan (the ids are stored in side_eval_sets), the items, the pool split (held-out) and the crown set it excludes
# (the MMLU-Pro and MCQ terms), and for the MCQ term the hash of its records (items, rules, option order) and its four
# cells' means.
FINGERPRINT_FIELDS = ("seed", "set_hash", "n_items", "split", "excluded_set_hash", "records_hash", "cells")
DROPPED_KEY = "dropped"  # in a score row's details: an operator took the player out of the round (the reason)


def round_terms(round_number: int) -> tuple[ScoreTerm, ...]:
    """The score terms of a cascade round: its stage's score_terms."""
    return tuple(stages.spec(stages.stage_of_round(round_number)).score_terms)


async def get_term_rows(tournament_id: str, round_number: int, db) -> dict[str, dict]:
    """hotkey -> the stored details of its score row (test_mean, terms, term_total, combined_score) in the round."""
    rows = await side_sql.get_side_benchmarks(tournament_id, db, benchmark=SCORE_TERMS_BENCHMARK, round_number=round_number)
    return {row["hotkey"]: dict(row.get("details") or {}) for row in rows}


async def term_totals(tournament_id: str, round_number: int, db) -> dict[str, float]:
    """hotkey -> its term total (the round score minus the test mean: the pooled questions' shift plus the weighted terms),
    for the players whose terms are stored (not the dropped ones); the cut adds it to the player's test mean
    (round_cut.round_scores)."""
    return {
        hotkey: float(details.get("term_total") or 0.0)
        for hotkey, details in (await get_term_rows(tournament_id, round_number, db)).items()
        if not details.get(DROPPED_KEY)
    }


async def dropped_players(tournament_id: str, round_number: int, db) -> dict[str, str]:
    """hotkey -> the operator's reason, for the players an operator dropped from the round (drop_player)."""
    return {
        hotkey: str(details[DROPPED_KEY])
        for hotkey, details in (await get_term_rows(tournament_id, round_number, db)).items()
        if details.get(DROPPED_KEY)
    }


def term_keys(round_number: int) -> set[int]:
    """The gate eval keys of the round's score terms (their attempt rows live under them)."""
    return {gates.gate_key(round_number, term.benchmark) for term in round_terms(round_number)}


async def drop_player(tournament_id: str, round_number: int, hotkey: str, reason: str, db) -> None:
    """An operator's decision: the player is out of the round (its term evals keep failing on our side, so the round would
    wait). Its score row is written marked dropped (no term total): run_terms_step is done with it (it never writes over
    a stored row), and the cut (round_cut.round_cut) and the final's ranking leave it out. Replaces a stored row."""
    record = {DROPPED_KEY: reason or "dropped by an operator", "terms": {}, "term_total": 0.0, "combined_score": None}
    await side_sql.delete_side_benchmarks(tournament_id, SCORE_TERMS_BENCHMARK, db, round_number=round_number, hotkey=hotkey)
    await side_sql.insert_side_benchmark(
        tournament_id, hotkey, SCORE_TERMS_BENCHMARK, 0.0, db, details=record, round_number=round_number
    )


async def retry_terms(tournament_id: str, round_number: int, db, hotkey: str | None = None) -> tuple[int, int]:
    """An operator re-measure: every attempt row under the round's term keys back to no failure, no backoff, not parked
    (the held and parked term evals start again); with hotkey, that player's stored score row (a result, a term counted 0
    or a drop) is deleted too, so its terms are measured again (a stored vector is reused: only what has none is
    evaluated). (attempt rows reset, score rows deleted)."""
    keys = term_keys(round_number)
    rows = [r for r in await side_sql.get_side_gate_attempts(tournament_id, db, round_number=round_number) if r["key"] in keys]
    for row in rows:
        details = {"failures": 0, "reset_at": gates._now().isoformat()}
        await side_sql.set_side_gate_attempt(tournament_id, round_number, row["key"], row["label"], details, db)
    deleted = 0
    if hotkey:
        deleted = await side_sql.delete_side_benchmarks(
            tournament_id, SCORE_TERMS_BENCHMARK, db, round_number=round_number, hotkey=hotkey
        )
    return len(rows), deleted


async def terms_state(tournament_id: str, round_number: int, players: list[str], db) -> dict:
    """For the operator: per player of the round whether its terms are stored, dropped or still missing (running,
    retrying or parked), and the term attempt rows with failures or parked."""
    stored = await get_term_rows(tournament_id, round_number, db)
    keys = term_keys(round_number)
    return {
        "round": round_number,
        "terms": [term.benchmark for term in round_terms(round_number)],
        "stored": sorted(h for h in players if h in stored and not stored[h].get(DROPPED_KEY)),
        "dropped": {h: stored[h][DROPPED_KEY] for h in players if stored.get(h, {}).get(DROPPED_KEY)},
        "missing": sorted(h for h in players if h not in stored),
        "attempts": [
            {"key": row["key"], "label": row["label"], **(row["details"] or {})}
            for row in await side_sql.get_side_gate_attempts(tournament_id, db, round_number=round_number)
            if row["key"] in keys and ((row["details"] or {}).get("failures") or (row["details"] or {}).get("parked"))
        ],
    }


def test_parts(plan_ids: list[str], vector: list[float], checkable: set[str], tail: set[str] = frozenset()) -> dict:
    """The test split's parts: {"checkable_mean", "checkable_n", "plain_mean", "plain_n", "tail_mean", "tail_n"} over the
    vector in the plan's question order (tail: the checkable questions whose primary rule is from the tail; a part
    without questions has mean None). ValueError when the vector and the plan differ in length."""
    if len(plan_ids) != len(vector):
        raise ValueError(f"the vector has {len(vector)} entries, the plan {len(plan_ids)} questions")
    out = {}
    for name, keep in (("checkable", True), ("plain", False)):
        values = [value for qid, value in zip(plan_ids, vector) if (qid in checkable) == keep]
        out[f"{name}_mean"] = sum(values) / len(values) if values else None
        out[f"{name}_n"] = len(values)
    values = [value for qid, value in zip(plan_ids, vector) if qid in tail]
    out["tail_mean"], out["tail_n"] = (sum(values) / len(values) if values else None), len(values)
    return out


def term_record(
    terms: tuple[ScoreTerm, ...],
    results: dict[str, dict],
    test_mean: float,
    parts: dict | None = None,
    test_n: int | None = None,
) -> dict:
    """The stored parts of one player: results maps a term's benchmark to {"accuracy": float | None, "error": str | None}
    and the set's fingerprint (FINGERPRINT_FIELDS, when the term has a result); parts (round 1): test_parts; test_n: the
    test split's question count (needed by a pooled term). A term's contribution is what it adds to the test mean."""
    entries = {}
    accuracies = {term.benchmark: results[term.benchmark].get("accuracy") for term in terms}
    items = {term.benchmark: results[term.benchmark].get("n_items") for term in terms if term.pooled}
    items = {name: int(n) for name, n in items.items() if n}
    for term in terms:
        result = results[term.benchmark]
        accuracy = accuracies[term.benchmark]
        contribution = round_score(test_mean, test_n, (term,), accuracies, items) - test_mean
        entries[term.benchmark] = {
            "accuracy": accuracy,
            "weight": term.weight,
            "constant": term.constant,
            "contribution": contribution,
            "error": result.get("error"),
        }
        if term.pooled:
            entries[term.benchmark].update(pooled=True, n_items=items.get(term.benchmark, term.items))
        if result.get("repo_fault"):
            entries[term.benchmark]["repo_fault"] = True
        entries[term.benchmark].update({name: result[name] for name in FINGERPRINT_FIELDS if result.get(name) is not None})
    combined = round_score(test_mean, test_n, terms, accuracies, items)
    record = {"test_mean": test_mean, "terms": entries, "term_total": combined - test_mean, "combined_score": combined}
    if test_n is not None:
        record["test_n"] = test_n
    if parts is not None:
        record["test_parts"] = parts
    return record


async def _term_result(tournament_id: str, round_number: int, repo: str, term: ScoreTerm, config) -> dict | None:
    """One player's one term: {"accuracy"} once it has a result, {"accuracy": None, "error", "repo_fault": True} once the
    evaluator charged the model's own failures GATE_EVAL_ATTEMPTS times; None while it runs, retries or is parked (call
    again): a failure on our side never gives a result."""
    run = await gates.run_round_gates(
        tournament_id, round_number, None, repo, config, benchmarks=(term.benchmark,), park=True, charge_repo=True
    )
    if run is None:
        return None
    row = run.per_benchmark.get(term.benchmark) or {}
    if row.get("repo_fault"):
        return {"accuracy": None, "error": str(row.get("error")), "repo_fault": True}
    if run.failed is not None or row.get("error") or row.get("challenger_mean") is None:
        # park mode does not close; anything else without a result is held, never counted
        logger.error(f"Side round {round_number} of {tournament_id}: {term.benchmark} of {repo} has no result: held ({row})")
        return None
    return {
        "accuracy": float(row["challenger_mean"]),
        "error": None,
        **{name: row[name] for name in FINGERPRINT_FIELDS if row.get(name) is not None},
    }


def zero_term_next_step(tournament_id: str, round_number: int, hotkey: str, week_one: bool = False) -> str:
    """What happens to a term counted 0 for the model's own failure, and what an operator can still do (the alert's tail).
    Rounds 1 and 2: cut on it; terms-retry --hotkey measures it again until the round is published. The final ranks the
    finalists on it in this same step. Week 1 the challenger's stored benchmark runs start in that step and the verdict
    follows as soon as they finish (no crown, no hold), and terms-retry is refused while a benchmark run is live and once a
    verdict is recorded: the 0 stands. From week 2 the verdict waits for the challenger's uplift and crown runs (and a crown
    hold): terms-retry --hotkey still works while no benchmark run is live and no verdict is recorded, and the final then
    ranks again on the new terms."""
    retry = (
        f"python -m ops.tools.side_tournament.final_operator terms-retry {tournament_id} --round {round_number} --hotkey {hotkey}"
    )
    if round_number != stages.SIDE_FINAL_ROUND_NUMBER:
        return f"The round is cut on it; to measure again before the round is published: {retry}"
    if week_one:
        return (
            "The final ranks the finalists on it now and, week 1 (no crown), the verdict follows the challenger's benchmark "
            "runs at once; a retry is refused while those runs are live and once the verdict is recorded: the 0 stands."
        )
    return (
        "The final ranks the finalists on it now; the verdict waits for the challenger's uplift and crown runs. Until the "
        f"verdict is recorded, and while no benchmark run of the tournament is live (final_operator show), {retry} "
        "measures it again and the final ranks again on the new terms; otherwise the 0 stands."
    )


async def run_terms_step(
    tournament_id: str,
    round_number: int,
    players: dict[str, str],
    test_means: dict[str, float],
    config,
    week_one: bool = False,
    test_parts: dict[str, dict] | None = None,
    test_sizes: dict[str, int] | None = None,
) -> bool:
    """One step of the round's term evals. players: hotkey -> its trained repo, every player with a test vector;
    test_means: hotkey -> its mean on the round's own test split (stored beside the terms). True once every player has its
    row; False while a term eval runs, retries or is parked (call again: the round is held). A round without terms is done
    at once. Every (player, term) without a result is started or polled at once. week_one (the final only): no champion
    yet, which the alert on a term counted 0 reads (zero_term_next_step). test_parts: hotkey -> its test_parts, stored
    beside the test mean. test_sizes: hotkey -> its test vector's length (a round with a pooled term needs it)."""
    terms = round_terms(round_number)
    if not terms:
        return True
    db = config.psql_db
    stored = await get_term_rows(tournament_id, round_number, db)
    todo = [hotkey for hotkey in sorted(players) if hotkey not in stored]
    if not todo:
        return True
    pairs = [(hotkey, term) for hotkey in todo for term in terms]
    found = await asyncio.gather(
        *(_term_result(tournament_id, round_number, players[hotkey], term, config) for hotkey, term in pairs),
        return_exceptions=True,
    )
    results: dict[str, dict[str, dict]] = {hotkey: {} for hotkey in todo}
    for (hotkey, term), result in zip(pairs, found):
        if isinstance(result, BaseException):
            logger.warning(
                f"Side round {round_number} of {tournament_id}: {term.benchmark} of {hotkey[:8]} cannot run yet: {result}"
            )
        elif result is not None:
            results[hotkey][term.benchmark] = result
    for hotkey in todo:
        if len(results[hotkey]) < len(terms):
            continue
        parts = (test_parts or {}).get(hotkey)
        size = (test_sizes or {}).get(hotkey)
        record = term_record(terms, results[hotkey], float(test_means.get(hotkey, 0.0)), parts, size)
        # never over a row written since this step read them (an operator's drop in another process): the drop stands
        await side_sql.insert_side_benchmark(
            tournament_id,
            hotkey,
            SCORE_TERMS_BENCHMARK,
            record["combined_score"],
            db,
            details=record,
            round_number=round_number,
            replace=False,
        )
        now_stored = (await get_term_rows(tournament_id, round_number, db)).get(hotkey)
        if now_stored is not None and now_stored.get(DROPPED_KEY):
            stored[hotkey] = now_stored
            continue
        stored[hotkey] = record
        failed = {name: entry["error"] for name, entry in record["terms"].items() if entry["error"]}
        if failed:
            shown = "; ".join(f"{name}: {why}" for name, why in failed.items())
            await gates.alert_operators(
                config,
                f"Cascade {tournament_id}: round {round_number} score term(s) of {hotkey} count 0: the evaluator charged "
                f"the model's own failure ({shown}). {zero_term_next_step(tournament_id, round_number, hotkey, week_one)}",
            )
    return all(hotkey in stored for hotkey in players)


# --- The round 1 winner's rule-cost audit (information only) ------------------------------------------------------------
# After round 1 is published its winner answers each ruled item of round 1 again, once plain and once with its rules
# (gates.build_rule_cost_set: the MCQ term's ruled items and round 1's checkable IF questions). rule_cost = P - A: the plain
# copies' answer rate minus the answer rate under the rules, on the same items. Stored in side_benchmarks (benchmark
# RULE_COST_BENCHMARK, round 1, the winner's hotkey) and published on the tournament details (dashboard.py). It is never a
# score term, never read by a cut or a ranking, and never holds the tournament: the driver runs one step of it per cycle
# beside the later rounds, a failure is logged and, once the gates' attempts run out (park False: no operator alert, no
# park), stored as missing.
RULE_COST_AUDIT_ENABLED = True  # decided 2027-01-02 (the paired-rules design's winner audit: on)
RULE_COST_BENCHMARK = gates.RULE_COST
RULE_COST_ROUND = stages.spec(stages.Stage.IF).round_number
RULE_COST_MEASURED = "measured"
RULE_COST_MISSING = "missing"
# A step that raises (not a failed eval: those are counted by the gates) this many times in one process stores the audit
# as missing, so a broken build is not retried for ever.
RULE_COST_MAX_STEP_ERRORS = 3
_RULE_COST_STEP_ERRORS: dict[str, int] = {}
RULE_COST_SET_FIELDS = ("seed", "set_hash", "n_items", "records_hash", "excluded_set_hash")


async def get_rule_cost(tournament_id: str, db) -> dict | None:
    """The stored audit of the round 1 winner: its details (status, rule_cost, plain_mean, ruled_answer_mean, n, se,
    parts, or error) with its hotkey; None while it is not stored."""
    rows = await side_sql.get_side_benchmarks(tournament_id, db, benchmark=RULE_COST_BENCHMARK, round_number=RULE_COST_ROUND)
    rows = [row for row in rows if row.get("benchmark", RULE_COST_BENCHMARK) == RULE_COST_BENCHMARK]
    if not rows:
        return None
    return {**dict(rows[0].get("details") or {}), "hotkey": rows[0]["hotkey"]}


async def _store_rule_cost(tournament_id: str, hotkey: str, record: dict, db) -> dict:
    score = record.get("rule_cost") if record.get("status") == RULE_COST_MEASURED else None
    await side_sql.insert_side_benchmark(
        tournament_id, hotkey, RULE_COST_BENCHMARK, float(score or 0.0), db, details=record, round_number=RULE_COST_ROUND,
        replace=False,
    )  # fmt: skip
    return {**record, "hotkey": hotkey}


async def run_rule_cost_step(tournament_id: str, hotkey: str, repo: str, config) -> dict | None:
    """One step of the audit of round 1's winner (hotkey, its trained repo): the stored record once there is one; None
    while it runs or retries. Never raises: every error is logged, and the tournament never waits on it. A step whose
    gates call raises RULE_COST_MAX_STEP_ERRORS times in a row stores the audit as missing; a database error reading or
    storing the record is only logged (the next cycle tries again)."""
    db = config.psql_db
    try:
        stored = await get_rule_cost(tournament_id, db)
    except Exception as error:  # noqa: BLE001 - information only
        logger.error(f"Cascade {tournament_id}: the rule-cost audit cannot be read: {type(error).__name__}: {error}")
        return None
    if stored is not None:
        return stored
    try:
        run = await gates.run_round_gates(
            tournament_id, RULE_COST_ROUND, None, repo, config, benchmarks=(RULE_COST_BENCHMARK,), park=False
        )
    except Exception as error:  # noqa: BLE001 - information only: logged, never holds the tournament
        errors = _RULE_COST_STEP_ERRORS[tournament_id] = _RULE_COST_STEP_ERRORS.get(tournament_id, 0) + 1
        logger.error(f"Cascade {tournament_id}: the rule-cost audit step failed ({errors}): {type(error).__name__}: {error}")
        if errors < RULE_COST_MAX_STEP_ERRORS:
            return None
        record = {"status": RULE_COST_MISSING, "repo": repo, "error": f"{type(error).__name__}: {error}"[:500]}
    else:
        _RULE_COST_STEP_ERRORS.pop(tournament_id, None)
        if run is None:
            return None
        row = run.per_benchmark.get(RULE_COST_BENCHMARK) or {}
        if row.get("rule_cost"):
            record = {"status": RULE_COST_MEASURED, "repo": repo, **row["rule_cost"]}
            record.update({name: row[name] for name in RULE_COST_SET_FIELDS if row.get(name) is not None})
        else:
            error = row.get("error") or run.closed_reason() or "no result"
            logger.error(f"Cascade {tournament_id}: the round 1 winner's rule-cost audit has no result: {error}")
            record = {"status": RULE_COST_MISSING, "repo": repo, "error": str(error)[:500]}
    try:
        return await _store_rule_cost(tournament_id, hotkey, record, db)
    except Exception as error:  # noqa: BLE001
        logger.error(f"Cascade {tournament_id}: the rule-cost audit could not be stored: {type(error).__name__}: {error}")
        return None
