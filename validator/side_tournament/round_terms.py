"""The score terms of a Cascade round, evaluated and stored per model (WanderingWeights, 2027-01-02; the rule, the weights and
their caps are in score_terms.py).

run_terms_step is one driver step between a round's evals and its cut (driver step "r{n}-terms"; the final calls it for its
finalists before ranking them). Every player of the round with a test vector needs its term evals: round 1 every entrant
(no cap), round 2 up to 9, the final 3, all at once. A term is one benchmark (stages.StageSpec.score_terms) evaluated for the
player's trained repo alone (gates.run_round_gates with no reference: the challenger-only run, its challenger_mean is the
accuracy), as a background run (benchmark_jobs), so every (player, term) runs in parallel. A player's repo that is not full
weights has no test vector (its eval fails), so it has no terms and is not a player here.

Storage: once every term of a player has a result, one side_benchmarks row (benchmark SCORE_TERMS_BENCHMARK, round, hotkey)
holds the player's own parts, so the weights can be calibrated again: details carry the test mean (the round's own test
split), each term's accuracy, weight and constant, the term total c and the combined score (test mean + c); the row's score
is the combined score. The cut and the winner read the totals (term_totals).

A term whose eval fails closed after GATE_EVAL_ATTEMPTS tries (gates.record_failure, park False: a set that cannot be
built, or a model whose eval failed every time) counts 0 for that player. The reason is stored in the term's entry and the
operators are alerted once, when the row is written. Restart-safe: everything is read from the database, a player with a
row is never evaluated again, and a player's unfinished term evals go on from the gates' attempt rows.
"""

import asyncio

import validator.db.sql.side_tournament as side_sql
from core.logging import get_logger
from validator.side_tournament import gates
from validator.side_tournament import stages
from validator.side_tournament.score_terms import ScoreTerm
from validator.side_tournament.score_terms import combined_score
from validator.side_tournament.score_terms import term_total


logger = get_logger(__name__)

SCORE_TERMS_BENCHMARK = "score_terms"  # side_benchmarks: one row per (round, hotkey)


def round_terms(round_number: int) -> tuple[ScoreTerm, ...]:
    """The score terms of a cascade round: its stage's score_terms."""
    return tuple(stages.spec(stages.stage_of_round(round_number)).score_terms)


async def get_term_rows(tournament_id: str, round_number: int, db) -> dict[str, dict]:
    """hotkey -> the stored details of its score row (test_mean, terms, term_total, combined_score) in the round."""
    rows = await side_sql.get_side_benchmarks(tournament_id, db, benchmark=SCORE_TERMS_BENCHMARK, round_number=round_number)
    return {row["hotkey"]: dict(row.get("details") or {}) for row in rows}


async def term_totals(tournament_id: str, round_number: int, db) -> dict[str, float]:
    """hotkey -> its term total c (sum of weight x accuracy), for the players whose terms are stored; the cut adds it to the
    player's per-question test vector (score_terms.shift_vectors)."""
    return {
        hotkey: float(details.get("term_total") or 0.0)
        for hotkey, details in (await get_term_rows(tournament_id, round_number, db)).items()
    }


def term_record(terms: tuple[ScoreTerm, ...], results: dict[str, dict], test_mean: float) -> dict:
    """The stored parts of one player: results maps a term's benchmark to {"accuracy": float | None, "error": str | None}."""
    entries = {}
    accuracies = {}
    for term in terms:
        result = results[term.benchmark]
        accuracy = result.get("accuracy")
        accuracies[term.benchmark] = accuracy
        entries[term.benchmark] = {
            "accuracy": accuracy,
            "weight": term.weight,
            "constant": term.constant,
            "contribution": term.weight * float(accuracy or 0.0),
            "error": result.get("error"),
        }
    total = term_total(terms, accuracies)
    return {"test_mean": test_mean, "terms": entries, "term_total": total, "combined_score": combined_score(test_mean, total)}


async def _term_result(tournament_id: str, round_number: int, repo: str, term: ScoreTerm, config) -> dict | None:
    """One player's one term: {"accuracy"} or {"accuracy": None, "error"} once it has a result or failed closed; None while it
    runs (call again)."""
    run = await gates.run_round_gates(tournament_id, round_number, None, repo, config, benchmarks=(term.benchmark,))
    if run is None:
        return None
    row = run.per_benchmark.get(term.benchmark) or {}
    if run.failed is not None or row.get("error") or row.get("challenger_mean") is None:
        return {"accuracy": None, "error": run.closed_reason() or str(row.get("error") or "no result")}
    return {"accuracy": float(row["challenger_mean"]), "error": None}


async def run_terms_step(
    tournament_id: str,
    round_number: int,
    players: dict[str, str],
    test_means: dict[str, float],
    config,
) -> bool:
    """One step of the round's term evals. players: hotkey -> its trained repo, every player with a test vector;
    test_means: hotkey -> its mean on the round's own test split (stored beside the terms). True once every player has its
    row; False while a term eval runs or waits (call again). A round without terms is done at once. Every (player, term)
    without a result is started or polled at once."""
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
        record = term_record(terms, results[hotkey], float(test_means.get(hotkey, 0.0)))
        await side_sql.insert_side_benchmark(
            tournament_id, hotkey, SCORE_TERMS_BENCHMARK, record["combined_score"], db, details=record, round_number=round_number
        )
        stored[hotkey] = record
        failed = {name: entry["error"] for name, entry in record["terms"].items() if entry["error"]}
        if failed:
            shown = "; ".join(f"{name}: {why}" for name, why in failed.items())
            await gates.alert_operators(
                config,
                f"Cascade {tournament_id}: round {round_number} score term(s) of {hotkey} failed closed and count 0 ({shown}).",
            )
    return all(hotkey in stored for hotkey in players)
