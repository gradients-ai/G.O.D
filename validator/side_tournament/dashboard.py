"""The Cascade block of the tournament details endpoint: each round's entrants, scores and outcome, the final's crown and the
prize, read from the side tournament tables. The page that shows it computes nothing, so every number it needs is here.

Served: hotkeys, round scores (the test mean plus the score terms: round 1 the mean over its 750 questions) and ranks (the
cut's: advance.rank), advancement, entry rejection (a flag, never
its reason), round outcomes, round 1's rule cost (the winner's audit, round_terms.run_rule_cost_step: the costs and
counts, never its plain or ruled means; information only), the
crown's per-benchmark outcome and lead over the boss, the verdict and the paid places. Never served: answers urls or object
keys, pool ids, per-question or per-item scores, copy check, code review, gate detail or the candidates tried.

Round shape: round 1 IF, round 2 maths, the code final (round 4), then the crown of the final's challenger against the
boss's stored benchmark scores. The boss does not play a round, so a round has no head-to-head against it."""

import json
import math

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.side_tournament_dashboard as dashboard_sql
from validator.db.database import PSQLDB
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.constants import EMISSION_CASCADE_SHARE
from validator.side_tournament import stages
from validator.tournament.constants import CROWN_MAX_NON_WINS
from validator.tournament.models import CascadeCrownComparison
from validator.tournament.models import CascadeDetails
from validator.tournament.models import CascadeFinal
from validator.tournament.models import CascadePayout
from validator.tournament.models import CascadePrize
from validator.tournament.models import CascadePrizePlace
from validator.tournament.models import CascadeRuleCost
from validator.tournament.models import CascadeRuleCostPart
from validator.tournament.models import CascadeStage
from validator.tournament.models import CascadeStageEntrant
from validator.tournament.models import CascadeStartModel
from validator.tournament.models import CascadeTournamentData
from validator.tournament.models import HeadToHeadOutcome
from validator.tournament.models import TournamentData


BOSS_HOTKEY = EMISSION_BURN_HOTKEY  # final.BOSS_HOTKEY: the boss's participant row, never an entrant here

BENCHMARK_LABELS = {
    "ifeval": "IFEval",
    "maths": "Maths",
    "beyond_aime": "BeyondAIME",
    "lcb": "LiveCodeBench",
    "mmlu_pro": "MMLU-Pro",
    "tb2": "Terminal-Bench 2",
    "ifbench": "IFBench",
    "gpqa_diamond": "GPQA-Diamond",
}

# The crown's outcomes (HeadToHeadOutcome) as the page shows them: a non-win within the allowance is a tie, beyond it a loss.
CROWN_OUTCOMES = {
    HeadToHeadOutcome.WIN: "win",
    HeadToHeadOutcome.WITHIN_SMALLER: "tie",
    HeadToHeadOutcome.WITHIN_LARGER: "tie",
    HeadToHeadOutcome.BEYOND: "loss",
}


def _json(value) -> dict:
    if isinstance(value, str):
        value = json.loads(value)
    return value if isinstance(value, dict) else {}


def _entrants(
    hotkeys: list[str], scores: dict[str, float], advanced: set[str], rejected: set[str], ranking: list[str] | None = None
) -> list[CascadeStageEntrant]:
    """Scored entrants best first (rank 1 the best score; ties as the cut breaks them, ranking: advance.rank), then the
    unscored by hotkey. The boss plays no round, so it is never listed."""
    seen = [h for h in dict.fromkeys(hotkeys) if h != BOSS_HOTKEY]
    order = {h: i for i, h in enumerate(ranking or [])}
    scored = sorted((h for h in seen if h in scores), key=lambda h: (-scores[h], order.get(h, len(order)), h))
    unscored = sorted(h for h in seen if h not in scores)

    def entrant(h: str, **ranked) -> CascadeStageEntrant:
        return CascadeStageEntrant(hotkey=h, advanced=h in advanced, rejected=h in rejected, **ranked)

    return [entrant(h, score=scores[h], rank=i) for i, h in enumerate(scored, start=1)] + [entrant(h) for h in unscored]


def _stage(
    item: stages.StageSpec,
    result: dict | None,
    players: list[str],
    scores: dict[str, float],
    n_questions: int | None,
    rejected: set[str],
    verdict: dict | None,
    ranking: list[str] | None = None,
) -> CascadeStage:
    advanced = set((result or {}).get("advanced_hotkeys") or [])
    published_at = (result or {}).get("published_at")
    if item.is_final and verdict is not None:
        published_at = published_at or verdict.get("created_at")
    status = "pending" if result is None and published_at is None else ("published" if published_at else "active")
    start = None
    if result is not None and result.get("start_model_repo"):
        start = CascadeStartModel(repo=result["start_model_repo"], revision=result.get("start_model_revision"))
    return CascadeStage(
        round_number=item.round_number,
        stage=item.stage.value,
        status=status,
        published_at=published_at,
        n_questions=n_questions,
        start_model=start,
        entrants=_entrants(players + list(scores), scores, advanced, rejected, ranking),
        winner_hotkey=(result or {}).get("winner_hotkey"),
        carried_forward=bool((result or {}).get("carried_forward")),
        gates_passed=(result or {}).get("gates_passed"),
    )


def _finite(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _rule_cost(stage: CascadeStage, stored: dict | None, played_out: bool) -> CascadeRuleCost | None:
    """Round 1's rule-cost audit (round_terms.get_rule_cost) as served: the costs and their counts only, never the plain
    or ruled means themselves. None before round 1 is published with a winner; pending while it runs; missing when it was
    stored as missing, or the tournament was played out without it."""
    if stored is None:
        if stage.status != "published" or not stage.winner_hotkey:
            return None
        return CascadeRuleCost(status="missing" if played_out else "pending", hotkey=stage.winner_hotkey)
    if stored.get("status") != "measured":
        return CascadeRuleCost(status="missing", hotkey=stored.get("hotkey"))
    parts = {
        str(name): CascadeRuleCostPart(
            rule_cost=_finite(part.get("rule_cost")), se=_finite(part.get("se")), n_items=int(part.get("n") or 0)
        )
        for name, part in (stored.get("parts") or {}).items()
        if isinstance(part, dict)
    }
    return CascadeRuleCost(
        status="measured",
        hotkey=stored.get("hotkey"),
        rule_cost=_finite(stored.get("rule_cost")),
        se=_finite(stored.get("se")),
        n_items=int(stored.get("n") or 0),
        parts=parts,
    )


def _crown_benchmarks() -> tuple[str, ...]:
    from validator.side_tournament import gates

    return gates.boss_benchmarks(stages.SIDE_FINAL_ROUND_NUMBER)


def _comparison(name: str, row: dict) -> CascadeCrownComparison:
    """A stored crown row (gates.crown_record); an outcome it does not name is a loss, as the crown rule reads it. A
    benchmark without a result (gates.CROWN_NOT_RUN) is not_run: it ruled the crown out."""
    if row.get("outcome") == "not_run":  # gates.CROWN_NOT_RUN
        return CascadeCrownComparison(benchmark=name, label=BENCHMARK_LABELS.get(name, name), outcome="not_run")
    try:
        crown_outcome = HeadToHeadOutcome(row.get("outcome"))
    except ValueError:
        crown_outcome = HeadToHeadOutcome.BEYOND
    delta = row.get("improvement")
    return CascadeCrownComparison(
        benchmark=name,
        label=BENCHMARK_LABELS.get(name, name),
        delta=delta if isinstance(delta, (int, float)) and math.isfinite(delta) else None,
        lower_bound=row.get("lower_bound"),
        outcome=CROWN_OUTCOMES[crown_outcome],
        crown_outcome=crown_outcome,
    )


def _final(final_stage: CascadeStage, candidates: list[dict], verdict: dict | None, week_one: bool, runner_up: str | None):
    """The final: its challenger (the candidate whose checks ran, else the best final score), the crown's per-benchmark
    outcomes (pending until it runs; none in week 1, where there is no boss to compare with) and the verdict."""
    checked = [c for c in candidates if c.get("gates_passed") is not None]
    scored = [e.hotkey for e in final_stage.entrants if e.score is not None]
    challenger = (checked or candidates or [None])[0]
    challenger_hotkey = challenger["hotkey"] if challenger else (scored[0] if scored else None)
    if challenger_hotkey is None and final_stage.entrants:
        challenger_hotkey = final_stage.entrants[0].hotkey
    others = [e.hotkey for e in final_stage.entrants if e.hotkey != challenger_hotkey]
    runner_up = others[0] if others else (runner_up if runner_up != challenger_hotkey else None)

    gate_view = _json(challenger.get("gates")) if challenger else {}
    crown = gate_view.get("crown") or {}
    comparisons = [_comparison(name, row) for name, row in (crown.get("benchmarks") or {}).items()]
    if not comparisons and not week_one and verdict is None:
        comparisons = [
            CascadeCrownComparison(benchmark=name, label=BENCHMARK_LABELS.get(name, name), outcome="pending")
            for name in _crown_benchmarks()
        ]

    if verdict is None:
        outcome = "pending"
    elif verdict.get("week_one"):
        outcome = "week_one"
    elif verdict.get("boss_holds"):
        outcome = "boss_holds"
    else:
        outcome = "crowned"
    of = len(comparisons)
    return CascadeFinal(
        challenger_hotkey=challenger_hotkey,
        runner_up_hotkey=runner_up,
        comparisons=comparisons,
        wins=sum(c.outcome == "win" for c in comparisons),
        needed=max(of - CROWN_MAX_NON_WINS, 0) if of else None,
        of=of,
        verdict=outcome,
        verdict_text=(verdict or {}).get("verdict_text"),
        champion_hotkey=(verdict or {}).get("champion_hotkey"),
    )


def _prize(tournament: TournamentData, payouts: list[dict], verdict: dict | None) -> CascadePrize:
    """The paid places from the verdict's payout rows (each row's amount is its place share times the Cascade share), and
    the fraction of miner emissions the weight setter pays for them (0 when it burns the pool)."""
    from validator.scoring.tournaments import get_cascade_tournament_weights_from_data
    from validator.side_tournament.final import SIDE_PLACE_SHARES
    from validator.side_tournament.final import SIDE_SECOND_PLACE_WIN_BONUS

    places = []
    for row in payouts:
        share = row["amount"] / EMISSION_CASCADE_SHARE if EMISSION_CASCADE_SHARE else 0.0
        bonus = 0
        if row["place"] == 2 and share > SIDE_PLACE_SHARES[1]:
            bonus = round((share - SIDE_PLACE_SHARES[1]) / SIDE_SECOND_PLACE_WIN_BONUS)
        places.append(CascadePrizePlace(position=row["place"], hotkey=row["hotkey"], share=share, bonus_wins=bonus))
    of_total = None
    if verdict is not None:
        data = CascadeTournamentData(
            tournament_id=tournament.tournament_id,
            created_at=getattr(tournament, "created_at", None),
            payouts=[CascadePayout(place=r["place"], hotkey=r["hotkey"], amount=r["amount"]) for r in payouts],
        )
        of_total = sum(get_cascade_tournament_weights_from_data(data).values()) * EMISSION_CASCADE_SHARE
    return CascadePrize(emission_share=EMISSION_CASCADE_SHARE, final=verdict is not None, places=places, of_total=of_total)


async def cascade_details(tournament: TournamentData, psql_db: PSQLDB) -> CascadeDetails:
    tid = tournament.tournament_id
    submissions = await side_sql.get_side_submissions(tid, psql_db)
    results = {int(r["round_number"]): r for r in await side_sql.get_side_round_results(tid, psql_db)}
    score_rows = await dashboard_sql.get_side_round_scores(tid, psql_db)
    counts = await dashboard_sql.get_side_round_question_counts(tid, psql_db)
    candidates = await side_sql.get_side_final_candidates(tid, psql_db)
    verdict = await side_sql.get_side_final_verdict(tid, psql_db)
    payouts = await side_sql.get_side_payouts(tid, psql_db)
    previous = await side_sql.get_previous_side_champion(tid, psql_db)

    scores: dict[int, dict[str, float]] = {}
    for row in score_rows:
        if row["n"]:
            scores.setdefault(int(row["round_number"]), {})[row["hotkey"]] = float(row["total"]) / int(row["n"])
    from validator.side_tournament import advance
    from validator.side_tournament import round_cut  # imports the gates
    from validator.side_tournament import round_terms

    rankings: dict[int, list[str]] = {}
    for round_number, by_hotkey in scores.items():  # a round's score is its test mean plus the model's term total
        totals = await round_terms.term_totals(tid, round_number, psql_db)
        test_means = dict(by_hotkey)
        for hotkey in by_hotkey:
            by_hotkey[hotkey] += totals.get(hotkey, 0.0)
        seed = await round_cut.tie_seed(tid, stages.stage_of_round(round_number), psql_db)
        rankings[round_number] = advance.rank(by_hotkey, test_means, seed)
    # round 1's questions: its IF test split and its pooled MCQ items
    counts = {n: count + round_cut.pooled_items(n) for n, count in counts.items()}
    rejected = {s["hotkey"] for s in submissions if s.get("rejected_at") is not None or s.get("rejected_reason")}

    out_stages: list[CascadeStage] = []
    players = [s["hotkey"] for s in submissions]
    for item in stages.CASCADE:
        n = item.round_number
        round_players = list(players)
        if item.is_final:
            round_players += [c["hotkey"] for c in candidates]
        stage = _stage(item, results.get(n), round_players, scores.get(n, {}), counts.get(n), rejected, verdict, rankings.get(n))
        out_stages.append(stage)
        result = results.get(n)
        # the next round's players: this round's advancers once it is published
        players = list((result or {}).get("advanced_hotkeys") or []) if result and result.get("published_at") else []

    first = next((s for s in out_stages if s.round_number == round_terms.RULE_COST_ROUND), None)
    if first is not None:
        first.rule_cost = _rule_cost(first, await round_terms.get_rule_cost(tid, psql_db), verdict is not None)

    week_one = bool(verdict["week_one"]) if verdict is not None else previous is None
    r2 = results.get(stages.spec(stages.Stage.MATHS).round_number) or {}
    advanced_r2 = [h for h in (r2.get("advanced_hotkeys") or []) if h != BOSS_HOTKEY]
    final_stage = out_stages[-1]
    final = _final(final_stage, candidates, verdict, week_one, advanced_r2[1] if len(advanced_r2) > 1 else None)
    if final_stage.status == "published" and final_stage.winner_hotkey is None and verdict is not None:
        final_stage.winner_hotkey = verdict.get("winner_hotkey")
    return CascadeDetails(
        week_one=week_one,
        boss_hotkey=None if previous is None else previous.get("champion_hotkey"),
        boss_tournament_id=None if previous is None else previous.get("champion_tournament_id"),
        stages=out_stages,
        final=final,
        prize=_prize(tournament, payouts, verdict),
    )
