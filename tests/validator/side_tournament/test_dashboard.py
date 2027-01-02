import json
from datetime import datetime
from datetime import timezone
from unittest.mock import AsyncMock

import pytest

from validator.scoring.constants import EMISSION_CASCADE_SHARE
from validator.side_tournament import dashboard
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentDetailsResponse
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TournamentType


TID = "tourn_cascade_20270125"
WHEN = datetime(2027, 1, 26, tzinfo=timezone.utc)
TOURNAMENT = TournamentData(
    tournament_id=TID, tournament_type=TournamentType.CASCADE, status=TournamentStatus.COMPLETED, created_at=WHEN
)


def _result(n, stage, advanced=None, winner=None, published=True, **extra):
    return {
        "round_number": n,
        "stage": stage,
        "start_model_repo": f"start-{n}",
        "start_model_revision": None,
        "winner_hotkey": winner,
        "winner_repo": f"repo-{winner}" if winner else None,
        "carried_forward": winner is None and published,
        "advanced_hotkeys": advanced,
        "gates_passed": True if published else None,
        "gates": {"secret": "gate detail"},
        "candidates_tried": [{"hotkey": "a", "why": "private"}],
        "published_at": WHEN if published else None,
        **extra,
    }


def _patch(monkeypatch, *, submissions, results, scores, counts, candidates, verdict, payouts, previous, terms=()):
    sql = dashboard.side_sql

    async def benchmarks(tid, db, benchmark=None, round_number=None):  # the score_terms and rule_cost rows
        return [
            dict(r) for r in terms
            if (benchmark is None or r.get("benchmark", "score_terms") == benchmark)
            and (round_number is None or r.get("round_number") == round_number)
        ]  # fmt: skip

    monkeypatch.setattr(sql, "get_side_benchmarks", benchmarks)
    monkeypatch.setattr(sql, "get_side_submissions", AsyncMock(return_value=submissions))
    monkeypatch.setattr(sql, "get_side_round_results", AsyncMock(return_value=results))
    monkeypatch.setattr(sql, "get_side_final_candidates", AsyncMock(return_value=candidates))
    monkeypatch.setattr(sql, "get_side_final_verdict", AsyncMock(return_value=verdict))
    monkeypatch.setattr(sql, "get_side_payouts", AsyncMock(return_value=payouts))
    monkeypatch.setattr(sql, "get_previous_side_champion", AsyncMock(return_value=previous))
    monkeypatch.setattr(sql, "get_side_pool", AsyncMock(return_value=[{"seed": "week-seed"}]))  # the tie draw's seed
    monkeypatch.setattr(dashboard.dashboard_sql, "get_side_round_scores", AsyncMock(return_value=scores))
    monkeypatch.setattr(dashboard.dashboard_sql, "get_side_round_question_counts", AsyncMock(return_value=counts))


def _sub(hotkey, rejected=False):
    return {
        "hotkey": hotkey,
        "answers_url": "https://secret/answers",
        "answers_object_key": "secret-key",
        "rejected_reason": "copy check" if rejected else None,
        "rejected_at": WHEN if rejected else None,
    }


CROWN = {
    "passed": True,
    "reason": "crown: crowned",
    "heldout_uplifts": {"heldout:if": 0.01},
    "crown": {
        "crowned": True,
        "benchmarks": {
            "ifeval": {"outcome": "win", "improvement": 0.021, "deficit": 0.0, "reason": "r"},
            "maths": {"outcome": "within_smaller", "improvement": 0.004, "deficit": 0.0, "reason": "r"},
            "lcb": {"outcome": "within_larger", "improvement": -0.002, "deficit": 0.002, "reason": "r"},
        },
    },
}


@pytest.mark.asyncio
async def test_a_crowned_week_shows_every_stage_the_crown_and_the_prize(monkeypatch):
    _patch(
        monkeypatch,
        submissions=[_sub("a"), _sub("b"), _sub("c"), _sub("d", rejected=True)],
        results=[
            _result(1, "if", advanced=["a", "b", "c"], winner="a"),
            _result(2, "maths", advanced=["a", "b"], winner="b"),
            _result(4, "code", published=False),
        ],
        scores=[
            {"round_number": 1, "hotkey": "a", "total": 400.0, "n": 500},
            {"round_number": 1, "hotkey": "b", "total": 350.0, "n": 500},
            {"round_number": 1, "hotkey": "c", "total": 300.0, "n": 500},
            {"round_number": 2, "hotkey": "a", "total": 250.0, "n": 1000},
            {"round_number": 2, "hotkey": "b", "total": 600.0, "n": 1000},
            {"round_number": 2, "hotkey": "c", "total": 0.0, "n": 0},
            {"round_number": 4, "hotkey": "b", "total": 200.0, "n": 500},
            {"round_number": 4, "hotkey": "a", "total": 100.0, "n": 500},
        ],
        counts={1: 300, 2: 1000, 4: 500},  # round 1: the IF split, the 450 MCQ items on top
        candidates=[{"hotkey": "b", "repo": "m-b", "gates_passed": True, "gates": json.dumps(CROWN)}],
        verdict={
            "winner_hotkey": "b",
            "boss_holds": False,
            "week_one": False,
            "verdict_text": "Winner: b.",
            "champion_hotkey": "b",
            "champion_tournament_id": TID,
            "created_at": WHEN,
        },
        payouts=[
            {"place": 1, "hotkey": "b", "amount": 0.95 * EMISSION_CASCADE_SHARE},
            {"place": 2, "hotkey": "z", "amount": 0.05 * EMISSION_CASCADE_SHARE},
        ],
        previous={"champion_hotkey": "z", "champion_tournament_id": "tourn_prev"},
    )
    block = await dashboard.cascade_details(TOURNAMENT, None)

    assert block.week_one is False
    assert (block.boss_hotkey, block.boss_tournament_id) == ("z", "tourn_prev")
    r1, r2, final_stage = block.stages
    assert [(s.round_number, s.stage, s.status) for s in block.stages] == [
        (1, "if", "published"),
        (2, "maths", "published"),
        (4, "code", "published"),
    ]
    assert [(e.hotkey, e.rank, e.advanced, e.rejected) for e in r1.entrants] == [
        ("a", 1, True, False),
        ("b", 2, True, False),
        ("c", 3, True, False),
        ("d", None, False, True),
    ]
    assert r1.entrants[0].score == pytest.approx(0.8)
    assert r1.n_questions == 750 and r1.start_model.repo == "start-1" and r1.winner_hotkey == "a"
    assert [(e.hotkey, e.rank) for e in r2.entrants] == [("b", 1), ("a", 2), ("c", None)]
    assert r2.n_questions == 1000
    assert [e.hotkey for e in final_stage.entrants] == ["b", "a"]
    assert final_stage.winner_hotkey == "b"

    final = block.final
    assert (final.challenger_hotkey, final.runner_up_hotkey) == ("b", "a")
    assert [(c.benchmark, c.label, c.outcome, c.crown_outcome.value) for c in final.comparisons] == [
        ("ifeval", "IFEval", "win", "win"),
        ("maths", "Maths", "tie", "within_smaller"),
        ("lcb", "LiveCodeBench", "tie", "within_larger"),
    ]
    assert final.comparisons[0].delta == pytest.approx(0.021)
    assert all(c.challenger_score is None and c.boss_score is None for c in final.comparisons)
    assert (final.wins, final.needed, final.of) == (1, 1, 3)
    assert final.verdict == "crowned" and final.champion_hotkey == "b"

    prize = block.prize
    assert prize.final is True and prize.emission_share == EMISSION_CASCADE_SHARE
    assert [(p.position, p.hotkey, round(p.share, 6), p.bonus_wins) for p in prize.places] == [
        (1, "b", 0.95, 0),
        (2, "z", 0.05, 0),
    ]
    assert prize.of_total == pytest.approx(EMISSION_CASCADE_SHARE)

    text = block.model_dump_json()
    for private in ("secret", "gate detail", "private", "uplifts", "copy check", "m-b", "vs_boss", "regression"):
        assert private not in text
    assert not any(e.hotkey == dashboard.BOSS_HOTKEY for s in block.stages for e in s.entrants)


@pytest.mark.asyncio
async def test_a_crown_benchmark_beyond_the_allowance_is_a_loss_and_an_unmeasured_lead_is_null(monkeypatch):
    crown = {"crown": {"benchmarks": {
        "tb2": {"outcome": "beyond", "improvement": None, "deficit": float("inf"), "reason": "no valid challenger result"},
        "gpqa_diamond": {"outcome": "win", "improvement": 0.05, "lower_bound": 0.01, "deficit": 0.0},
        "mmlu_pro": {"outcome": "something new", "improvement": float("-inf")},
        "ifbench": {"outcome": "not_run", "improvement": None, "deficit": None, "reason": "the eval failed 3 times"},
    }}}  # fmt: skip
    _patch(
        monkeypatch,
        submissions=[_sub("a")],
        results=[],
        scores=[],
        counts={},
        candidates=[{"hotkey": "a", "gates_passed": False, "gates": crown}],
        verdict=None,
        payouts=[],
        previous={"champion_hotkey": "z", "champion_tournament_id": "tourn_prev"},
    )
    comparisons = {c.benchmark: c for c in (await dashboard.cascade_details(TOURNAMENT, None)).final.comparisons}
    assert (comparisons["tb2"].outcome, comparisons["tb2"].delta) == ("loss", None)
    assert (comparisons["gpqa_diamond"].outcome, comparisons["gpqa_diamond"].lower_bound) == ("win", 0.01)
    assert (comparisons["mmlu_pro"].outcome, comparisons["mmlu_pro"].delta) == ("loss", None)
    assert comparisons["tb2"].label == "Terminal-Bench 2"
    # a benchmark without a result (gates.CROWN_NOT_RUN) is shown as not run, not as a head-to-head it lost
    assert (comparisons["ifbench"].outcome, comparisons["ifbench"].crown_outcome) == ("not_run", None)
    assert comparisons["ifbench"].label == "IFBench"


@pytest.mark.asyncio
async def test_a_boss_row_with_a_round_score_is_never_listed(monkeypatch):
    _patch(
        monkeypatch,
        submissions=[_sub("a")],
        results=[_result(1, "if", advanced=["a"], winner="a")],
        scores=[
            {"round_number": 1, "hotkey": dashboard.BOSS_HOTKEY, "total": 100.0, "n": 500},
            {"round_number": 1, "hotkey": "a", "total": 300.0, "n": 500},
        ],
        counts={1: 500},
        candidates=[],
        verdict=None,
        payouts=[],
        previous={"champion_hotkey": "z", "champion_tournament_id": "tourn_prev"},
    )
    r1 = (await dashboard.cascade_details(TOURNAMENT, None)).stages[0]
    assert [(e.hotkey, e.rank) for e in r1.entrants] == [("a", 1)]


@pytest.mark.asyncio
async def test_a_boss_that_holds_pays_the_challenger_its_bonus_wins(monkeypatch):
    _patch(
        monkeypatch,
        submissions=[_sub("a")],
        results=[],
        scores=[],
        counts={},
        candidates=[],
        verdict={"winner_hotkey": None, "boss_holds": True, "week_one": False, "verdict_text": "The boss holds.",
                 "champion_hotkey": "z", "created_at": WHEN},
        payouts=[
            {"place": 1, "hotkey": "z", "amount": 0.85 * EMISSION_CASCADE_SHARE},
            {"place": 2, "hotkey": "a", "amount": 0.15 * EMISSION_CASCADE_SHARE},
        ],
        previous={"champion_hotkey": "z", "champion_tournament_id": "tourn_prev"},
    )  # fmt: skip
    block = await dashboard.cascade_details(TOURNAMENT, None)
    assert block.final.verdict == "boss_holds"
    assert block.final.comparisons == []
    assert [(p.position, p.bonus_wins) for p in block.prize.places] == [(1, 0), (2, 2)]


@pytest.mark.asyncio
async def test_before_any_round_every_stage_is_pending_and_the_crown_lists_its_benchmarks(monkeypatch):
    _patch(
        monkeypatch,
        submissions=[_sub("a"), _sub("b")],
        results=[],
        scores=[],
        counts={},
        candidates=[],
        verdict=None,
        payouts=[],
        previous={"champion_hotkey": "z", "champion_tournament_id": "tourn_prev"},
    )
    block = await dashboard.cascade_details(TOURNAMENT, None)
    assert [s.status for s in block.stages] == ["pending", "pending", "pending"]
    assert [e.hotkey for e in block.stages[0].entrants] == ["a", "b"]
    assert block.stages[1].entrants == [] and block.stages[2].entrants == []
    assert block.final.verdict == "pending"
    assert block.final.comparisons and {c.outcome for c in block.final.comparisons} == {"pending"}
    assert block.final.wins == 0 and block.final.of == len(block.final.comparisons)
    assert block.prize.final is False and block.prize.places == [] and block.prize.of_total is None


@pytest.mark.asyncio
async def test_week_one_has_no_boss_and_no_crown(monkeypatch):
    _patch(
        monkeypatch,
        submissions=[_sub("a")],
        results=[_result(1, "if", advanced=["a"], winner="a"), _result(2, "maths", advanced=["a"], winner="a")],
        scores=[],
        counts={},
        candidates=[],
        verdict=None,
        payouts=[],
        previous=None,
    )
    block = await dashboard.cascade_details(TOURNAMENT, None)
    assert block.week_one is True and block.boss_hotkey is None
    assert block.final.comparisons == [] and block.final.needed is None
    assert block.stages[2].status == "pending"
    assert [e.hotkey for e in block.stages[2].entrants] == ["a"]


def test_the_details_response_carries_the_cascade_block():
    fields = TournamentDetailsResponse.model_fields
    assert "cascade" in fields and fields["cascade"].default is None


@pytest.mark.asyncio
async def test_a_round_score_is_the_test_mean_plus_the_score_terms(monkeypatch):
    rows = [
        {"hotkey": "a", "round_number": 1, "benchmark": "score_terms", "details": {"term_total": 0.02}},
        {"hotkey": "b", "round_number": 1, "benchmark": "score_terms", "details": {"term_total": 0.20}},
    ]
    _patch(
        monkeypatch,
        submissions=[_sub("a"), _sub("b")],
        results=[_result(1, "if", advanced=["a", "b"], winner="b")],
        scores=[
            {"round_number": 1, "hotkey": "a", "total": 300.0, "n": 500},  # 0.60 on the test split
            {"round_number": 1, "hotkey": "b", "total": 250.0, "n": 500},  # 0.50
        ],
        counts={1: 500},
        candidates=[],
        verdict=None,
        payouts=[],
        previous=None,
        terms=rows,
    )
    r1 = (await dashboard.cascade_details(TOURNAMENT, None)).stages[0]
    assert [(e.hotkey, e.rank) for e in r1.entrants] == [("b", 1), ("a", 2)]  # the terms reorder the test ranking
    assert r1.entrants[0].score == pytest.approx(0.70) and r1.entrants[1].score == pytest.approx(0.62)


RULE_COST_ROW = {
    "hotkey": "b",
    "round_number": 1,
    "benchmark": "rule_cost",
    "details": {
        "status": "measured", "repo": "repo-b", "n": 375, "plain_mean": 0.71, "ruled_answer_mean": 0.69,
        "rule_cost": 0.02, "se": 0.011,
        "parts": {"mcq": {"n": 225, "plain_mean": 0.6, "ruled_answer_mean": 0.57, "rule_cost": 0.03, "se": 0.014},
                  "checkable": {"n": 150, "plain_mean": 0.9, "ruled_answer_mean": 0.9, "rule_cost": 0.0, "se": 0.01}},
    },
}  # fmt: skip


async def _round_one(monkeypatch, terms=(), verdict=None, published=True):
    _patch(
        monkeypatch,
        submissions=[_sub("a"), _sub("b")],
        results=[_result(1, "if", advanced=["a", "b"], winner="b", published=published)],
        scores=[{"round_number": 1, "hotkey": "b", "total": 250.0, "n": 500}],
        counts={1: 500},
        candidates=[],
        verdict=verdict,
        payouts=[],
        previous=None,
        terms=terms,
    )
    return await dashboard.cascade_details(TOURNAMENT, None)


@pytest.mark.asyncio
async def test_round_1_shows_the_winners_rule_cost_and_never_its_plain_or_ruled_means(monkeypatch):
    block = await _round_one(monkeypatch, terms=[RULE_COST_ROW])
    cost = block.stages[0].rule_cost
    assert cost.status == "measured" and cost.hotkey == "b" and cost.rule_cost == 0.02 and cost.se == 0.011
    assert cost.n_items == 375 and set(cost.parts) == {"mcq", "checkable"} and cost.parts["mcq"].rule_cost == 0.03
    served = json.dumps(block.model_dump(mode="json"))
    assert "plain_mean" not in served and "ruled_answer_mean" not in served and "0.71" not in served
    assert all(stage.rule_cost is None for stage in block.stages[1:])
    # information only: the round score is the test mean alone here (no score term row), unchanged by the audit
    assert block.stages[0].entrants[0].score == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_the_rule_cost_is_pending_missing_or_absent(monkeypatch):
    assert (await _round_one(monkeypatch)).stages[0].rule_cost.status == "pending"  # runs beside round 2
    played_out = await _round_one(monkeypatch, verdict={"winner_hotkey": "b", "week_one": True, "created_at": WHEN})
    assert played_out.stages[0].rule_cost.status == "missing"  # the tournament went on without it
    failed = {**RULE_COST_ROW, "details": {"status": "missing", "error": "the eval failed 3 times"}}
    cost = (await _round_one(monkeypatch, terms=[failed])).stages[0].rule_cost
    assert cost.status == "missing" and cost.rule_cost is None and "error" not in json.dumps(cost.model_dump())
    assert (await _round_one(monkeypatch, published=False)).stages[0].rule_cost is None
