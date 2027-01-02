"""The score terms of a round on an in-memory store (round_terms.py): every player's term evals run alone and at once, the
parts are stored beside the combined score, a failure on our side holds the player (never counts), a failure the evaluator
charges to the model counts 0 with one alert, and nothing is evaluated twice."""

from types import SimpleNamespace

import pytest

import validator.db.sql.side_tournament as side_sql
from validator.side_tournament import gates
from validator.side_tournament import round_terms
from validator.side_tournament import stages


TID = "tourn-terms"
FINAL = stages.SIDE_FINAL_ROUND_NUMBER
PLAYERS = {"h1": "org/r1-h1", "h2": "org/r1-h2", "h3": "org/r1-h3"}
MEANS = {"h1": 0.60, "h2": 0.50, "h3": 0.40}


@pytest.fixture
def world(monkeypatch):
    w = SimpleNamespace(
        rows=[], calls=[], alerts=[], accuracy={}, pending=set(), closed={}, repo_fault={}, boom=set(), before_insert=None
    )

    async def insert(
        tid, hotkey, benchmark, score, db, run_index=0, item_scores=None, details=None, round_number=4, replace=True
    ):
        if w.before_insert is not None:
            await w.before_insert(hotkey)
        key = (hotkey, benchmark, round_number)
        same = [r for r in w.rows if (r["hotkey"], r["benchmark"], r["round_number"]) == key]
        if same and not replace:
            return
        w.rows = [r for r in w.rows if r not in same]
        w.rows.append(dict(hotkey=hotkey, benchmark=benchmark, score=score, details=details, round_number=round_number))

    async def delete(tid, benchmark, db, round_number=None, hotkey=None):
        before = len(w.rows)
        w.rows = [
            r
            for r in w.rows
            if not (r["benchmark"] == benchmark and round_number in (None, r["round_number"]) and hotkey in (None, r["hotkey"]))
        ]
        return before - len(w.rows)

    async def get(tid, db, benchmark=None, round_number=None):
        return [r for r in w.rows if benchmark in (None, r["benchmark"]) and round_number in (None, r["round_number"])]

    async def run_round_gates(tid, round_number, start_repo, candidate_repo, config, benchmarks=(), park=False, **kwargs):
        charge_repo = kwargs.get("charge_repo", False)
        assert park and charge_repo  # a failure on our side is held, never closed
        w.calls.append((round_number, start_repo, candidate_repo, tuple(benchmarks), park))
        (name,) = benchmarks
        if candidate_repo in w.boom:
            raise RuntimeError("hub down")
        if (candidate_repo, name) in w.pending:
            return None
        run = gates.GateRun(round_number=round_number, benchmarks=[name])
        if (candidate_repo, name) in w.closed:
            return gates._closed(run, name, w.closed[(candidate_repo, name)])
        if (candidate_repo, name) in w.repo_fault:
            run.per_benchmark[name] = {"error": w.repo_fault[(candidate_repo, name)], "repo_fault": True}
            return run
        n_items = 450 if name == "mcq_term" else 10
        run.per_benchmark[name] = {"challenger_mean": w.accuracy.get((candidate_repo, name), 0.5), "n_items": n_items}
        return run

    async def alert(config, message):
        w.alerts.append(message)

    monkeypatch.setattr(side_sql, "insert_side_benchmark", insert)
    monkeypatch.setattr(side_sql, "delete_side_benchmarks", delete)
    monkeypatch.setattr(side_sql, "get_side_benchmarks", get)
    monkeypatch.setattr(gates, "run_round_gates", run_round_gates)
    monkeypatch.setattr(gates, "alert_operators", alert)
    w.config = SimpleNamespace(psql_db=object())
    return w


TEST_N = 300  # round 1's IF split


async def _step(w, n, players=PLAYERS, means=MEANS, week_one=False):
    sizes = {hotkey: TEST_N for hotkey in players}
    return await round_terms.run_terms_step(TID, n, players, means, w.config, week_one=week_one, test_sizes=sizes)


async def test_round_1_evaluates_every_entrant_alone_on_the_mcq_term_and_pools_its_questions(world):
    term = "mcq_term"
    world.accuracy = {("org/r1-h1", term): 0.40, ("org/r1-h2", term): 0.80, ("org/r1-h3", term): 0.0}
    assert await _step(world, 1) is True
    assert sorted(world.calls) == sorted((1, None, repo, ("mcq_term",), True) for repo in PLAYERS.values())  # alone, at once
    by_hotkey = {r["hotkey"]: r for r in world.rows}
    h2 = by_hotkey["h2"]["details"]
    # one mean over all 750 questions: (0.50 x 300 + 0.80 x 450) / 750 = 0.68
    assert h2["test_mean"] == 0.50 and h2["combined_score"] == pytest.approx(0.68) and h2["test_n"] == TEST_N
    assert h2["term_total"] == pytest.approx(0.18)
    assert h2["terms"]["mcq_term"] == {
        "accuracy": 0.80,
        "weight": None,
        "constant": None,
        "contribution": pytest.approx(0.18),
        "error": None,
        "pooled": True,
        "n_items": 450,  # the set's fingerprint, as the gate row gives it
    }
    assert by_hotkey["h2"]["score"] == pytest.approx(0.68) and by_hotkey["h2"]["benchmark"] == round_terms.SCORE_TERMS_BENCHMARK
    assert await round_terms.term_totals(TID, 1, world.config.psql_db) == {
        "h1": pytest.approx(0.48 - 0.60), "h2": pytest.approx(0.18), "h3": pytest.approx(0.16 - 0.40)
    }  # fmt: skip


async def test_round_2_worked_example_maths_0_62_and_held_out_if_0_80_is_0_74(world):
    world.accuracy = {("org/x", "heldout:if"): 0.80}
    assert await _step(world, 2, {"h1": "org/x"}, {"h1": 0.62}) is True
    assert world.calls == [(2, None, "org/x", ("heldout:if",), True)]
    assert world.rows[0]["details"]["combined_score"] == pytest.approx(0.62 + 0.15 * 0.80)


async def test_the_final_runs_both_held_out_terms_of_all_finalists_in_one_step(world):
    world.accuracy = {("org/r1-h1", "heldout:if"): 0.8, ("org/r1-h1", "heldout:maths"): 0.4}
    assert await _step(world, FINAL) is True
    assert len(world.calls) == 6  # 3 finalists x 2 terms, all started in the same step
    assert {call[3] for call in world.calls} == {("heldout:if",), ("heldout:maths",)}
    h1 = next(r for r in world.rows if r["hotkey"] == "h1")["details"]
    assert h1["term_total"] == pytest.approx(0.15 * 0.8 + 0.25 * 0.4) and set(h1["terms"]) == {"heldout:if", "heldout:maths"}


async def test_a_player_is_stored_only_once_all_its_terms_have_a_result_and_never_evaluated_again(world):
    world.pending = {("org/r1-h3", "mcq_term")}
    assert await _step(world, 1) is False
    assert sorted(r["hotkey"] for r in world.rows) == ["h1", "h2"]  # the finished players are stored at once
    world.calls.clear()
    assert await _step(world, 1) is False
    assert world.calls == [(1, None, "org/r1-h3", ("mcq_term",), True)]  # only the unfinished one is polled again
    world.pending = set()
    assert await _step(world, 1) is True and len(world.rows) == 3
    world.calls.clear()
    assert await _step(world, 1) is True and world.calls == []  # restart: everything is read from the database
    assert len(world.rows) == 3


async def test_a_term_the_evaluator_charges_to_the_model_counts_zero_with_its_reason_and_one_alert(world):
    world.accuracy = {("org/r1-h1", "heldout:if"): 0.8, ("org/r1-h1", "heldout:maths"): 0.4}
    world.repo_fault = {("org/r1-h2", "heldout:maths"): "the heldout:maths eval of gate:org/r1-h2@rev failed 3 times"}
    world.accuracy[("org/r1-h2", "heldout:if")] = 0.6
    assert await _step(world, FINAL, week_one=True) is True
    h2 = next(r for r in world.rows if r["hotkey"] == "h2")["details"]
    assert h2["terms"]["heldout:maths"]["accuracy"] is None and h2["terms"]["heldout:maths"]["contribution"] == 0.0
    assert h2["terms"]["heldout:maths"]["repo_fault"] is True and "failed 3 times" in h2["terms"]["heldout:maths"]["error"]
    assert h2["terms"]["heldout:if"]["error"] is None and h2["term_total"] == pytest.approx(0.15 * 0.6)  # the other term stands
    assert len(world.alerts) == 1 and "h2" in world.alerts[0] and "count 0" in world.alerts[0]
    # week 1: ranked in this same step and the verdict follows the challenger's runs: no retry offered, the 0 stands
    assert "terms-retry" not in world.alerts[0] and "week 1" in world.alerts[0] and "the 0 stands" in world.alerts[0]
    assert await _step(world, FINAL, week_one=True) is True and len(world.alerts) == 1  # alerted once: the stored row ends it


async def test_from_week_2_a_final_term_charged_to_the_model_offers_a_retry_before_the_verdict(world):
    """From week 2 the verdict waits for the challenger's uplift and crown runs: terms-retry --hotkey still applies."""
    world.accuracy = {("org/r1-h1", "heldout:if"): 0.8, ("org/r1-h1", "heldout:maths"): 0.4}
    world.repo_fault = {("org/r1-h2", "heldout:maths"): "the model has no full weights"}
    assert await _step(world, FINAL) is True
    assert len(world.alerts) == 1 and "count 0" in world.alerts[0]
    assert f"terms-retry tourn-terms --round {FINAL} --hotkey h2" in world.alerts[0]
    assert "Until the verdict is recorded" in world.alerts[0] and "no benchmark run" in world.alerts[0]
    assert "week 1" not in world.alerts[0]


async def test_a_round_term_charged_to_the_model_offers_a_retry_before_the_round_is_published(world):
    world.repo_fault = {("org/r1-h2", "mcq_term"): "the model has no full weights"}
    assert await _step(world, 1) is True
    assert len(world.alerts) == 1 and "count 0" in world.alerts[0]
    assert "terms-retry tourn-terms --round 1 --hotkey h2" in world.alerts[0]


async def test_a_drop_written_while_the_step_runs_is_never_overwritten(world):
    """An operator drops h2 from another process after this step read the rows and before it writes h2's result."""

    async def drop_first(hotkey):
        if hotkey == "h2" and world.before_insert is not None:
            world.before_insert = None
            await round_terms.drop_player(TID, 1, "h2", "pod never starts", world.config.psql_db)

    world.before_insert = drop_first
    world.repo_fault = {("org/r1-h2", "mcq_term"): "the model has no full weights"}
    assert await _step(world, 1) is True
    assert await round_terms.dropped_players(TID, 1, None) == {"h2": "pod never starts"}
    assert set(await round_terms.term_totals(TID, 1, None)) == {"h1", "h3"}
    assert world.alerts == []  # the step wrote nothing for h2, so it alerts nothing for it


async def test_a_failure_on_our_side_never_counts_it_holds_the_round(world):
    """A term without a result that the evaluator did not charge to the model (no pod, the hub, the
    grader, or any error row) gives no row: the step stays False, so the round is not cut and the final not ranked."""
    world.closed = {("org/r1-h2", "heldout:maths"): "the eval of gate:org/r1-h2@rev failed 3 times"}
    for _ in range(3):
        assert await _step(world, FINAL) is False
    assert sorted(r["hotkey"] for r in world.rows) == ["h1", "h3"] and world.alerts == []
    assert "h2" not in await round_terms.term_totals(TID, FINAL, world.config.psql_db)
    world.closed = {}
    assert await _step(world, FINAL) is True  # measured once our side recovers


async def test_an_error_on_one_player_holds_only_that_player(world):
    world.boom = {"org/r1-h2"}
    assert await _step(world, 1) is False
    assert sorted(r["hotkey"] for r in world.rows) == ["h1", "h3"]
    world.boom = set()
    assert await _step(world, 1) is True


async def test_a_round_without_terms_is_done_at_once(world, monkeypatch):
    monkeypatch.setattr(round_terms, "round_terms", lambda n: ())
    assert await _step(world, 1) is True and world.calls == [] and world.rows == []


def test_the_terms_of_each_round_are_the_stage_terms():
    assert [t.benchmark for t in round_terms.round_terms(1)] == ["mcq_term"]
    assert [t.benchmark for t in round_terms.round_terms(2)] == ["heldout:if"]
    assert [t.benchmark for t in round_terms.round_terms(FINAL)] == ["heldout:if", "heldout:maths"]
