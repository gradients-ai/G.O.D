import datetime
import types

import pytest

from validator.evaluation import reconcile as reconcile_module
from validator.evaluation.reconcile import ActiveEvalRow
from validator.evaluation.reconcile import LiveDeployment
from validator.evaluation.reconcile import PvpPairReservation
from validator.evaluation.reconcile import _parse_created_at
from validator.evaluation.reconcile import plan_eval_reconcile


NOW = datetime.datetime(2026, 7, 8, 1, 0, 0, tzinfo=datetime.timezone.utc)
ORPHAN_GRACE = datetime.timedelta(seconds=1800)  # 30 min — long, protects the boot window
GHOST_GRACE = datetime.timedelta(seconds=240)  # 4 min — short, frees provably-dead deployments fast


def _ago(minutes: float) -> datetime.datetime:
    return NOW - datetime.timedelta(minutes=minutes)


def _plan(live=(), active=(), backed=frozenset(), pvp=()):
    return plan_eval_reconcile(
        list(live), list(active), set(backed), list(pvp), NOW, ORPHAN_GRACE, GHOST_GRACE
    )


# ---- orphan reaping (long grace) ----

def test_orphan_older_than_orphan_grace_is_reaped():
    plan = _plan(live=[LiveDeployment("dep-orphan", _ago(60))])
    assert plan.orphan_deployments == {"dep-orphan"}
    assert plan.ghost_deployment_ids == set()
    assert plan.ghost_pvp_pairs == ()


def test_fresh_orphan_within_orphan_grace_is_protected():
    # 5 min < 30 min orphan grace: a deployment mid-startup must not be reaped
    plan = _plan(live=[LiveDeployment("dep-fresh", _ago(5))])
    assert plan.orphan_deployments == set()


def test_orphan_uses_long_grace_not_short():
    # 10 min is past the 4-min ghost grace but within the 30-min orphan grace -> still protected
    plan = _plan(live=[LiveDeployment("dep", _ago(10))])
    assert plan.orphan_deployments == set()


def test_backed_by_evaluations_or_pvp_is_never_reaped():
    live = [LiveDeployment("dep-e", _ago(600)), LiveDeployment("dep-p", _ago(600))]
    active = [ActiveEvalRow("dep-e", _ago(500))]
    plan = _plan(live=live, active=active, backed={"dep-e", "dep-p"})
    assert plan.orphan_deployments == set()


# ---- evaluations ghost release (short grace) ----

def test_evaluations_ghost_released_after_ghost_grace():
    # deployment gone, reservation older than 4-min ghost grace -> released fast
    plan = _plan(active=[ActiveEvalRow("dep-dead", _ago(5))], backed={"dep-dead"})
    assert plan.ghost_deployment_ids == {"dep-dead"}


def test_evaluations_ghost_within_ghost_grace_protected():
    plan = _plan(active=[ActiveEvalRow("dep-dead", _ago(2))], backed={"dep-dead"})
    assert plan.ghost_deployment_ids == set()


# ---- PvP ghost release (short grace, pair-scoped) ----

def _pvp(dep_id, age, task="t1", a="hkA", b="hkB", verified=True):
    return PvpPairReservation(
        task_id=task,
        hotkey_a=a,
        hotkey_b=b,
        deployment_id=dep_id,
        verified=verified,
        updated_at=_ago(age),
    )


def test_pvp_ghost_released_after_ghost_grace():
    # pair's deployment gone from live, reservation older than ghost grace -> released
    plan = _plan(pvp=[_pvp("pvp-dead", 5)])
    assert len(plan.ghost_pvp_pairs) == 1
    assert plan.ghost_pvp_pairs[0].deployment_id == "pvp-dead"


def test_pvp_reservation_with_live_deployment_not_ghost():
    plan = _plan(live=[LiveDeployment("pvp-live", _ago(60))], backed={"pvp-live"}, pvp=[_pvp("pvp-live", 60)])
    assert plan.ghost_pvp_pairs == ()
    assert plan.orphan_deployments == set()


def test_pvp_ghost_within_ghost_grace_protected():
    plan = _plan(pvp=[_pvp("pvp-dead", 2)])
    assert plan.ghost_pvp_pairs == ()


def test_pvp_reservation_without_deployment_id_is_not_a_ghost():
    # booting pair (deployment_id NULL) is handled by the long stale sweep, never the ghost path
    plan = _plan(pvp=[PvpPairReservation("t1", "hkA", "hkB", None, False, _ago(60))])
    assert plan.ghost_pvp_pairs == ()


def test_pvp_unverified_id_older_than_ghost_grace_but_within_orphan_grace_is_protected():
    # Unverified marker can persist during long deploy startup; do not ghost at short grace.
    plan = _plan(pvp=[_pvp("pvp-booting", 5, verified=False)])
    assert plan.ghost_pvp_pairs == ()


def test_pvp_unverified_id_older_than_orphan_grace_is_ghosted():
    plan = _plan(pvp=[_pvp("pvp-boot-stalled", 35, verified=False)])
    assert len(plan.ghost_pvp_pairs) == 1
    assert plan.ghost_pvp_pairs[0].deployment_id == "pvp-boot-stalled"


# ---- combined ----

def test_mixed_scenario():
    live = [
        LiveDeployment("keep-eval", _ago(60)),   # backed -> keep
        LiveDeployment("keep-pvp", _ago(60)),    # backed pvp -> keep
        LiveDeployment("orphan-old", _ago(60)),  # unbacked + old -> reap
        LiveDeployment("orphan-young", _ago(2)),  # unbacked but fresh -> protected
    ]
    active = [
        ActiveEvalRow("keep-eval", _ago(10)),
        ActiveEvalRow("eval-ghost", _ago(10)),   # gone + past ghost grace -> reset
        ActiveEvalRow("eval-ghost-fresh", _ago(1)),  # gone but fresh -> protected
    ]
    pvp = [
        _pvp("keep-pvp", 60, task="tk"),         # live -> keep
        _pvp("pvp-ghost", 10, task="tg"),        # gone + past ghost grace -> release
    ]
    plan = _plan(live=live, active=active, backed={"keep-eval", "keep-pvp"}, pvp=pvp)
    assert plan.orphan_deployments == {"orphan-old"}
    assert plan.ghost_deployment_ids == {"eval-ghost"}
    assert {p.deployment_id for p in plan.ghost_pvp_pairs} == {"pvp-ghost"}


def test_boundary_exactly_at_grace_is_acted_on():
    assert _plan(live=[LiveDeployment("d", _ago(30))]).orphan_deployments == {"d"}
    assert _plan(pvp=[_pvp("x", 4)]).ghost_pvp_pairs != ()  # exactly ghost grace


def test_parse_created_at_iso_string_and_naive():
    aware = _parse_created_at("2026-07-08T01:07:00.252574+00:00")
    assert aware is not None and aware.tzinfo is not None
    naive = _parse_created_at("2026-07-08T01:07:00")
    assert naive is not None and naive.tzinfo == datetime.timezone.utc
    assert _parse_created_at("not-a-date") is None
    assert _parse_created_at(None) is None


# ---- reconcile_eval_deployments with fakes: Cascade shard deployments (side_eval_shards) ----

@pytest.fixture
def reconcile_env(monkeypatch):
    """No Basilica, one fake dstack listing, no evaluations / PvP rows; side_eval_shards rows in memory."""
    state = types.SimpleNamespace(live=[], shards=[], reaped=[], alerts=[], alert_levels={}, ended_released=0)

    class NoBasilica:
        def list(self):
            raise RuntimeError("no basilica here")

    async def live_runpod():
        return list(state.live)

    async def empty_list(*args, **kwargs):
        return []

    async def empty_set(*args, **kwargs):
        return set()

    async def zero(*args, **kwargs):
        return 0

    async def reap(ids):
        state.reaped.extend(sorted(ids))

    async def nothing(*args, **kwargs):
        return None

    async def live_shards(db):
        return [dict(row) for row in state.shards]

    async def release_ended(db):
        return state.ended_released

    async def set_alerts(tid, r, hotkey, shard, deployment_id, alerts, db):
        state.alert_levels[(tid, r, hotkey, shard)] = alerts
        for row in state.shards:
            if (row["tournament_id"], row["round_number"], row["hotkey"], row["shard"]) == (tid, r, hotkey, shard):
                row["long_run_alerts"] = alerts

    async def alert(config, message):
        state.alerts.append(message)

    from validator.side_tournament import gates

    monkeypatch.setattr(reconcile_module.basilica, "BasilicaClient", NoBasilica)
    monkeypatch.setattr(reconcile_module, "load_dstack_config", lambda required=False: object())
    monkeypatch.setattr(reconcile_module, "list_live_runpod_eval_deployments", live_runpod)
    monkeypatch.setattr(reconcile_module.tasks_sql, "get_active_evaluation_deployments", empty_list)
    monkeypatch.setattr(reconcile_module.tasks_sql, "reset_evaluation_rows_for_deployment", nothing)
    monkeypatch.setattr(reconcile_module.tasks_sql, "release_pvp_pair_gpus", nothing)
    monkeypatch.setattr(reconcile_module.tasks_sql, "release_stale_unreconcilable_reservations", zero)
    monkeypatch.setattr(reconcile_module.tournament_sql, "get_active_pvp_deployment_ids", empty_set)
    monkeypatch.setattr(reconcile_module.tournament_sql, "get_active_individual_deployment_ids", empty_set)
    monkeypatch.setattr(reconcile_module.tournament_sql, "get_active_pvp_pair_reservations", empty_list)
    monkeypatch.setattr(reconcile_module.tournament_sql, "release_stale_pvp_pair_reservations", zero)
    monkeypatch.setattr(reconcile_module.gpu_costs, "close_stale_evaluation_runs", zero)
    monkeypatch.setattr(reconcile_module, "cleanup_basilica_deployments_by_name", reap)
    monkeypatch.setattr(reconcile_module, "cleanup_runpod_deployments_by_id", reap)
    monkeypatch.setattr(reconcile_module.side_sql, "get_live_side_eval_shard_deployments", live_shards)
    monkeypatch.setattr(reconcile_module.side_sql, "release_side_eval_shards_of_ended_tournaments", release_ended)
    monkeypatch.setattr(reconcile_module.side_sql, "set_side_eval_shard_long_run_alerts", set_alerts)
    monkeypatch.setattr(gates, "alert_operators", alert)
    return state


def _live_runpod(name: str, minutes_ago: float):
    created = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=minutes_ago)
    return types.SimpleNamespace(deployment_id=f"runpod:{name}", created_at=created)


def _shard_row(name: str, started_minutes_ago: float, alerts: int = 0):
    started = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=started_minutes_ago)
    return {
        "tournament_id": "t1",
        "round_number": 4,
        "hotkey": "crown-verify:org/fin",
        "shard": 0,
        "deployment_id": f"runpod:{name}",
        "started_at": started,
        "long_run_alerts": alerts,
    }


async def test_a_runpod_eval_with_no_owner_row_is_reaped_after_the_runpod_grace(reconcile_env):
    reconcile_env.live = [_live_runpod("god-eval-abc", 40)]
    plan = await reconcile_module.reconcile_eval_deployments(None)
    assert plan.orphan_deployments == {"runpod:god-eval-abc"}
    assert reconcile_env.reaped == ["runpod:god-eval-abc"]


async def test_a_cascade_shard_backed_by_a_running_side_eval_shards_row_is_never_reaped(reconcile_env):
    """A Cascade shard runs with no task id: only its side_eval_shards row backs it. 10 h old, far past every grace."""
    reconcile_env.live = [_live_runpod("god-eval-shard", 600)]
    reconcile_env.shards = [_shard_row("god-eval-shard", 600)]
    plan = await reconcile_module.reconcile_eval_deployments(None)
    assert plan.orphan_deployments == set()
    assert reconcile_env.reaped == []


async def test_a_cascade_shard_whose_row_finished_or_is_gone_is_reaped(reconcile_env):
    """The ledger query only returns running rows of live tournaments: a done, dropped or ended-tournament row backs
    nothing, so its deployment (no max duration) is an orphan and is reaped."""
    reconcile_env.live = [_live_runpod("god-eval-done", 40), _live_runpod("god-eval-kept", 40)]
    reconcile_env.shards = [_shard_row("god-eval-kept", 40)]  # god-eval-done's row is no longer running
    plan = await reconcile_module.reconcile_eval_deployments(None)
    assert plan.orphan_deployments == {"runpod:god-eval-done"}
    assert reconcile_env.reaped == ["runpod:god-eval-done"]


async def test_a_cascade_shard_live_far_past_its_estimate_alerts_once_per_multiple_and_is_not_stopped(reconcile_env):
    from validator.side_tournament import sharded_eval

    alert_min = sharded_eval.shard_alert_s() / 60
    reconcile_env.live = [_live_runpod("god-eval-long", alert_min * 2.5)]
    reconcile_env.shards = [_shard_row("god-eval-long", alert_min * 2.5)]
    await reconcile_module.reconcile_eval_deployments(None)
    assert len(reconcile_env.alerts) == 1 and "past 2 x" in reconcile_env.alerts[0] and "keeps running" in reconcile_env.alerts[0]
    assert reconcile_env.alert_levels == {("t1", 4, "crown-verify:org/fin", 0): 2}
    await reconcile_module.reconcile_eval_deployments(None)  # the count is on the row: no second alert for the same multiple
    assert len(reconcile_env.alerts) == 1
    assert reconcile_env.reaped == []


def test_the_shard_alert_hours_are_configurable():
    from validator.side_tournament import sharded_eval

    assert sharded_eval.shard_alert_s({}) == sharded_eval.SHARD_ALERT_HOURS_DEFAULT * 3600
    assert sharded_eval.shard_alert_s({sharded_eval.SHARD_ALERT_HOURS_ENV: "3"}) == 3 * 3600
    assert sharded_eval.shard_alert_s({sharded_eval.SHARD_ALERT_HOURS_ENV: "-1"}) == sharded_eval.SHARD_ALERT_HOURS_DEFAULT * 3600
    assert sharded_eval.shard_alert_s({sharded_eval.SHARD_ALERT_HOURS_ENV: "x"}) == sharded_eval.SHARD_ALERT_HOURS_DEFAULT * 3600
