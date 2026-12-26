import datetime
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import validator.evaluation.constants as vcst
from validator.evaluation import reconcile
from validator.evaluation import runpod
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


# ---- graded reference measurements (the quant reference pre-pass of an Affine compression task) ----

LONG_REF = f"{vcst.EVAL_LONG_REFERENCE_DEPLOYMENT_NAME_PREFIX}abc"


def test_the_long_reference_prefix_is_still_a_managed_eval_name():
    assert LONG_REF.startswith(vcst.EVAL_BASILICA_DEPLOYMENT_NAME_PREFIX)
    assert LONG_REF.startswith(runpod.RUNPOD_RUN_NAME_PREFIX)


def test_the_long_reference_grace_covers_a_full_graded_measurement():
    assert vcst.EVAL_LONG_REFERENCE_ORPHAN_GRACE_SECONDS >= (
        vcst.AFFINE_QUANT_EVAL_MAX_DURATION_SECONDS + vcst.EVAL_DEPLOYMENT_READY_TIMEOUT_SECONDS
    )


def test_an_unbacked_graded_reference_past_the_orphan_grace_is_kept():
    age = vcst.AFFINE_QUANT_EVAL_MAX_DURATION_SECONDS / 60  # minutes, far past ORPHAN_GRACE
    plan = plan_eval_reconcile(
        [LiveDeployment(LONG_REF, _ago(age)), LiveDeployment("god-eval-plain", _ago(age))],
        [], set(), [], NOW, ORPHAN_GRACE, GHOST_GRACE, None, {LONG_REF},
    )
    assert plan.orphan_deployments == {"god-eval-plain"}


def test_an_unbacked_graded_reference_past_its_own_grace_is_reaped():
    age = vcst.EVAL_LONG_REFERENCE_ORPHAN_GRACE_SECONDS / 60
    plan = plan_eval_reconcile(
        [LiveDeployment(LONG_REF, _ago(age))], [], set(), [], NOW, ORPHAN_GRACE, GHOST_GRACE, None, {LONG_REF}
    )
    assert plan.orphan_deployments == {LONG_REF}


@pytest.mark.asyncio
async def test_the_reconciler_keeps_a_running_graded_reference_on_both_backends(monkeypatch):
    """A graded reference has no row behind it; three hours in it is kept on Runpod and Basilica, a plain unbacked
    deployment of the same age is reaped."""
    now = datetime.datetime.now(datetime.timezone.utc)
    three_hours_ago = now - datetime.timedelta(hours=3)
    runpod_ref = runpod.generate_runpod_run_name(vcst.EVAL_LONG_REFERENCE_DEPLOYMENT_NAME_PREFIX)
    runpod_plain = runpod.generate_runpod_run_name()
    basilica_deployments = [
        SimpleNamespace(name=f"{vcst.EVAL_LONG_REFERENCE_DEPLOYMENT_NAME_PREFIX}b1", created_at=three_hours_ago),
        SimpleNamespace(name="internal-id", friendly_name=f"{vcst.EVAL_LONG_REFERENCE_DEPLOYMENT_NAME_PREFIX}b2",
                        created_at=three_hours_ago),
        SimpleNamespace(name=f"{vcst.EVAL_BASILICA_DEPLOYMENT_NAME_PREFIX}b3", created_at=three_hours_ago),
    ]
    monkeypatch.setattr(
        reconcile.basilica, "BasilicaClient", lambda: SimpleNamespace(list=lambda: basilica_deployments)
    )
    monkeypatch.setattr(reconcile, "load_dstack_config", lambda required=False: object())
    monkeypatch.setattr(
        reconcile,
        "list_live_runpod_eval_deployments",
        AsyncMock(
            return_value=[
                SimpleNamespace(run_name=name, deployment_id=runpod.encode_runpod_deployment_id(name),
                                created_at=three_hours_ago)
                for name in (runpod_ref, runpod_plain)
            ]
        ),
    )
    monkeypatch.setattr(reconcile.tasks_sql, "get_active_evaluation_deployments", AsyncMock(return_value=[]))
    monkeypatch.setattr(reconcile.tasks_sql, "release_stale_unreconcilable_reservations", AsyncMock(return_value=0))
    monkeypatch.setattr(reconcile.tournament_sql, "get_active_pvp_deployment_ids", AsyncMock(return_value=set()))
    monkeypatch.setattr(reconcile.tournament_sql, "get_active_individual_deployment_ids", AsyncMock(return_value=set()))
    monkeypatch.setattr(reconcile.tournament_sql, "get_active_pvp_pair_reservations", AsyncMock(return_value=[]))
    monkeypatch.setattr(reconcile.tournament_sql, "release_stale_pvp_pair_reservations", AsyncMock(return_value=0))
    monkeypatch.setattr(reconcile.gpu_costs, "close_stale_evaluation_runs", AsyncMock(return_value=0))
    cleanup_basilica = AsyncMock()
    cleanup_runpod = AsyncMock()
    monkeypatch.setattr(reconcile, "cleanup_basilica_deployments_by_name", cleanup_basilica)
    monkeypatch.setattr(reconcile, "cleanup_runpod_deployments_by_id", cleanup_runpod)

    plan = await reconcile.reconcile_eval_deployments(psql_db=object())

    assert plan.orphan_deployments == {
        f"{vcst.EVAL_BASILICA_DEPLOYMENT_NAME_PREFIX}b3",
        runpod.encode_runpod_deployment_id(runpod_plain),
    }
    cleanup_basilica.assert_awaited_once_with({f"{vcst.EVAL_BASILICA_DEPLOYMENT_NAME_PREFIX}b3"})
    cleanup_runpod.assert_awaited_once_with({runpod.encode_runpod_deployment_id(runpod_plain)})



def test_a_graded_reference_is_named_after_its_task_and_keeps_the_long_grace_prefix():
    task_id = uuid.uuid4()
    prefix = vcst.long_reference_name_prefix(task_id)
    assert prefix == f"god-eval-ref-{task_id.hex[:12]}-"
    assert prefix.startswith(vcst.EVAL_LONG_REFERENCE_DEPLOYMENT_NAME_PREFIX)
    assert len(runpod.generate_runpod_run_name(prefix)) <= 63


@pytest.mark.asyncio
async def test_only_the_deployments_named_with_the_prefix_are_stopped(monkeypatch):
    mine, other = vcst.long_reference_name_prefix(uuid.uuid4()), vcst.long_reference_name_prefix(uuid.uuid4())
    basilica_deployments = [
        SimpleNamespace(name=f"{mine}b1"),
        SimpleNamespace(name="internal", friendly_name=f"{mine}b2"),
        SimpleNamespace(name=f"{other}b3"),
    ]
    monkeypatch.setattr(reconcile.basilica, "BasilicaClient", lambda: SimpleNamespace(list=lambda: basilica_deployments))
    monkeypatch.setattr(reconcile, "load_dstack_config", lambda required=False: object())
    runs = [runpod.generate_runpod_run_name(mine), runpod.generate_runpod_run_name(other)]
    monkeypatch.setattr(
        reconcile,
        "list_live_runpod_eval_deployments",
        AsyncMock(
            return_value=[
                SimpleNamespace(run_name=name, deployment_id=runpod.encode_runpod_deployment_id(name)) for name in runs
            ]
        ),
    )
    cleanup_basilica, cleanup_runpod = AsyncMock(), AsyncMock()
    monkeypatch.setattr(reconcile, "cleanup_basilica_deployments_by_name", cleanup_basilica)
    monkeypatch.setattr(reconcile, "cleanup_runpod_deployments_by_id", cleanup_runpod)

    stopped = await reconcile.stop_live_deployments_named(mine)

    runpod_id = runpod.encode_runpod_deployment_id(runs[0])
    assert stopped == {f"{mine}b1", "internal", runpod_id}
    cleanup_basilica.assert_awaited_once_with({f"{mine}b1", "internal"})
    cleanup_runpod.assert_awaited_once_with({runpod_id})
