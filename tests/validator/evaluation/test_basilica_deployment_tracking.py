from types import SimpleNamespace

import pytest

from validator.evaluation import basilica


@pytest.mark.asyncio
async def test_resolve_verified_deployment_name_rejects_returned_url():
    expected_name = "expected-deployment"
    listed = SimpleNamespace(name=expected_name, url="https://deployments.example/eval")
    returned = SimpleNamespace(name="https://deployments.example/eval")
    client = SimpleNamespace(list=lambda: [listed])

    resolved = await basilica._resolve_verified_deployment_name(client, returned, expected_name)

    assert resolved == expected_name


@pytest.mark.asyncio
async def test_resolve_verified_deployment_name_uses_url_only_as_lookup_hint():
    listed = SimpleNamespace(name="listed-name", url="https://deployments.example/eval")
    returned = SimpleNamespace(url="https://deployments.example/eval")
    client = SimpleNamespace(list=lambda: [listed])

    resolved = await basilica._resolve_verified_deployment_name(client, returned, "requested-name")

    assert resolved == "listed-name"


@pytest.mark.asyncio
async def test_resolve_verified_deployment_name_uses_basilica_url_slug_as_hint():
    deployment_name = "0044a7fe-e8f5-4bcd-94ce-8ae0cf6db55c"
    deployment_url = f"https://{deployment_name}.deployments.basilica.ai"
    listed = SimpleNamespace(name=deployment_name, url=deployment_url)
    returned = SimpleNamespace(url=deployment_url)
    client = SimpleNamespace(list=lambda: [listed])

    resolved = await basilica._resolve_verified_deployment_name(client, returned, "requested-name")

    assert resolved == deployment_name


@pytest.mark.asyncio
async def test_delete_deployment_not_found_counts_as_deleted(monkeypatch):
    deployment_name = "already-gone"
    log_steps = []

    class MissingDeployment:
        def delete(self):
            raise RuntimeError("Not found: Deployment not found")

    monkeypatch.setattr(basilica, "log_basilica_logs_block", lambda *_args, **_kwargs: None)

    deleted = await basilica._delete_terminal_deployment(
        client=SimpleNamespace(list=lambda: []),
        deployment=MissingDeployment(),
        deployment_name=deployment_name,
        reason="test",
        repo="repo",
        eval_logger=SimpleNamespace(warning=lambda *_args, **_kwargs: None),
        deleted_deployment_names=set(),
        log_eval_step=lambda step, **fields: log_steps.append((step, fields)),
    )

    assert deleted is True
    assert any(step == "delete_already_gone" for step, _fields in log_steps)


@pytest.mark.asyncio
async def test_deploy_persists_verified_name_before_readiness(monkeypatch):
    deployment_name = "verified-before-ready"
    deployment = SimpleNamespace(name=deployment_name, url=f"https://{deployment_name}.deployments.basilica.ai")
    persisted = []

    class Client:
        def deploy(self, **_kwargs):
            return deployment

        def list(self):
            return [deployment]

    async def never_ready(*_args, **_kwargs):
        return None

    async def delete_ok(*_args, **_kwargs):
        return True

    async def persist(name: str):
        persisted.append(name)

    monkeypatch.setattr(basilica, "_wait_for_deployment_ready", never_ready)
    monkeypatch.setattr(basilica, "_delete_eval_deployment", delete_ok)

    with pytest.raises(basilica.DeploymentNotReadyError):
        await basilica._deploy_with_readiness_timeout(
            ctx=SimpleNamespace(log_eval_step=lambda *_args, **_kwargs: None),
            client=Client(),
            deployment_name=deployment_name,
            deploy_kwargs={"name": deployment_name},
            on_verified_deployment_name=persist,
        )

    assert persisted == [deployment_name]


@pytest.mark.asyncio
async def test_deploy_readiness_failed_delete_is_retryable(monkeypatch):
    deployment_name = "not-ready-still-live"
    deployment = SimpleNamespace(name=deployment_name, url=f"https://{deployment_name}.deployments.basilica.ai")

    class Client:
        def deploy(self, **_kwargs):
            return deployment

        def list(self):
            return [deployment]

    async def never_ready(*_args, **_kwargs):
        return None

    async def delete_failed(*_args, **_kwargs):
        return False

    async def noop_persist(_name: str):
        return None

    monkeypatch.setattr(basilica, "_wait_for_deployment_ready", never_ready)
    monkeypatch.setattr(basilica, "_delete_eval_deployment", delete_failed)

    with pytest.raises(basilica.EvaluationRetryableError):
        await basilica._deploy_with_readiness_timeout(
            ctx=SimpleNamespace(log_eval_step=lambda *_args, **_kwargs: None),
            client=Client(),
            deployment_name=deployment_name,
            deploy_kwargs={"name": deployment_name},
            on_verified_deployment_name=noop_persist,
        )


@pytest.mark.asyncio
async def test_poll_without_a_limit_keeps_polling_a_live_deployment_until_its_result(monkeypatch):
    """max_poll_seconds None (time_limit False): a deployment that answers "running" is polled past any limit."""
    answers = iter([{"status": "running"}] * 5 + [{"status": "completed", "result": {"ok": 1}}])

    def get(*_args, **_kwargs):
        return SimpleNamespace(status_code=200, json=lambda: next(answers))

    monkeypatch.setattr(basilica, "log_basilica_logs_block", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(basilica.requests, "get", get)
    logger = SimpleNamespace(info=lambda *_a, **_k: None, warning=lambda *_a, **_k: None, error=lambda *_a, **_k: None)
    deployment = SimpleNamespace(name="live", url="https://live.deployments.basilica.ai")

    result = await basilica._poll_basilica_result(deployment, "repo", logger, poll_interval_seconds=0, max_poll_seconds=None)

    assert result == {"ok": 1}


@pytest.mark.asyncio
async def test_deploy_timeout_with_dropped_row_still_deletes(monkeypatch):
    import asyncio

    from validator.db.sql.side_tournament import SideEvalShardRowGone

    deployment_name = "late-after-timeout"
    deployment = SimpleNamespace(name=deployment_name, url=f"https://{deployment_name}.deployments.basilica.ai")
    lookups = []
    deleted = []

    async def create_times_out(_client, _kwargs):
        raise asyncio.TimeoutError()

    async def lookup(_client, _name):
        lookups.append(_name)
        return None if len(lookups) == 1 else deployment  # not listed yet at create, listed by the handler

    async def delete_ok(_ctx, _client, dep, name, reason):
        deleted.append((name, reason))
        return True

    async def row_gone(_name: str):
        raise SideEvalShardRowGone("row dropped")

    monkeypatch.setattr(basilica, "_create_basilica_deployment", create_times_out)
    monkeypatch.setattr(basilica, "_get_deployment_by_name", lookup)
    monkeypatch.setattr(basilica, "_delete_eval_deployment", delete_ok)

    with pytest.raises(SideEvalShardRowGone):
        await basilica._deploy_with_readiness_timeout(
            ctx=SimpleNamespace(log_eval_step=lambda *_args, **_kwargs: None),
            client=SimpleNamespace(),
            deployment_name=deployment_name,
            deploy_kwargs={"name": deployment_name},
            on_verified_deployment_name=row_gone,
        )

    assert deleted == [(deployment_name, "deploy_ready_timeout")]


@pytest.mark.asyncio
async def test_db_call_with_retry_does_not_retry_a_gone_row(monkeypatch):
    from validator.db.sql.side_tournament import SideEvalShardRowGone

    calls = []

    async def gone():
        calls.append(1)
        raise SideEvalShardRowGone("row dropped")

    async def no_sleep(_s):
        raise AssertionError("must not back off")

    monkeypatch.setattr(basilica.asyncio, "sleep", no_sleep)
    logger = SimpleNamespace(warning=lambda *_a, **_k: None, error=lambda *_a, **_k: None)

    with pytest.raises(SideEvalShardRowGone):
        await basilica._db_call_with_retry(gone, "stamp", logger, "repo")

    assert calls == [1]
