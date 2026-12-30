from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

import validator.scoring.weights as weights_module
from validator.scoring.weights import block_has_advanced


UID = 3


def test_block_has_advanced():
    assert block_has_advanced(None, 100)
    assert block_has_advanced(100, 101)
    assert not block_has_advanced(100, 100)
    assert not block_has_advanced(100, 99)


def _fake_chain(blocks: list[int], last_update: int):
    block_iter = iter(blocks)

    def fake_query(substrate, module, method, params, return_value=True):
        if method == "Uids":
            return substrate, UID
        if method == "Number":
            return substrate, next(block_iter)
        if method == "LastUpdate":
            return substrate, [0] * UID + [last_update]
        if method == "WeightsSetRateLimit":
            return substrate, 100
        raise AssertionError(method)

    return fake_query


@pytest.mark.asyncio
async def test_frozen_chain_head_triggers_reconnect(monkeypatch):
    # Second read returns the same head as the first (stale connection); the reconnect read is fresh.
    monkeypatch.setattr(weights_module, "query_substrate", _fake_chain([100, 100, 300], last_update=99))
    reconnect = MagicMock(return_value=SimpleNamespace(url="ws://chain"))
    monkeypatch.setattr(weights_module, "SubstrateInterface", reconnect)
    monkeypatch.setattr(weights_module.asyncio, "sleep", AsyncMock())
    set_weights = AsyncMock(return_value=True)
    monkeypatch.setattr(weights_module, "_get_and_set_weights", set_weights)

    config = SimpleNamespace(substrate=SimpleNamespace(url="ws://chain"), netuid=56, keypair=SimpleNamespace(ss58_address="x"))
    await weights_module.set_weights_periodically(config, just_once=True)

    reconnect.assert_called_once_with(url="ws://chain")
    set_weights.assert_awaited_once()


@pytest.mark.asyncio
async def test_advancing_chain_head_does_not_reconnect(monkeypatch):
    monkeypatch.setattr(weights_module, "query_substrate", _fake_chain([100, 300], last_update=99))
    reconnect = MagicMock()
    monkeypatch.setattr(weights_module, "SubstrateInterface", reconnect)
    monkeypatch.setattr(weights_module.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(weights_module, "_get_and_set_weights", AsyncMock(return_value=True))

    config = SimpleNamespace(substrate=SimpleNamespace(url="ws://chain"), netuid=56, keypair=SimpleNamespace(ss58_address="x"))
    await weights_module.set_weights_periodically(config, just_once=True)

    reconnect.assert_not_called()
