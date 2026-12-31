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


def _fake_chain(blocks: list[int], last_update: int, reads: list | None = None):
    block_iter = iter(blocks)

    def fake_query(substrate, module, method, params, return_value=True):
        if reads is not None:
            reads.append((substrate, method))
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


def _config():
    stale = MagicMock(url="ws://chain")
    return SimpleNamespace(substrate=stale, netuid=56, keypair=SimpleNamespace(ss58_address="x")), stale


@pytest.mark.asyncio
async def test_frozen_chain_head_triggers_reconnect(monkeypatch):
    # Second read returns the same head as the first (stale connection); the reconnect read is fresh.
    reads = []
    monkeypatch.setattr(weights_module, "query_substrate", _fake_chain([100, 100, 300], last_update=99, reads=reads))
    fresh = MagicMock(url="ws://chain")
    get_substrate = MagicMock(return_value=fresh)
    monkeypatch.setattr(weights_module.interface, "get_substrate", get_substrate)
    monkeypatch.setattr(weights_module.asyncio, "sleep", AsyncMock())
    seen_substrate = []

    async def fake_set(config, uid):
        seen_substrate.append(config.substrate)
        return True

    monkeypatch.setattr(weights_module, "_get_and_set_weights", fake_set)

    config, stale = _config()
    # First iteration: head 100, LastUpdate 99, under the rate limit, so it sleeps and reads again.
    await weights_module.set_weights_periodically(config, just_once=True)

    get_substrate.assert_called_once_with(subtensor_address="ws://chain")
    stale.close.assert_called_once()
    assert config.substrate is fresh
    assert seen_substrate == [fresh]
    # Uids, Number, LastUpdate, WeightsSetRateLimit, then the stale Number read; every read after the reconnect is fresh.
    assert [s for s, _ in reads[:5]] == [stale] * 5
    assert reads[5:] and all(s is fresh for s, _ in reads[5:])


@pytest.mark.asyncio
async def test_still_frozen_after_reconnect_does_not_trust_stale_reads(monkeypatch):
    # Head stays at 100 through one reconnect, then advances after a second one.
    monkeypatch.setattr(weights_module, "query_substrate", _fake_chain([100, 100, 100, 100, 300], last_update=99))
    get_substrate = MagicMock(side_effect=lambda subtensor_address: MagicMock(url=subtensor_address))
    monkeypatch.setattr(weights_module.interface, "get_substrate", get_substrate)
    monkeypatch.setattr(weights_module.asyncio, "sleep", AsyncMock())
    set_weights = AsyncMock(return_value=True)
    monkeypatch.setattr(weights_module, "_get_and_set_weights", set_weights)

    config, _ = _config()
    await weights_module.set_weights_periodically(config, just_once=True)

    assert get_substrate.call_count == 2
    set_weights.assert_awaited_once()


@pytest.mark.asyncio
async def test_advancing_chain_head_does_not_reconnect(monkeypatch):
    monkeypatch.setattr(weights_module, "query_substrate", _fake_chain([100, 300], last_update=99))
    get_substrate = MagicMock()
    monkeypatch.setattr(weights_module.interface, "get_substrate", get_substrate)
    monkeypatch.setattr(weights_module.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(weights_module, "_get_and_set_weights", AsyncMock(return_value=True))

    config, stale = _config()
    await weights_module.set_weights_periodically(config, just_once=True)

    get_substrate.assert_not_called()
    assert config.substrate is stale
