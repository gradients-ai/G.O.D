"""The private winner copy is bound to the winner, never pushed into a public repo, and published only if it is theirs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

import validator.tournament.repo_uploader as ru


CONFIG = SimpleNamespace(github_token="t", github_username="org")
WINNER = "5Winner"
OTHER = "5Other"


def _repo(hotkey: str, private: bool = True) -> dict:
    return {"description": f"G.O.D Text Tournament Position 1 - tid - Participant: {hotkey}", "private": private}


@pytest.fixture
def gh(monkeypatch):
    state = SimpleNamespace(
        get=AsyncMock(return_value=None),
        has_main=AsyncMock(return_value=True),
        create=AsyncMock(return_value={"clone_url": "https://github.com/org/x.git"}),
        describe=AsyncMock(return_value=True),
        visibility=AsyncMock(return_value=True),
        push=MagicMock(),
    )
    monkeypatch.setattr(ru, "get_repository", state.get)
    monkeypatch.setattr(ru, "repository_has_branch", state.has_main)
    monkeypatch.setattr(ru, "create_github_repository", state.create)
    monkeypatch.setattr(ru, "update_repository_description", state.describe)
    monkeypatch.setattr(ru, "set_repository_visibility", state.visibility)
    monkeypatch.setattr(ru, "clone_and_push_repository", state.push)
    return state


async def _backup():
    return await ru.backup_participant_repository_privately("tid", "text", WINNER, "https://github.com/m/r", "abc", CONFIG, 1)


async def test_a_new_backup_is_created_private_and_pushed(gh):
    assert await _backup()
    assert gh.create.await_args.kwargs["private"] is True
    gh.push.assert_called_once()


async def test_an_existing_copy_of_the_winner_is_left_alone(gh):
    gh.get.return_value = _repo(WINNER)
    assert await _backup()
    gh.push.assert_not_called()


async def test_a_copy_of_an_earlier_winner_is_overwritten(gh):
    gh.get.return_value = _repo(OTHER)
    assert await _backup()
    gh.describe.assert_awaited_once()
    assert gh.describe.await_args.args[1].endswith(f"Participant: {WINNER}")
    gh.push.assert_called_once()


async def test_never_backs_up_into_a_public_repo(gh):
    gh.get.return_value = _repo(OTHER, private=False)
    assert await _backup() is None
    gh.push.assert_not_called()


async def test_a_failed_lookup_is_not_read_as_missing(gh):
    gh.get.side_effect = ru.GitHubLookupError("403")
    assert await _backup() is None
    gh.create.assert_not_awaited()
    gh.push.assert_not_called()


async def test_publish_makes_the_winners_copy_public(gh):
    gh.get.return_value = _repo(WINNER)
    assert await ru.publish_participant_repository("tid", "text", WINNER, CONFIG, 1) == "https://github.com/org/god-text-tid-position-1.git"
    gh.visibility.assert_awaited_once_with("god-text-tid-position-1", False, "t", "org")


async def test_publish_skips_the_change_when_already_public(gh):
    gh.get.return_value = _repo(WINNER, private=False)
    assert await ru.publish_participant_repository("tid", "text", WINNER, CONFIG, 1)
    gh.visibility.assert_not_awaited()


@pytest.mark.parametrize(
    "repo, has_main, visibility_ok",
    [
        pytest.param(None, True, True, id="no copy"),
        pytest.param(_repo(OTHER), True, True, id="copy of someone else"),
        pytest.param(_repo(WINNER), False, True, id="empty copy"),
        pytest.param(_repo(WINNER), True, False, id="visibility change refused"),
    ],
)
async def test_publish_returns_none_when_it_cannot_publish_the_winners_copy(gh, repo, has_main, visibility_ok):
    gh.get.return_value = repo
    gh.has_main.return_value = has_main
    gh.visibility.return_value = visibility_ok
    assert await ru.publish_participant_repository("tid", "text", WINNER, CONFIG, 1) is None


async def test_the_fallback_upload_makes_a_private_repo_public_only_after_the_push(gh, monkeypatch):
    monkeypatch.setattr(ru, "repository_exists", AsyncMock(return_value=True))
    gh.get.return_value = _repo(OTHER)
    order = []
    gh.push.side_effect = lambda *a, **k: order.append("push")
    gh.visibility.side_effect = lambda *a, **k: order.append("public") or True

    assert await ru.upload_tournament_participant_repository("tid", "text", WINNER, "https://github.com/m/r", "abc", CONFIG, 1)
    assert order == ["push", "public"]
