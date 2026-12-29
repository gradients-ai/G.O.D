"""Round 3 of a seeded text tournament: one seeded coin per tournament picks the Affine or the verifiable maths GRPO
task (VERIFIABLE_GRPO_ROUND3_SHARE), the other kind is played when the drawn one cannot be created, and a replacement
keeps the kind of the task it replaces with the same fallback. Both creators are mocked; their own tests are
test_create_affine_grpo_task.py and test_create_verifiable_grpo_task.py."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.tournament import constants as t_cst
from validator.tournament import task_creator
from validator.tournament.task_creator import RoundGrpoKind
from validator.tournament.task_creator import round_three_grpo_kind


PINNED_DRAWS = {"tourn_a": "affine", "tourn_b": "verifiable", "tourn_c": "affine", "tourn_e": "verifiable"}


def _tournament_ids(n: int) -> list[str]:
    return [f"tourn_2026{i:06d}" for i in range(n)]


def _first_id_of(kind: RoundGrpoKind) -> str:
    return next(tid for tid in _tournament_ids(100) if round_three_grpo_kind(tid) == kind)


@pytest.fixture(autouse=True)
def _half(monkeypatch):
    monkeypatch.setattr(t_cst, "VERIFIABLE_GRPO_ROUND3_SHARE", 0.5)
    monkeypatch.setattr(task_creator, "_ROUND_GRPO_FALLBACK_ALERTED", set())


@pytest.fixture
def creators(monkeypatch):
    seams = SimpleNamespace(
        affine=AsyncMock(return_value=SimpleNamespace(task_id="affine-task", task_type=TaskType.GRPOTASK)),
        verifiable=AsyncMock(return_value=SimpleNamespace(task_id="verifiable-task", task_type=TaskType.GRPOTASK)),
        discord=AsyncMock(),
    )
    monkeypatch.setattr(task_creator, "create_affine_grpo_task", seams.affine)
    monkeypatch.setattr(task_creator, "create_verifiable_grpo_task", seams.verifiable)
    monkeypatch.setattr(task_creator, "send_to_discord", seams.discord)
    return seams


def _config() -> MagicMock:
    config = MagicMock()
    config.discord_url = "https://discord.example/webhook"
    return config


# ---- the coin ----


def test_the_coin_is_fixed_per_tournament():
    for tid in _tournament_ids(200):
        assert len({round_three_grpo_kind(tid) for _ in range(5)}) == 1


def test_the_coin_is_about_half_and_half_over_many_tournaments():
    kinds = [round_three_grpo_kind(str(uuid4())) for _ in range(4000)]
    share = kinds.count(RoundGrpoKind.VERIFIABLE) / len(kinds)
    assert 0.46 < share < 0.54  # ~6 standard deviations either side of 0.5


def test_the_coin_does_not_depend_on_the_process():
    # Seeded from the string itself (random.Random hashes a str seed with sha512, not hash()), so a restart or another
    # process draws the same kind. Pinned: a change of seeding would redraw tournaments already in flight.
    assert {tid: round_three_grpo_kind(tid).value for tid in PINNED_DRAWS} == PINNED_DRAWS


@pytest.mark.parametrize(("share", "kind"), [(0.0, RoundGrpoKind.AFFINE), (1.0, RoundGrpoKind.VERIFIABLE)])
def test_a_share_of_zero_or_one_always_draws_one_kind(share, kind):
    assert {round_three_grpo_kind(tid, share=share) for tid in _tournament_ids(300)} == {kind}


def test_the_share_constant_is_one_half():
    assert t_cst.VERIFIABLE_GRPO_ROUND3_SHARE == 0.5


# ---- creation and fallback ----


@pytest.mark.parametrize("kind", list(RoundGrpoKind))
async def test_round_three_creates_the_drawn_kind(creators, kind):
    tid = _first_id_of(kind)

    task = await task_creator.create_text_round_grpo_task(tid, f"{tid}_round_003", _config())

    assert task.task_id == f"{kind.value}-task"
    by_kind = {RoundGrpoKind.AFFINE: creators.affine, RoundGrpoKind.VERIFIABLE: creators.verifiable}
    drawn = by_kind.pop(kind)
    (other,) = by_kind.values()
    drawn.assert_awaited_once()
    other.assert_not_awaited()
    creators.discord.assert_not_awaited()


async def test_a_drawn_verifiable_task_without_a_build_plays_the_affine_task(creators):
    tid = _first_id_of(RoundGrpoKind.VERIFIABLE)
    creators.verifiable.side_effect = ValueError("the content service has no verifiable GRPO a build (HTTP 404)")

    task = await task_creator.create_text_round_grpo_task(tid, f"{tid}_round_003", _config())

    assert task.task_id == "affine-task"
    creators.discord.assert_awaited_once()
    message = creators.discord.await_args.kwargs["message"]
    assert tid in message and "verifiable GRPO task cannot be created" in message and "affine GRPO task is played" in message


async def test_a_drawn_affine_task_without_a_build_plays_the_verifiable_task(creators):
    tid = _first_id_of(RoundGrpoKind.AFFINE)
    creators.affine.side_effect = ValueError("Affine GRPO build 8 is too stale")

    task = await task_creator.create_text_round_grpo_task(tid, f"{tid}_round_003", _config())

    assert task.task_id == "verifiable-task"
    creators.affine.assert_awaited_once()
    assert "affine GRPO task cannot be created" in creators.discord.await_args.kwargs["message"]


async def test_the_fallback_alerts_once_per_tournament(creators):
    tid = _first_id_of(RoundGrpoKind.VERIFIABLE)
    creators.verifiable.side_effect = ValueError("no build")

    for _ in range(3):
        await task_creator.create_text_round_grpo_task(tid, f"{tid}_round_003", _config())

    creators.discord.assert_awaited_once()


async def test_neither_kind_holds_the_round_and_tries_the_drawn_kind_first_again(creators):
    tid = _first_id_of(RoundGrpoKind.VERIFIABLE)
    order = []

    def refuse(kind):
        def create(config):
            order.append(kind)
            raise ValueError(f"no {kind} build")

        return create

    creators.verifiable.side_effect = refuse("verifiable")
    creators.affine.side_effect = refuse("affine")

    for _ in range(2):
        with pytest.raises(RuntimeError, match="cannot be created yet"):
            await task_creator.create_text_round_grpo_task(tid, f"{tid}_round_003", _config())

    assert order == ["verifiable", "affine", "verifiable", "affine"]
    creators.discord.assert_not_awaited()


async def test_no_presigned_url_reaches_the_fallback_alert(creators):
    tid = _first_id_of(RoundGrpoKind.VERIFIABLE)
    creators.verifiable.side_effect = ValueError("bad file https://s3.example/x.jsonl?X-Amz-Signature=secret")

    await task_creator.create_text_round_grpo_task(tid, f"{tid}_round_003", _config())

    assert "secret" not in creators.discord.await_args.kwargs["message"]


# ---- the kind of an existing task ----


def _grpo_task(model_id: str = t_cst.AFFINE_GRPO_MODEL_ID) -> SimpleNamespace:
    return SimpleNamespace(
        task_id=uuid4(),
        task_type=TaskType.GRPOTASK,
        model_id=model_id,
        model_params_count=9_000_000_000,
        status=TaskStatus.PREP_TASK_FAILURE.value,
    )


async def test_a_task_with_a_verifiable_build_record_is_verifiable(monkeypatch):
    monkeypatch.setattr(task_creator, "get_verifiable_grpo_task_build", AsyncMock(return_value=object()))
    assert await task_creator.round_grpo_kind_of(_grpo_task(), "db") == RoundGrpoKind.VERIFIABLE


async def test_a_task_on_the_affine_model_without_a_verifiable_record_is_affine(monkeypatch):
    monkeypatch.setattr(task_creator, "get_verifiable_grpo_task_build", AsyncMock(return_value=None))
    assert await task_creator.round_grpo_kind_of(_grpo_task(), "db") == RoundGrpoKind.AFFINE


async def test_any_other_task_has_no_round_grpo_kind(monkeypatch):
    lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(task_creator, "get_verifiable_grpo_task_build", lookup)
    assert await task_creator.round_grpo_kind_of(_grpo_task(model_id="org/other-grpo"), "db") is None
    lookup.assert_not_awaited()


# ---- replacement ----


@pytest.mark.parametrize("kind", list(RoundGrpoKind))
async def test_a_same_type_replacement_keeps_the_kind(creators, monkeypatch, kind):
    record = object() if kind == RoundGrpoKind.VERIFIABLE else None
    monkeypatch.setattr(task_creator, "get_verifiable_grpo_task_build", AsyncMock(return_value=record))

    new = await task_creator.create_new_task_of_same_type(_grpo_task(), _config())

    assert new.task_id == f"{kind.value}-task"


async def test_a_same_type_replacement_falls_back_to_the_other_kind(creators, monkeypatch):
    monkeypatch.setattr(task_creator, "get_verifiable_grpo_task_build", AsyncMock(return_value=object()))
    creators.verifiable.side_effect = ValueError("verifiable build 3 is gone")

    new = await task_creator.create_new_task_of_same_type(_grpo_task(), _config())

    assert new.task_id == "affine-task"
    creators.discord.assert_awaited_once()


def _patch_seeded_round_replacement(monkeypatch, original):
    monkeypatch.setattr(task_creator.task_sql, "get_task", AsyncMock(return_value=original))
    monkeypatch.setattr(task_creator.seeds_sql, "is_seeded_text_tournament", AsyncMock(return_value=True))
    monkeypatch.setattr(task_creator.task_sql, "get_nodes_assigned_to_task", AsyncMock(return_value=[]))
    monkeypatch.setattr(task_creator.task_sql, "detach_task_from_tournament", AsyncMock())
    register = AsyncMock()
    monkeypatch.setattr(task_creator, "_create_and_register_tournament_task", register)
    return register


@pytest.mark.parametrize("kind", list(RoundGrpoKind))
async def test_the_round_three_replacement_keeps_the_replaced_tasks_kind_whatever_the_coin(creators, monkeypatch, kind):
    original = _grpo_task()
    register = _patch_seeded_round_replacement(monkeypatch, original)
    record = object() if kind == RoundGrpoKind.VERIFIABLE else None
    monkeypatch.setattr(task_creator, "get_verifiable_grpo_task_build", AsyncMock(return_value=record))
    other = RoundGrpoKind.AFFINE if kind == RoundGrpoKind.VERIFIABLE else RoundGrpoKind.VERIFIABLE
    tid = _first_id_of(other)  # the coin drew the other kind: the round fell back, and the replacement keeps what it plays

    new_id = await task_creator.replace_tournament_task(
        str(original.task_id), tid, f"{tid}_round_003", f"{tid}_round_003_group_001", None, _config()
    )

    assert new_id == f"{kind.value}-task"
    assert register.await_args.args[0].task_id == f"{kind.value}-task"


async def test_the_round_three_replacement_falls_back_to_the_other_kind(creators, monkeypatch):
    original = _grpo_task()
    _patch_seeded_round_replacement(monkeypatch, original)
    monkeypatch.setattr(task_creator, "get_verifiable_grpo_task_build", AsyncMock(return_value=None))
    creators.affine.side_effect = ValueError("Affine GRPO build 8 locked out")
    tid = _first_id_of(RoundGrpoKind.AFFINE)

    new_id = await task_creator.replace_tournament_task(
        str(original.task_id), tid, f"{tid}_round_003", f"{tid}_round_003_group_001", None, _config()
    )

    assert new_id == "verifiable-task"
    creators.discord.assert_awaited_once()


async def test_the_round_three_replacement_raises_when_neither_kind_can_be_created(creators, monkeypatch):
    original = _grpo_task()
    register = _patch_seeded_round_replacement(monkeypatch, original)
    monkeypatch.setattr(task_creator, "get_verifiable_grpo_task_build", AsyncMock(return_value=None))
    creators.affine.side_effect = ValueError("a")
    creators.verifiable.side_effect = ValueError("v")

    with pytest.raises(RuntimeError, match="cannot be created yet"):
        await task_creator.replace_tournament_task(
            str(original.task_id), "tourn", "tourn_round_003", "tourn_round_003_group_001", None, _config()
        )

    register.assert_not_awaited()
