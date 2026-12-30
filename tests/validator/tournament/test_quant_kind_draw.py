"""The kind draw: every compression slot of a quant tournament draws free, fixed, mixed precision or MLX."""

import uuid
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

from core.models.quant_models import LAUNCH_QUANT_FORMATS
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantKind
from core.models.quant_models import QuantMixedFormat
from core.models.quant_models import QuantMlxFormat
from core.models.quant_models import quant_kind_of
from core.models.task_models import TaskType
from validator.scoring.constants import QUANT_NATS_BUDGET_CHOICES
from validator.tasks.models import ChatRawTask
from validator.tasks.models import InstructTextRawTask
from validator.tournament import constants as t_cst
from validator.tournament import quant_kind_draw
from validator.tournament import seed_tasks
from validator.tournament import task_creator
from validator.tournament.crown import HeadToHead
from validator.tournament.crown import crown_verdict
from validator.tournament.crown import fixed_head_to_head
from validator.tournament.crown import freeform_head_to_head
from validator.tournament.models import BOSS_ROUND_SEED_ROLES
from validator.tournament.models import QUANT_SLOT_BY_SEED_ROLE
from validator.tournament.models import QUANT_SLOT_SPECS
from validator.tournament.models import HeadToHeadOutcome
from validator.tournament.models import QuantDrawKind
from validator.tournament.models import QuantKindOption
from validator.tournament.models import QuantSourceSlot
from validator.tournament.quant_kind_draw import quant_slot_draw
from validator.tournament.quant_nats_budget import slot_nats_budget


TOURNAMENT_IDS = [f"tourn_{i:04d}" for i in range(600)]
SLOTS = t_cst.QUANT_KIND_DRAW_SLOTS
# The kinds before GGUF joined. The draws pinned here are of these four kinds; GGUF's are pinned in test_quant_gguf_draw.py.
DRAW_KINDS = tuple(draw_kind for draw_kind in t_cst.QUANT_DRAW_KINDS if draw_kind.kind != QuantKind.GGUF)
KINDS = [draw_kind.kind for draw_kind in DRAW_KINDS]
# The first tournaments whose two free slots drew the same budget, and the budgets they end up with.
PINNED_REPEATS = [("tourn_0001", [0.04, 0.0]), ("tourn_0011", [0.03, 0.0]), ("tourn_0014", [0.0, 0.03])]
# The same for the slots of tournaments created before BOSS_R2_FIXED replaced BOSS_CONTINUOUS_FIXED.
PREVIOUS_PINNED_REPEATS = [("tourn_0001", [0.04, 0.0]), ("tourn_0011", [0.03, 0.0]), ("tourn_0017", [0.0, 0.05])]
WIDTH_KEYS = {option.quant_format: option.width_key for draw_kind in DRAW_KINDS for option in draw_kind.options}


def draw_quant_kinds(tournament_id: str, kinds=DRAW_KINDS, **kwargs):
    return quant_kind_draw.draw_quant_kinds(tournament_id, kinds, **kwargs)


def _passes(tournament_id: str) -> list[list]:
    """The tournament's draws, slot order, split where a kind first repeats (a new pass of the kind pool)."""
    passes, seen = [[]], set()
    for slot in SLOTS:
        draw = draw_quant_kinds(tournament_id)[slot]
        if draw.kind in seen:
            passes.append([])
            seen = set()
        seen.add(draw.kind)
        passes[-1].append(draw)
    return passes


class TestTheData:
    def test_the_draw_covers_every_slot_a_tournament_creates(self) -> None:
        created = {QUANT_SLOT_BY_SEED_ROLE[role] for role in BOSS_ROUND_SEED_ROLES} | {
            spec.slot for spec in t_cst.QUANT_ROUND_PLAN
        }

        assert set(SLOTS) == created
        assert len(SLOTS) == len(set(SLOTS)) == 7

    def test_slot_order_is_pinned(self) -> None:
        # The draw goes slot by slot: reordering changes the tasks of running tournaments. Add new slots at the end.
        assert [slot.value for slot in SLOTS] == [
            "r1",
            "r2",
            "r3",
            "boss_r2_freeform",
            "boss_r3_fixed",
            "boss_continuous_freeform",
            "boss_r2_fixed",
        ]

    def test_the_previous_slots_differ_only_in_the_last_slot(self) -> None:
        assert t_cst.PREVIOUS_QUANT_KIND_DRAW_SLOTS[:-1] == SLOTS[:-1]
        assert t_cst.PREVIOUS_QUANT_KIND_DRAW_SLOTS[-1] == QuantSourceSlot.BOSS_CONTINUOUS_FIXED

    def test_the_kinds_and_their_options(self) -> None:
        options = {draw_kind.kind: [option.quant_format for option in draw_kind.options] for draw_kind in DRAW_KINDS}

        assert options == {
            QuantKind.FREE: [None],
            QuantKind.FIXED: list(LAUNCH_QUANT_FORMATS),
            QuantKind.MIXED: list(QuantMixedFormat),
            QuantKind.MLX: list(QuantMlxFormat),
        }

    def test_there_are_enough_slots_for_every_kind_in_the_first_pass(self) -> None:
        assert len(SLOTS) >= len(t_cst.QUANT_DRAW_KINDS)

    def test_whole_bit_widths_are_shared_and_mixed_budgets_are_their_own(self) -> None:
        assert WIDTH_KEYS[QuantFormat.W3A16_ASYM_G128] == WIDTH_KEYS[QuantMlxFormat.MLX_3BIT_G64] == "3"
        assert WIDTH_KEYS[QuantFormat.W2A16_SYM_G64] == WIDTH_KEYS[QuantMlxFormat.MLX_2BIT_G32] == "2"
        assert WIDTH_KEYS[QuantMlxFormat.MLX_4BIT_G128] == "4"
        mixed = {WIDTH_KEYS[quant_format] for quant_format in QuantMixedFormat}
        assert len(mixed) == 3 and not mixed & {"2", "3", "4"}

    def test_an_option_states_its_bit_width(self) -> None:
        widths = {option.quant_format: option.bit_width for kind in DRAW_KINDS for option in kind.options}

        assert widths[None] is None
        assert widths[QuantMixedFormat.MIXED_2_5] == 2.5
        assert widths[QuantMlxFormat.MLX_4BIT_G32] == 4
        assert widths[QuantFormat.W2A16_ASYM_G32] == 2


class TestTheDraw:
    @pytest.mark.parametrize("tournament_id", TOURNAMENT_IDS[:50])
    def test_every_slot_gets_a_kind_and_an_option_of_that_kind(self, tournament_id) -> None:
        draws = draw_quant_kinds(tournament_id)

        assert list(draws) == list(SLOTS)
        for slot, draw in draws.items():
            assert draw.slot == slot
            if draw.kind == QuantKind.FREE:
                assert draw.quant_format is None and draw.bit_width is None
            else:
                assert quant_kind_of(draw.quant_format.spec()) == draw.kind
                assert draw.bit_width is not None

    def test_the_first_pass_uses_every_kind_once(self) -> None:
        for tournament_id in TOURNAMENT_IDS:
            draws = draw_quant_kinds(tournament_id)
            first_pass = [draws[slot].kind for slot in SLOTS[: len(KINDS)]]
            assert sorted(first_pass) == sorted(KINDS)

    def test_no_kind_repeats_within_a_pass(self) -> None:
        for tournament_id in TOURNAMENT_IDS:
            for draw_pass in _passes(tournament_id):
                kinds = [draw.kind for draw in draw_pass]
                assert len(kinds) == len(set(kinds))

    def test_a_later_pass_never_reuses_a_width_already_picked(self) -> None:
        for tournament_id in TOURNAMENT_IDS:
            draws = draw_quant_kinds(tournament_id)
            used = {WIDTH_KEYS[draws[slot].quant_format] for slot in SLOTS[: len(KINDS)]} - {None}
            for slot in SLOTS[len(KINDS) :]:
                width = WIDTH_KEYS[draws[slot].quant_format]
                assert width is None or width not in used
                used.add(width)

    def test_free_may_repeat_and_every_tournament_has_a_free_slot(self) -> None:
        free_counts = Counter(
            sum(draw.kind == QuantKind.FREE for draw in draw_quant_kinds(tournament_id).values())
            for tournament_id in TOURNAMENT_IDS
        )

        assert set(free_counts) == {1, 2}

    def test_every_kind_format_and_slot_combination_comes_up(self) -> None:
        seen_kinds = {slot: set() for slot in SLOTS}
        seen_formats = set()
        for tournament_id in TOURNAMENT_IDS:
            for slot, draw in draw_quant_kinds(tournament_id).items():
                seen_kinds[slot].add(draw.kind)
                seen_formats.add(draw.quant_format)

        assert all(kinds == set(KINDS) for kinds in seen_kinds.values())
        assert seen_formats == set(WIDTH_KEYS)

    def test_the_draw_is_stable(self) -> None:
        assert [draw_quant_kinds(tid) for tid in TOURNAMENT_IDS[:50]] == [draw_quant_kinds(tid) for tid in TOURNAMENT_IDS[:50]]

    def test_known_draws_never_move(self) -> None:
        # Pinned: a change here moves the tasks of running tournaments.
        draws = draw_quant_kinds("tourn_1")

        assert [(draw.kind.value, draw.quant_format and draw.quant_format.value) for draw in draws.values()] == [
            ("free", None),
            ("mixed", "mixed-3.5bpw"),
            ("mlx", "mlx-2bit-g128"),
            ("fixed", "W2A16-asym-g32"),
            ("mixed", "mixed-2.5bpw"),
            ("free", None),
            ("mlx", "mlx-3bit-g128"),
        ]
        assert [draw.nats_budget for draw in draws.values()] == [0.0, None, None, None, None, 0.03, None]

    def test_known_draws_of_the_previous_slots_never_move(self) -> None:
        # Pinned: tournaments created before BOSS_R2_FIXED was added keep these tasks.
        draws = draw_quant_kinds("tourn_1", slots=t_cst.PREVIOUS_QUANT_KIND_DRAW_SLOTS)

        assert [(draw.kind.value, draw.quant_format and draw.quant_format.value) for draw in draws.values()] == [
            ("free", None),
            ("mixed", "mixed-3.5bpw"),
            ("mlx", "mlx-2bit-g128"),
            ("fixed", "W2A16-asym-g32"),
            ("mixed", "mixed-2.5bpw"),
            ("free", None),
            ("mlx", "mlx-4bit-g64"),
        ]
        assert [draw.nats_budget for draw in draws.values()] == [0.0, None, None, None, None, 0.03, None]

    def test_the_first_six_slots_draw_the_same_under_both_slot_tuples(self) -> None:
        for tournament_id in TOURNAMENT_IDS:
            now = draw_quant_kinds(tournament_id)
            previous = draw_quant_kinds(tournament_id, slots=t_cst.PREVIOUS_QUANT_KIND_DRAW_SLOTS)
            assert [now[slot] for slot in SLOTS[:-1]] == [previous[slot] for slot in SLOTS[:-1]]

    def test_task_type_follows_the_kind(self) -> None:
        for draw in draw_quant_kinds("tourn_1").values():
            expected = TaskType.QUANTFREEFORMTASK if draw.kind == QuantKind.FREE else TaskType.QUANTFIXEDTASK
            assert draw.task_type == expected

    def test_a_kind_out_of_widths_is_skipped_for_the_pass(self) -> None:
        two = QuantKindOption(quant_format=QuantFormat.W2A16_ASYM_G64, bit_width=2, width_key="2")
        kinds = (
            QuantDrawKind(kind=QuantKind.FREE, options=(QuantKindOption(),)),
            QuantDrawKind(kind=QuantKind.FIXED, options=(two,)),
        )

        for tournament_id in TOURNAMENT_IDS[:50]:
            kinds_drawn = [draw.kind for draw in draw_quant_kinds(tournament_id, kinds).values()]
            assert sorted(kinds_drawn[:2]) == [QuantKind.FIXED, QuantKind.FREE]
            assert kinds_drawn[2:] == [QuantKind.FREE] * 5

    def test_a_draw_without_a_widthless_kind_is_refused(self) -> None:
        kinds = tuple(draw_kind for draw_kind in DRAW_KINDS if draw_kind.kind != QuantKind.FREE)

        with pytest.raises(ValueError):
            draw_quant_kinds("tourn_1", kinds)

    def test_a_new_kind_is_one_entry(self) -> None:
        # Stands in for a kind added later: its entry alone puts it in the first pass of every tournament.
        without_mlx = tuple(draw_kind for draw_kind in t_cst.QUANT_DRAW_KINDS if draw_kind.kind != QuantKind.MLX)

        for tournament_id in TOURNAMENT_IDS[:50]:
            before = draw_quant_kinds(tournament_id, without_mlx)
            after = draw_quant_kinds(tournament_id, t_cst.QUANT_DRAW_KINDS)
            assert QuantKind.MLX not in {draw.kind for draw in before.values()}
            assert QuantKind.MLX in {draw.kind for draw in list(after.values())[: len(t_cst.QUANT_DRAW_KINDS)]}


class TestFreeSlotBudgets:
    def test_a_free_slot_has_a_budget_and_no_other_slot_does(self) -> None:
        for tournament_id in TOURNAMENT_IDS:
            for draw in draw_quant_kinds(tournament_id).values():
                if draw.kind == QuantKind.FREE:
                    assert draw.nats_budget in QUANT_NATS_BUDGET_CHOICES
                else:
                    assert draw.nats_budget is None

    def test_every_tournament_has_a_budget_zero_free_task(self) -> None:
        for tournament_id in TOURNAMENT_IDS:
            budgets = [draw.nats_budget for draw in draw_quant_kinds(tournament_id).values() if draw.kind == QuantKind.FREE]
            assert 0.0 in budgets

    def test_a_budget_is_the_budget_draw_over_the_free_slots_unless_that_repeats_one(self) -> None:
        redrawn = 0
        for tournament_id in TOURNAMENT_IDS:
            draws = draw_quant_kinds(tournament_id)
            free_slots = tuple(slot for slot in SLOTS if draws[slot].kind == QuantKind.FREE)
            plain = [slot_nats_budget(tournament_id, slot, free_slots) for slot in free_slots]
            drawn = [draws[slot].nats_budget for slot in free_slots]
            if len(set(plain)) == len(plain):
                assert drawn == plain
            else:
                redrawn += 1
                assert sorted(drawn)[0] == 0.0 and drawn != plain
                # The budget-0 slot keeps 0 and only one slot moves.
                assert sum(a != b for a, b in zip(drawn, plain)) == 1

        assert redrawn > 0

    def test_two_free_slots_never_share_a_budget(self) -> None:
        pairs = 0
        for tournament_id in TOURNAMENT_IDS:
            budgets = [draw.nats_budget for draw in draw_quant_kinds(tournament_id).values() if draw.kind == QuantKind.FREE]
            assert len(set(budgets)) == len(budgets)
            pairs += len(budgets) == 2

        assert pairs > 100

    def test_distinct_budgets_for_any_number_of_free_slots(self) -> None:
        for count in range(1, len(SLOTS) + 1):
            for tournament_id in TOURNAMENT_IDS[:100]:
                budgets = quant_kind_draw.free_slot_budgets(tournament_id, SLOTS[:count])
                values = list(budgets.values())
                assert list(budgets) and set(budgets) == set(SLOTS[:count])
                assert values.count(0.0) >= 1 and set(values) <= set(QUANT_NATS_BUDGET_CHOICES)
                # Six budgets: up to six free slots are all different; a seventh has to repeat one.
                assert len(set(values)) == min(count, len(QUANT_NATS_BUDGET_CHOICES))
                assert budgets == quant_kind_draw.free_slot_budgets(tournament_id, SLOTS[:count])

    def test_no_free_slots_no_budgets(self) -> None:
        assert quant_kind_draw.free_slot_budgets("tourn_1", ()) == {}

    def test_a_known_repeat_is_redrawn_the_same_way_every_time(self) -> None:
        # Pinned: a change here moves the budget of tasks in running tournaments.
        repeats = []
        for tournament_id in TOURNAMENT_IDS:
            draws = draw_quant_kinds(tournament_id)
            free_slots = tuple(slot for slot in SLOTS if draws[slot].kind == QuantKind.FREE)
            plain = [slot_nats_budget(tournament_id, slot, free_slots) for slot in free_slots]
            if len(set(plain)) != len(plain):
                repeats.append((tournament_id, [draws[slot].nats_budget for slot in free_slots]))

        assert repeats[:3] == PINNED_REPEATS

    def test_a_known_repeat_of_the_previous_slots_is_redrawn_the_same_way_every_time(self) -> None:
        slots = t_cst.PREVIOUS_QUANT_KIND_DRAW_SLOTS
        repeats = []
        for tournament_id in TOURNAMENT_IDS:
            draws = draw_quant_kinds(tournament_id, slots=slots)
            free_slots = tuple(slot for slot in slots if draws[slot].kind == QuantKind.FREE)
            plain = [slot_nats_budget(tournament_id, slot, free_slots) for slot in free_slots]
            if len(set(plain)) != len(plain):
                repeats.append((tournament_id, [draws[slot].nats_budget for slot in free_slots]))

        assert repeats[:3] == PREVIOUS_PINNED_REPEATS

    def test_a_second_free_slot_draws_its_own_budget(self) -> None:
        second_budgets = set()
        for tournament_id in TOURNAMENT_IDS:
            budgets = [draw.nats_budget for draw in draw_quant_kinds(tournament_id).values() if draw.kind == QuantKind.FREE]
            if len(budgets) == 2:
                second_budgets.update(budgets)

        assert second_budgets == set(QUANT_NATS_BUDGET_CHOICES)


class TestQuantSlotDraw:
    def test_every_tournament_draws(self) -> None:
        for tournament_id in TOURNAMENT_IDS[:50]:
            for slot in SLOTS:
                assert quant_slot_draw(tournament_id, slot) == quant_kind_draw.draw_quant_kinds(tournament_id)[slot]

    def test_the_previous_continuous_fixed_slot_draws_over_the_previous_slots(self) -> None:
        for tournament_id in TOURNAMENT_IDS[:50]:
            previous = draw_quant_kinds(tournament_id, t_cst.QUANT_DRAW_KINDS, slots=t_cst.PREVIOUS_QUANT_KIND_DRAW_SLOTS)
            assert (
                quant_slot_draw(tournament_id, QuantSourceSlot.BOSS_CONTINUOUS_FIXED)
                == previous[QuantSourceSlot.BOSS_CONTINUOUS_FIXED]
            )

    @pytest.mark.parametrize(
        "slot", [slot for slot in QuantSourceSlot if slot not in SLOTS and slot not in t_cst.PREVIOUS_QUANT_KIND_DRAW_SLOTS]
    )
    def test_a_slot_outside_the_draw_is_refused(self, slot) -> None:
        with pytest.raises(ValueError):
            quant_slot_draw("tourn_1", slot)


def _instruct_task() -> InstructTextRawTask:
    upstream = MagicMock(spec=InstructTextRawTask)
    upstream.task_id = uuid.uuid4()
    upstream.model_id = "org/text-model"
    return upstream


def _chat_task() -> ChatRawTask:
    upstream = MagicMock(spec=ChatRawTask)
    upstream.task_id = uuid.uuid4()
    upstream.model_id = "org/text-model"
    return upstream


class TestSlotWiring:
    @pytest.mark.parametrize("slot", SLOTS)
    async def test_a_seed_is_created_as_its_slot_was_drawn_and_a_redraw_agrees(
        self, monkeypatch, slot, quant_kind_fit_check
    ) -> None:
        calls = []

        async def fake_create(config, task_type, upstream, **kwargs):
            calls.append((task_type, kwargs["quant_format"], kwargs["nats_budget"]))
            return SimpleNamespace(task_id=uuid.uuid4())

        continuous = QUANT_SLOT_SPECS[slot].text_role.value == "text_continuous"
        monkeypatch.setattr(seed_tasks, "create_chained_quant_task", fake_create)
        monkeypatch.setattr(seed_tasks, "create_chained_continuous_quant_task", fake_create)
        upstream = _chat_task() if continuous else _instruct_task()
        monkeypatch.setattr(seed_tasks.task_sql, "get_task", AsyncMock(return_value=upstream))
        monkeypatch.setattr(seed_tasks, "get_continuous_sft_task_chunk", AsyncMock(return_value=SimpleNamespace(train_index=3)))
        text_seed = SimpleNamespace(task_id=upstream.task_id, role=QUANT_SLOT_SPECS[slot].text_role)
        role = QUANT_SLOT_SPECS[slot].quant_seed_role

        for tournament_id in TOURNAMENT_IDS[:12]:
            calls.clear()
            await seed_tasks.draw_compression_task(role, tournament_id, text_seed, MagicMock())
            await seed_tasks.draw_compression_task(role, tournament_id, text_seed, MagicMock())
            draw = quant_kind_draw.draw_quant_kinds(tournament_id)[slot]
            assert calls == [(draw.task_type, draw.quant_format, draw.nats_budget)] * 2
            assert quant_kind_fit_check.await_args.args == (upstream.model_id, draw.kind)

    @pytest.mark.parametrize("round_number", [1, 2, 3])
    async def test_a_round_task_without_its_seed_is_what_its_seed_was(
        self, monkeypatch, round_number, quant_kind_fit_check
    ) -> None:
        calls = []
        created_id = uuid.uuid4()

        async def fake_chained(config, task_type, upstream, **kwargs):
            calls.append((task_type, kwargs["quant_format"], kwargs["nats_budget"]))
            return SimpleNamespace(task_id=created_id)

        monkeypatch.setattr(task_creator, "create_chained_quant_task", fake_chained)
        monkeypatch.setattr(task_creator.quant_sources, "bind_quant_source_tournament", AsyncMock(return_value=MagicMock()))
        monkeypatch.setattr(task_creator.quant_sources_sql, "get_live_quant_task_source", AsyncMock(return_value=None))
        monkeypatch.setattr(
            task_creator.quant_sources, "slot_text_seed", AsyncMock(return_value=SimpleNamespace(task_id=uuid.uuid4()))
        )
        monkeypatch.setattr(task_creator.task_sql, "get_task", AsyncMock(return_value=_instruct_task()))
        monkeypatch.setattr(task_creator.quant_sources, "new_task_source", MagicMock())
        monkeypatch.setattr(
            task_creator.quant_sources, "record_new_quant_task", AsyncMock(return_value=SimpleNamespace(quant_task_id=created_id))
        )
        monkeypatch.setattr(task_creator.tournament_sql, "get_tournament_task_by_task_id", AsyncMock(return_value=MagicMock()))
        slot = t_cst.QUANT_ROUND_PLAN[round_number - 1].slot

        for tournament_id in TOURNAMENT_IDS[:12]:
            calls.clear()
            round_data = SimpleNamespace(round_id=f"{tournament_id}_round_00{round_number}", round_number=round_number)
            await task_creator._create_round_task_without_boss(round_data, tournament_id, MagicMock())
            draw = quant_kind_draw.draw_quant_kinds(tournament_id)[slot]
            assert calls == [(draw.task_type, draw.quant_format, draw.nats_budget)]
            assert quant_kind_fit_check.await_args.args[1] == draw.kind


class TestTheCrownOverAnyMixOfKinds:
    """The crown rule counts wins and non-wins task by task, each decided by its own type, so any drawn mix is decided."""

    def _head_to_heads(self, tournament_id: str, outcome: HeadToHeadOutcome) -> list[HeadToHead]:
        return [
            HeadToHead(
                task_id=str(uuid.uuid4()),
                label=slot.value,
                task_type=draw.task_type,
                boss_score=1.0,
                challenger_score=0.9,
                outcome=outcome,
                deficit=0.0,
                reason="test",
            )
            for slot, draw in quant_kind_draw.draw_quant_kinds(tournament_id).items()
        ]

    def test_the_decided_task_count_is_the_same_for_every_mix(self) -> None:
        mixes = set()
        for tournament_id in TOURNAMENT_IDS[:200]:
            results = self._head_to_heads(tournament_id, HeadToHeadOutcome.WIN)
            mixes.add(sum(result.task_type == TaskType.QUANTFREEFORMTASK for result in results))
            assert len(results) == len(t_cst.QUANT_ROUND_PLAN) + t_cst.FINAL_ROUND_QUANT_TASKS
            assert crown_verdict(results).crowned_if_complete

        assert mixes == {1, 2}

    def test_a_challenger_beyond_on_every_task_never_takes_the_crown(self) -> None:
        for tournament_id in TOURNAMENT_IDS[:50]:
            assert not crown_verdict(self._head_to_heads(tournament_id, HeadToHeadOutcome.BEYOND)).crowned_if_complete

    def test_a_missing_challenger_entry_is_beyond_on_either_track(self) -> None:
        assert fixed_head_to_head("t", "fixed", 1.0, None, None, False).outcome == HeadToHeadOutcome.BEYOND
        assert freeform_head_to_head("t", "free", None, None).outcome == HeadToHeadOutcome.BEYOND


PINNED_NATS_BUDGET_CHOICES = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05)


def test_free_budget_choices_are_pinned() -> None:
    """Free-slot budgets are recomputed from this list too: change it only between tournaments."""
    assert tuple(QUANT_NATS_BUDGET_CHOICES) == PINNED_NATS_BUDGET_CHOICES


def test_draw_option_lists_are_pinned() -> None:
    """The draw is recomputed from these lists, so changing one changes running tournaments' draws and replacements.

    Change a kind's options only between tournaments (and update this list in the same commit).
    """
    options = {
        draw_kind.kind.value: [
            option.quant_format.value if option.quant_format is not None else None for option in draw_kind.options
        ]
        for draw_kind in t_cst.QUANT_DRAW_KINDS
    }

    assert options == {
        "free": [None],
        "fixed": ["W3A16-asym-g128", "W3A16-sym-g128", "W2A16-asym-g128", "W2A16-asym-g64", "W2A16-sym-g64", "W2A16-asym-g32"],
        "mixed": ["mixed-2.5bpw", "mixed-3.0bpw", "mixed-3.5bpw"],
        "mlx": [
            "mlx-2bit-g32",
            "mlx-2bit-g64",
            "mlx-2bit-g128",
            "mlx-3bit-g32",
            "mlx-3bit-g64",
            "mlx-3bit-g128",
            "mlx-4bit-g32",
            "mlx-4bit-g64",
            "mlx-4bit-g128",
        ],
        "gguf": [
            "gguf-Q2_K",
            "gguf-IQ2_XXS",
            "gguf-IQ2_XS",
            "gguf-IQ2_S",
            "gguf-IQ2_M",
            "gguf-Q3_K_M",
            "gguf-IQ3_XXS",
            "gguf-IQ3_XS",
            "gguf-IQ3_S",
            "gguf-IQ3_M",
            "gguf-Q4_K_M",
            "gguf-IQ4_XS",
        ],
    }
