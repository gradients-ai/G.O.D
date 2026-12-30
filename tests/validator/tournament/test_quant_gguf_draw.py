"""The GGUF kind in the kind draw: one named file type per task, by width class."""

import pytest

from core.models.quant_models import QuantGgufFormat
from core.models.quant_models import QuantKind
from core.models.task_models import TaskType
from validator.tournament import constants as t_cst
from validator.tournament.affine_quant import affine_slot
from validator.tournament.quant_kind_draw import draw_quant_kinds
from validator.tournament.quant_kind_draw import quant_slot_draw


TOURNAMENT_IDS = [f"tourn_{i:04d}" for i in range(300)]
SLOTS = t_cst.QUANT_KIND_DRAW_SLOTS
GGUF_KIND = next(draw_kind for draw_kind in t_cst.QUANT_DRAW_KINDS if draw_kind.kind == QuantKind.GGUF)
PINNED_TOURN_1 = [
    ("mixed", "mixed-3.5bpw"),
    ("free", None),
    # The Affine slot of tourn_1 is R3: it draws GGUF like any slot (decoded, graded in vLLM). With GGUF excluded it swapped
    # with R2, the slot before it.
    ("gguf", "gguf-IQ2_XS"),
    ("mlx", "mlx-2bit-g64"),
    ("fixed", "W2A16-asym-g32"),
    ("mixed", "mixed-3.0bpw"),
    # The last slot is BOSS_R2_FIXED (it replaced BOSS_CONTINUOUS_FIXED, which drew gguf-IQ3_M here).
    ("gguf", "gguf-IQ3_XS"),
]


class TestTheEntry:
    def test_gguf_is_the_last_kind(self) -> None:
        assert t_cst.QUANT_DRAW_KINDS[-1] == GGUF_KIND

    def test_every_file_type_is_an_option_with_its_width_class(self) -> None:
        options = {option.quant_format: (option.bit_width, option.width_key) for option in GGUF_KIND.options}

        assert list(options) == list(QuantGgufFormat)
        assert options[QuantGgufFormat.GGUF_Q2_K] == options[QuantGgufFormat.GGUF_IQ2_M] == (2, "2")
        assert options[QuantGgufFormat.GGUF_Q3_K_M] == options[QuantGgufFormat.GGUF_IQ3_XXS] == (3, "3")
        assert options[QuantGgufFormat.GGUF_Q4_K_M] == options[QuantGgufFormat.GGUF_IQ4_XS] == (4, "4")

    def test_there_are_enough_slots_for_every_kind_in_the_first_pass(self) -> None:
        assert len(SLOTS) >= len(t_cst.QUANT_DRAW_KINDS)


class TestQuantSlotDraw:
    def test_every_tournament_draws_gguf(self) -> None:
        for tournament_id in TOURNAMENT_IDS[:50]:
            draws = [quant_slot_draw(tournament_id, slot) for slot in SLOTS]
            assert draws == list(draw_quant_kinds(tournament_id).values())
            assert QuantKind.GGUF in {draw.kind for draw in draws}


class TestTheDraw:
    @pytest.mark.parametrize("tournament_id", TOURNAMENT_IDS[:100])
    def test_every_tournament_has_each_kind_in_its_first_pass(self, tournament_id) -> None:
        draws = list(draw_quant_kinds(tournament_id).values())

        assert {draw.kind for draw in draws[: len(t_cst.QUANT_DRAW_KINDS)]} == set(QuantKind)

    @pytest.mark.parametrize("tournament_id", TOURNAMENT_IDS[:100])
    def test_a_gguf_slot_is_a_fixed_track_task_with_one_named_file_type(self, tournament_id) -> None:
        gguf = [draw for draw in draw_quant_kinds(tournament_id).values() if draw.kind == QuantKind.GGUF]

        assert gguf
        for draw in gguf:
            assert isinstance(draw.quant_format, QuantGgufFormat)
            assert draw.task_type == TaskType.QUANTFIXEDTASK
            assert draw.bit_width == draw.quant_format.spec().bits
            assert draw.nats_budget is None

    def test_a_repeat_never_takes_a_width_the_tournament_already_used(self) -> None:
        widths = {option.quant_format: option.width_key for kind in t_cst.QUANT_DRAW_KINDS for option in kind.options}
        n_kinds = len(t_cst.QUANT_DRAW_KINDS)

        for tournament_id in TOURNAMENT_IDS:
            draws = list(draw_quant_kinds(tournament_id).values())
            used = {widths[draw.quant_format] for draw in draws[:n_kinds]}
            for draw in draws[n_kinds:]:
                if draw.quant_format is not None:
                    assert widths[draw.quant_format] not in used
                    used.add(widths[draw.quant_format])

    def test_every_file_type_is_drawn(self) -> None:
        drawn = {
            draw.quant_format
            for tournament_id in TOURNAMENT_IDS
            for draw in draw_quant_kinds(tournament_id).values()
            if draw.kind == QuantKind.GGUF
        }

        assert drawn == set(QuantGgufFormat)

    def test_known_draws_never_move(self) -> None:
        # Pinned: a change here moves the tasks of running tournaments.
        draws = draw_quant_kinds("tourn_1")

        assert [(draw.kind.value, draw.quant_format and draw.quant_format.value) for draw in draws.values()] == PINNED_TOURN_1


class TestTheAffineSlot:
    """The Affine task decodes a GGUF file to bf16 and generates in vLLM (evaluators/quant_grade.py), so its slot draws GGUF
    like any slot. AFFINE_QUANT_EXCLUDED_KINDS is empty; the swap that keeps an excluded kind off the slot is tested with GGUF put
    back in it."""

    def test_nothing_is_excluded_and_the_affine_slot_draws_gguf_in_some_tournaments(self) -> None:
        assert t_cst.AFFINE_QUANT_EXCLUDED_KINDS == frozenset()
        affine_kinds = [draw_quant_kinds(tournament_id)[affine_slot(tournament_id)].kind for tournament_id in TOURNAMENT_IDS]

        assert QuantKind.GGUF in affine_kinds

    def test_an_excluded_kind_moves_only_a_draw_that_gave_it_to_the_affine_slot_and_only_by_a_swap_in_its_pass(
        self, monkeypatch
    ) -> None:
        old = {tournament_id: draw_quant_kinds(tournament_id) for tournament_id in TOURNAMENT_IDS}
        monkeypatch.setattr(t_cst, "AFFINE_QUANT_EXCLUDED_KINDS", frozenset({QuantKind.GGUF}))
        swapped = 0
        for tournament_id in TOURNAMENT_IDS:
            new, affine = draw_quant_kinds(tournament_id), affine_slot(tournament_id)
            assert new[affine].kind != QuantKind.GGUF
            assert QuantKind.GGUF in {draw.kind for draw in new.values()}
            if old[tournament_id][affine].kind != QuantKind.GGUF:
                assert new == old[tournament_id]
                continue
            swapped += 1
            moved = [slot for slot in SLOTS if new[slot] != old[tournament_id][slot]]
            assert affine in moved and len(moved) == 2
            other = next(slot for slot in moved if slot != affine)
            assert abs(SLOTS.index(other) - SLOTS.index(affine)) == 1
            assert new[affine].quant_format == old[tournament_id][other].quant_format
            assert new[other].quant_format == old[tournament_id][affine].quant_format
        assert swapped
