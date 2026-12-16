"""The GGUF kind in the kind draw: drawn from its own date on, one named file type per task, by width class."""

from datetime import timedelta

import pytest

from core.models.quant_models import QuantGgufFormat
from core.models.quant_models import QuantKind
from core.models.task_models import TaskType
from validator.tournament import constants as t_cst
from validator.tournament import quant_kind_draw
from validator.tournament.quant_kind_draw import draw_quant_kinds
from validator.tournament.quant_kind_draw import quant_slot_draw


TOURNAMENT_IDS = [f"tourn_{i:04d}" for i in range(300)]
SLOTS = t_cst.QUANT_KIND_DRAW_SLOTS
FROM = t_cst.QUANT_GGUF_EFFECTIVE_FROM
BEFORE = FROM - timedelta(seconds=1)
GGUF_KIND = next(draw_kind for draw_kind in t_cst.QUANT_DRAW_KINDS if draw_kind.kind == QuantKind.GGUF)
PINNED_TOURN_1 = [
    ("mixed", "mixed-3.5bpw"),
    ("free", None),
    ("gguf", "gguf-IQ2_XS"),
    ("mlx", "mlx-2bit-g64"),
    ("fixed", "W2A16-asym-g32"),
    ("mixed", "mixed-3.0bpw"),
    ("gguf", "gguf-IQ3_M"),
]


class TestTheEntry:
    def test_gguf_is_the_last_kind_with_its_own_date(self) -> None:
        assert t_cst.QUANT_DRAW_KINDS[-1] == GGUF_KIND
        assert GGUF_KIND.effective_from == FROM > t_cst.QUANT_KIND_DRAW_EFFECTIVE_FROM

    def test_every_file_type_is_an_option_with_its_width_class(self) -> None:
        options = {option.quant_format: (option.bit_width, option.width_key) for option in GGUF_KIND.options}

        assert list(options) == list(QuantGgufFormat)
        assert options[QuantGgufFormat.GGUF_Q2_K] == options[QuantGgufFormat.GGUF_IQ2_M] == (2, "2")
        assert options[QuantGgufFormat.GGUF_Q3_K_M] == options[QuantGgufFormat.GGUF_IQ3_XXS] == (3, "3")
        assert options[QuantGgufFormat.GGUF_Q4_K_M] == options[QuantGgufFormat.GGUF_IQ4_XS] == (4, "4")

    def test_there_are_enough_slots_for_every_kind_in_the_first_pass(self) -> None:
        assert len(SLOTS) >= len(t_cst.QUANT_DRAW_KINDS)


class TestTheDateGate:
    def test_a_tournament_before_the_date_never_draws_gguf_and_keeps_its_draw(self) -> None:
        earlier_kinds = quant_kind_draw.tournament_draw_kinds(BEFORE)

        assert QuantKind.GGUF not in {draw_kind.kind for draw_kind in earlier_kinds}
        assert earlier_kinds == t_cst.QUANT_DRAW_KINDS[:-1]
        for tournament_id in TOURNAMENT_IDS[:50]:
            for slot in SLOTS:
                draw = quant_slot_draw(tournament_id, slot, BEFORE)
                assert draw.kind != QuantKind.GGUF
                assert draw == draw_quant_kinds(tournament_id, earlier_kinds)[slot]

    @pytest.mark.parametrize("created_at", [FROM, FROM.replace(tzinfo=None), FROM + timedelta(days=30)])
    def test_a_tournament_from_the_date_on_draws_every_kind(self, created_at) -> None:
        assert quant_kind_draw.tournament_draw_kinds(created_at) == t_cst.QUANT_DRAW_KINDS
        for slot in SLOTS:
            assert quant_slot_draw("tourn_1", slot, created_at) == draw_quant_kinds("tourn_1")[slot]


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
