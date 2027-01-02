"""The answer-item rule draw: weights and shares, pairing limits, fits, determinism, and that a letter item's rules never
read its gold."""

import random
from collections import Counter

import pytest

from ops.tools.side_tournament import answer_item_rules as air
from ops.tools.side_tournament.build_if_dataset import CONSTRAINTS
from ops.tools.side_tournament.build_if_dataset import compatible
from validator.tasks.rewards.answer_rules import validate_answer_rows


L_STEM = "Which gas makes up most of the Earth's atmosphere by volume today, as measured at sea level?"
L_OPTIONS = ["Oxygen gas", "Nitrogen gas", "Argon gas", "Carbon dioxide"]
N_STEM = "A shop sells 12 apples for 3 dollars each and 5 pears for 2 dollars each. How much money does it make in total?"
MARKUP = {
    "own:option_table",
    "own:working_table",
    "own:bullet_summary",
    "own:md_headings",
    "own:numbered_steps",
    "own:bold_answer",
}


def draws(kind: str, n: int = 4000, gold: str | None = "46") -> list[air.RuleDraw]:
    if kind == air.LETTER:
        return [air.draw_rules(L_STEM, L_OPTIONS, random.Random(i), kind) for i in range(n)]
    return [air.draw_rules(N_STEM, None, random.Random(i), kind, gold=gold) for i in range(n)]


@pytest.mark.parametrize("kind", air.ANSWER_KINDS)
def test_shares_follow_the_tables(kind):
    found = draws(kind)
    n = len(found)
    assert abs(sum(d.tail for d in found) / n - air.TAIL_SHARE) < 0.02
    assert abs(sum(len(d.ids) == 2 for d in found) / n - air.SECOND_SHARE) < 0.03
    primary = Counter(d.ids[0] for d in found if not d.tail)
    item = air.Item(L_STEM, tuple(L_OPTIONS), kind) if kind == air.LETTER else air.Item(N_STEM, (), kind, "46")
    fits = [e for e in air.CORE if e.weights[kind] > 0 and e.fits(item)]
    total = sum(e.weights[kind] for e in fits)
    core = sum(primary.values())
    for entry in fits:
        assert abs(primary[entry.rule_id] / core - entry.weights[kind] / total) < 0.03, entry.rule_id


@pytest.mark.parametrize("kind", air.ANSWER_KINDS)
def test_every_draw_keeps_the_pairing_limits(kind):
    for draw in draws(kind, 3000):
        air.check_rules(draw.ids, kind)
        assert 1 <= len(draw.ids) <= 2 and len(draw.kwargs) == len(draw.ids)
        primary, second = draw.ids[0], (draw.ids[1] if len(draw.ids) == 2 else None)
        if primary == "own:json_schema":
            assert second in (None, "length_constraints:number_words")
        if second == "own:plain_text":
            assert primary not in MARKUP
        if primary in ("own:final_line", "own:answer_first"):
            assert second != "startend:end_checker"
        if second == "length_constraints:number_words":
            budget = draw.kwargs[1]
            assert budget["relation"] == "at most" and 40 <= budget["num_words"] <= 150
            if primary == "own:option_table":
                assert budget["num_words"] >= 150
            if primary in ("own:option_text", "own:check_line", "own:given_numbers"):
                assert budget["num_words"] >= 100
        if second is not None and not primary.startswith("own:") and not second.startswith("own:"):
            assert compatible([primary], second)
        assert not set(draw.ids) & set(air.EXCLUDED)
        if kind == air.LETTER:
            assert "change_case:english_lowercase" not in draw.ids
            assert not set(draw.ids) & {"own:precision", "own:as_fraction", "own:answer_in_words", "own:check_line"}
        # how to state the answer comes first; the two format-fixing rules have no sentence of their own
        assert draw.sentences[0] == air.answer_sentence(kind, draw.ids)
        assert len(draw.sentences) == 1 + len([i for i in draw.ids if i not in ("own:json_schema", "own:final_line")])


def test_keywords_are_never_question_words():
    words = set(L_STEM.lower().replace("?", "").replace(",", "").split()) | {"oxygen", "nitrogen", "argon", "carbon", "gas"}
    for draw in draws(air.LETTER, 3000):
        for rule_id, kwargs in zip(draw.ids, draw.kwargs):
            for key in ("keywords", "forbidden_words"):
                assert not set(kwargs.get(key, [])) & words
            for key in ("keyword", "keyword1", "keyword2", "first_word", "last_word"):
                assert kwargs.get(key) not in words


def test_same_seed_same_draw_and_letters_never_read_the_gold():
    for i in range(300):
        a = air.draw_rules(L_STEM, L_OPTIONS, random.Random(i), air.LETTER)
        b = air.draw_rules(L_STEM, L_OPTIONS, random.Random(i), air.LETTER, gold="C")
        assert a == b
        # number rules: the gold's form gates three rules only; another gold of the same form gives the same rules
        c = air.draw_rules(N_STEM, None, random.Random(i), air.NUMBER, gold="46")
        d = air.draw_rules(N_STEM, None, random.Random(i), air.NUMBER, gold="912")
        assert c.ids == d.ids and c.kwargs == d.kwargs


def test_gold_conditioned_rules_fit_their_golds():
    for gold, allowed, refused in (
        ("46", {"own:precision", "own:answer_in_words"}, {"own:as_fraction"}),
        ("3/4", {"own:as_fraction"}, {"own:precision", "own:answer_in_words"}),
        ("2.125", {"own:precision", "own:as_fraction"}, {"own:answer_in_words"}),
        ("2.12345", set(), {"own:precision", "own:answer_in_words"}),
    ):
        seen = {i for d in draws(air.NUMBER, 4000, gold=gold) for i in d.ids}
        assert allowed <= seen and not refused & seen, gold
    for d in draws(air.NUMBER, 2000, gold="2.125"):
        if d.ids[0] == "own:precision":
            assert d.kwargs[0]["places"] == 3


def test_fits_on_the_question():
    short = air.draw_rules("What is 2+2?", None, random.Random(1), air.NUMBER, gold="4")
    assert "own:stem_quote" not in short.ids
    seen = {i for k in range(3000) for i in air.draw_rules("What is 2+2?", None, random.Random(k), air.NUMBER, gold="4").ids}
    assert "own:stem_quote" not in seen and "own:given_numbers" not in seen
    stem, options = "Red, green or blue: which has the longest wavelength here?", ["Red", "Green", "Blue"]
    comma = {i for k in range(3000) for i in air.draw_rules(stem, options, random.Random(k), air.LETTER).ids}
    assert "punctuation:no_comma" not in comma
    long_options = ["x" * 90, "Nitrogen gas", "Argon gas", "Carbon dioxide"]
    seen = {i for k in range(3000) for i in air.draw_rules(L_STEM, long_options, random.Random(k), air.LETTER).ids}
    assert "own:option_text" not in seen


def test_row_extra_and_validation():
    rows = []
    for i, draw in enumerate(draws(air.LETTER, 500)):
        rows.append({**air.row_extra(air.LETTER, L_STEM, L_OPTIONS, draw, air.TERM_ANSWER_ONLY), "answer": "B", "n_options": 4})
    for draw in draws(air.NUMBER, 500):
        rows.append({**air.row_extra(air.NUMBER, N_STEM, None, draw, air.CHECKABLE_IF_ANSWER_ONLY), "answer": "46"})
    validate_answer_rows(rows)
    assert rows[0]["options"] == L_OPTIONS and "options" not in rows[-1]
    assert rows[0]["content"] == air.ANSWER_ROW_CONTENT and rows[-1]["answer_kind"] == air.NUMBER


def test_builders_refuse_excluded_rules():
    for rule_id in air.EXCLUDED:
        with pytest.raises(air.RuleNotAllowedError):
            air.check_rules([rule_id], air.LETTER)
    with pytest.raises(air.RuleNotAllowedError):
        air.check_rules(["own:json_schema", "own:stem_quote"], air.LETTER)
    with pytest.raises(air.RuleNotAllowedError):
        air.check_rules(["own:precision"], air.LETTER)
    with pytest.raises(air.RuleNotAllowedError):
        air.check_rules(["own:stem_quote"], air.NUMBER)  # a second rule only
    drawn = {e.rule_id for e in (*air.CORE, *air.SECOND, *air.TAIL)}
    assert {i for i in CONSTRAINTS} <= drawn | set(air.EXCLUDED) | {
        "detectable_format:constrained_response", "copy:copy", "copy:copying_simple", "copy:copying_multiple",
        "new:copy_span_idx", "count:counting_composition",
    }  # fmt: skip


def test_a_letter_item_needs_options():
    with pytest.raises(ValueError):
        air.draw_rules(L_STEM, None, random.Random(0), air.LETTER)


def test_option_text_needs_options_that_never_stand_inside_each_other():
    def fits(options):
        return air._options_fit_text(air.Item(L_STEM, tuple(options), air.LETTER))

    assert fits(L_OPTIONS)
    assert not fits(["Nitrogen gas", "Nitrogen gas mixed", "Argon gas", "Carbon dioxide"])  # A stands inside B
    assert fits(["Nitrogen gas", "Nitrogen gasses", "Argon gas", "Carbon dioxide"])  # not as whole words
    assert not fits(["Iron", "Argon gas", "Nitrogen gas", "Carbon dioxide"])  # one short single word


def test_the_confidence_sentence_says_above_the_answer_line_when_both_are_drawn():
    seen = 0
    for i in range(4000):
        draw = air.draw_rules(L_STEM, L_OPTIONS, random.Random(i), air.LETTER)
        if "own:confidence_line" in draw.ids:
            has_final = "own:final_line" in draw.ids
            assert (air.CONFIDENCE_BEFORE_FINAL_LINE_SENTENCE in draw.sentences) == has_final
            seen += has_final
    assert seen > 0


def test_the_divider_rules_never_pair_with_plain_text_and_small_numbers_are_not_asked_in_words():
    for rule in ("length_constraints:number_paragraphs", "paragraphs:paragraphs"):
        assert not air.pair_allowed(rule, "own:plain_text") and not air.pair_allowed("own:plain_text", rule)
    for gold, fits in (("12", False), ("13", True)):
        seen = {i for d in draws(air.NUMBER, 3000, gold=gold) for i in d.ids}
        assert ("own:answer_in_words" in seen) == fits, gold
