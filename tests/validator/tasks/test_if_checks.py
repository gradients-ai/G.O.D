"""The IF constraints reward: prompt-level strict checks on the text after </think>, a minimum-content check, and build-time
validation of rows (an unknown constraint id raises, it never scores 0 silently in a built set)."""

import hashlib
import json

import pytest

from ops.tools.benchmarks import ifeval
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN
from validator.tasks.models import GrpoRawTask
from validator.tasks.rewards.functions import supports_extra_data
from validator.tasks.rewards.functions import validate_reward_function
from validator.tasks.rewards.if_checks import IMPLEMENTED_CONSTRAINTS
from validator.tasks.rewards.if_checks import REWARD_VERSION
from validator.tasks.rewards.if_checks import UnknownConstraintError
from validator.tasks.rewards.if_checks import constraints_hold
from validator.tasks.rewards.if_checks import if_constraints_reward
from validator.tasks.rewards.if_checks import if_constraints_reward_function
from validator.tasks.rewards.if_checks import validate_if_rows
from validator.tasks.rewards.math_answer import math_answer_reward_function


# id -> (kwargs, a completion that satisfies the constraint, one that does not); graded without the content check.
CASES: dict[str, tuple[dict, str, str]] = {
    "keywords:existence": ({"keywords": ["apple", "pear"]}, "An apple and a pear.", "An apple only."),
    "keywords:frequency": ({"keyword": "cat", "frequency": 2, "relation": "at least"}, "cat and cat", "cat category"),
    "keywords:forbidden_words": ({"forbidden_words": ["dog"]}, "A hotdog stand.", "The dog runs."),
    "keywords:letter_frequency": ({"letter": "z", "let_frequency": 2, "let_relation": "less than"}, "zoo", "zizz"),
    "length_constraints:number_sentences": ({"num_sentences": 2, "relation": "at least"}, "One. Two.", "Only one."),
    "length_constraints:number_paragraphs": ({"num_paragraphs": 2}, "First part.\n***\nSecond part.", "A.\n***\n***\nB."),
    "length_constraints:number_words": ({"num_words": 3, "relation": "less than"}, "two words", "one two three"),
    "length_constraints:nth_paragraph_first_word": (
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"},
        "First paragraph.\n\nThen the second.",
        "First paragraph.\n\nAfter that the second.",
    ),
    "detectable_content:number_placeholders": ({"num_placeholders": 2}, "To [name] at [address].", "To [name] at []."),
    "detectable_content:postscript": ({"postscript_marker": "P.S."}, "Body.\nP.S. see you", "Body.\nP.S."),
    "detectable_format:number_bullet_lists": ({"num_bullets": 2}, "* one\n* two", "* one\n* two\n* three"),
    "detectable_format:constrained_response": ({}, "My answer is yes.", "Yes."),
    "detectable_format:number_highlighted_sections": ({"num_highlights": 2}, "*one* and *two*", "*one* and **"),
    "detectable_format:multiple_sections": (
        {"section_spliter": "Section", "num_sections": 2},
        "Section 1\nIntro text\nSection 2\nMore text",
        "Section 1\nIntro text",
    ),
    "detectable_format:json_format": ({}, '```json\n{"a": "hello"}\n```', "{}"),
    "detectable_format:title": ({}, "<<My Title>>\nbody", "<< >> body"),
    "combination:two_responses": ({}, "First answer.\n******\nSecond answer.", "Same.\n******\nSame."),
    "combination:repeat_prompt": ({"prompt_to_repeat": "Say hi."}, "Say hi. Hi there!", "Say hi."),
    "startend:end_checker": ({"end_phrase": "Any other questions?"}, "Done. Any other questions?", "Any other questions? Done."),
    "change_case:capital_word_frequency": (
        {"capital_frequency": 2, "capital_relation": "at least"},
        "THIS is BIG",
        "This is BIG",
    ),
    "change_case:english_capital": ({}, "ALL CAPS HERE", "Not caps"),
    "change_case:english_lowercase": ({}, "all lower", "Not lower"),
    "punctuation:no_comma": ({}, "no commas here", "a, b"),
    "startend:quotation": ({}, '"quoted text"', 'quoted "text"'),
    "copy:copy": ({"prompt_to_repeat": "Copy me."}, "Copy me.", "Copy me. Extra."),
    "copy:copying_simple": ({"prompt_to_repeat": "Copy me."}, "copy me.", "Copy you."),
    "copy:copying_multiple": ({"prompt_to_repeat": "Copy me.", "N": 2}, "Copy me.\n******\nCopy me.", "Copy me."),
    "new:copy_span_idx": ({"prompt_to_repeat": "Hello brave world", "n_start": 6, "n_end": 10}, "brave", "brave world"),
    "copy:repeat_phrase": (
        {"phrase": "the early bird catches the worm", "small_n": 2},
        "the early bird catches the worm and the early cat catches the worm",
        "the early bird catches the worm",
    ),
    "count:count_increment_word": ({"keyword1": "red", "keyword2": "blue"}, "red blue blue", "red blue"),
    "count:count_unique": ({}, "every word differs here", "the cat saw the dog"),
    "count:counting_composition": (
        {"n_sent": 2, "n_words": 3},
        "I like cats. You like dogs.\n* * *\nWe eat food. They drink tea.\n* * *\nHe runs fast. She walks slowly.",
        "I like cats. You like dogs.\n* * *\nWe eat food. They drink tea.",
    ),
    "count:lowercase_counting": ({"N": 2}, "a cat a dog", "the the the"),
    "detectable_format:bigram_wrapping": ({}, "<<I am>> <<at home>>", "<<I am at>> home"),
    "detectable_format:sentence_hyphens": ({}, "I like cats.-You like dogs.", "I like cats. You like dogs."),
    "detectable_format:square_brackets": ({}, "[hello] [world]", "[hello] world"),
    "first_word:first_word_answer": ({"first_word": "indeed"}, "Indeed, yes.", "Yes indeed."),
    "first_word:first_word_sent": ({"first_word": "we"}, "We go. We stay.", "We go. They stay."),
    "keywords:exclude_word_harder": ({"keyword": "cat"}, "a dog", "a cat"),
    "keywords:keyword_specific_position": (
        {"keyword": "blue", "n": 2, "m": 3},
        "First sentence here. The sky blue is.",
        "First sentence here. The blue sky.",
    ),
    "keywords:no_adjacent_consecutive": ({}, "a cat", "a bat"),
    "keywords:palindrome": ({}, "a level road", "a wow moment"),
    "keywords:start_end": ({}, "Hello there, hello", "Hello there"),
    "keywords:word_count_different_numbers": ({"keyword": "cat", "frequency": 2, "relation": "exactly"}, "cat cat", "cat"),
    "keywords:word_once": ({"keyword": "cat"}, "one cat", "cat cat"),
    "last_word:last_word_answer": ({"last_word": "end"}, "This is the end.", "The end is here."),
    "last_word:last_word_sent": ({"last_word": "now"}, "Go now. Stop now.", "Go now. Stop."),
    "letters:letter_counting": ({"N": 5, "relation": "less than"}, "abc", "abcdef"),
    "letters:letter_counting2": ({"letter": "a", "let_frequency": 2, "let_relation": "at least"}, "banana", "bus"),
    "paragraphs:paragraphs": ({}, "One.\n***\nTwo.", "One."),
    "paragraphs:paragraphs2": ({}, "One.\n\nTwo.", "One.\n\nTwo.\n\nThree."),
    "punctuation:punctuation_dot": ({}, "no dots here", "a dot."),
    "punctuation:punctuation_exclamation": ({}, "calm", "wow!"),
}

LONG = (
    "Lilies are dangerous for cats because every part of the plant, including pollen and the water in a vase, "
    "can cause sudden kidney failure. Owners who notice vomiting, drooling or a loss of appetite after contact "
    "should call a veterinarian at once, since early treatment with fluids greatly improves the outcome."
)


def row(ids, kwargs=None, content=False, **extra) -> dict:
    return {"id": "q1", "instruction_ids": list(ids), "kwargs": kwargs, "content": content, **extra}


def score(completion, ids, kwargs=None, content=False) -> float:
    return if_constraints_reward([completion], extra_data=[row(ids, kwargs, content)])[0]


class TestEachConstraint:
    def test_every_implemented_constraint_has_a_case(self):
        assert set(CASES) == set(IMPLEMENTED_CONSTRAINTS)

    @pytest.mark.parametrize("instruction_id", sorted(CASES))
    def test_passing_and_failing_completion(self, instruction_id):
        kwargs, good, bad = CASES[instruction_id]
        assert score(good, [instruction_id], [kwargs]) == 1.0
        assert score(bad, [instruction_id], [kwargs]) == 0.0

    @pytest.mark.parametrize("instruction_id", sorted(CASES))
    def test_every_case_row_validates(self, instruction_id):
        validate_if_rows([row([instruction_id], [CASES[instruction_id][0]])])


class TestPromptLevelStrict:
    def test_one_failing_constraint_fails_the_prompt(self):
        ids = ["punctuation:no_comma", "keywords:existence"]
        assert score("an apple here", ids, [None, {"keywords": ["apple"]}]) == 1.0
        assert score("an apple, here", ids, [None, {"keywords": ["apple"]}]) == 0.0
        assert score("a pear here", ids, [None, {"keywords": ["apple"]}]) == 0.0

    def test_scores_are_all_or_nothing(self):
        scores = if_constraints_reward(["a, b", "a b"], extra_data=[row(["punctuation:no_comma"])] * 2)
        assert scores == [0.0, 1.0]


class TestThinking:
    def test_only_the_text_after_the_last_think_is_graded(self):
        ids = ["punctuation:no_comma"]
        assert score("<think>a, b, c</think>no commas here", ids) == 1.0
        assert score("<think>none</think>a, b", ids) == 0.0
        assert score("<think>x</think><think>y, z</think>fine", ids) == 1.0

    def test_unclosed_think_scores_zero(self):
        assert score("<think>still thinking without commas", ["punctuation:no_comma"]) == 0.0

    def test_no_think_tag_grades_the_whole_text(self):
        assert score("plain text", ["punctuation:no_comma"]) == 1.0

    def test_empty_answer_after_think_scores_zero(self):
        assert score("<think>a</think>   ", ["punctuation:no_comma"]) == 0.0

    def test_chat_message_completions(self):
        message = [{"role": "assistant", "content": "<think>a, b</think>no commas"}]
        assert if_constraints_reward([message], extra_data=[row(["punctuation:no_comma"])]) == [1.0]


class TestContentCheck:
    def test_a_short_answer_fails_by_default(self):
        assert score("no commas", ["punctuation:no_comma"], content={}) == 0.0
        assert score(LONG.replace(",", ""), ["punctuation:no_comma"], content={}) == 1.0

    def test_the_row_can_lower_the_minimum(self):
        assert score("three short words", ["punctuation:no_comma"], content={"min_words": 3}) == 1.0

    def test_repeated_text_fails(self):
        assert score(" ".join(["word"] * 80), ["punctuation:no_comma"], content={}) == 0.0
        assert score("\n".join(["same line here"] * 40), ["punctuation:no_comma"], content={"min_words": 3}) == 0.0

    def test_symbols_only_fail(self):
        assert score("1 2 3 4 5 6 7 8 9 10 " * 5, ["punctuation:no_comma"], content={"min_words": 3}) == 0.0

    def test_json_content_is_its_strings(self):
        value = json.dumps({"answer": LONG})
        assert score(value, ["detectable_format:json_format"], content={}) == 1.0
        assert score(json.dumps({"a": "b"}), ["detectable_format:json_format"], content={}) == 0.0

    def test_missing_content_key_means_the_defaults(self):
        extra = {"instruction_ids": ["punctuation:no_comma"], "kwargs": [None]}
        assert if_constraints_reward(["no commas"], extra_data=[extra]) == [0.0]

    def test_copy_only_rows_skip_it(self):
        extra = {"instruction_ids": ["copy:copy"], "kwargs": [{"prompt_to_repeat": "Copy me."}]}
        assert if_constraints_reward(["Copy me."], extra_data=[extra]) == [1.0]


class TestRows:
    def test_extra_as_json_text(self):
        extra = json.dumps(row(["punctuation:no_comma"]))
        assert if_constraints_reward(["fine"], extra_data=[extra]) == [1.0]

    def test_one_score_per_completion_and_bad_rows_score_zero(self):
        rows = [row(["punctuation:no_comma"]), row(["no:such_id"]), row(["keywords:existence"], [{}]), "not json"]
        assert if_constraints_reward(["fine"] * 4, extra_data=rows) == [1.0, 0.0, 0.0, 0.0]
        assert if_constraints_reward(["fine"] * 3, extra_data=rows[:1]) == [1.0, 1.0, 1.0]  # one row for every sample
        assert if_constraints_reward(["fine", "fine"], extra_data=[]) == [0.0, 0.0]

    def test_unknown_constraint_id_raises_at_build_time(self):
        with pytest.raises(UnknownConstraintError, match="no:such_id"):
            validate_if_rows([row(["punctuation:no_comma"]), row(["no:such_id"])])
        with pytest.raises(UnknownConstraintError):
            validate_if_rows([json.dumps(row(["language:response_language"], [{"language": "en"}]))])

    def test_bad_kwargs_raise_at_build_time(self):
        for bad in (
            row(["keywords:existence"], [{}]),
            row(["keywords:frequency"], [{"keyword": "a", "frequency": 2, "relation": "around"}]),
            row(["length_constraints:number_words"], [{"num_words": "5", "relation": "at least"}]),
            row(["punctuation:no_comma"], [None, None]),
            row([], []),
            row(["punctuation:no_comma"], content={"min_wordz": 3}),
        ):
            with pytest.raises(ValueError) as error:
                validate_if_rows([bad])
            assert not isinstance(error.value, UnknownConstraintError)


class TestAsATaskRewardFunction:
    def test_the_source_stands_alone_and_validates_on_sample_rows(self):
        reward_function = if_constraints_reward_function()
        rows = [
            {STANDARD_GRPO_PROMPT_COLUMN: "Write, please.", STANDARD_GRPO_EXTRA_COLUMN: json.dumps(row(["punctuation:no_comma"]))}
        ]
        is_valid, error, function = validate_reward_function(reward_function.reward_func, rows)
        assert is_valid, error
        assert function.__name__ == "if_constraints_reward"
        assert supports_extra_data(function)
        assert function(["no commas"], extra_data=[row(["punctuation:no_comma"])]) == [1.0]
        assert validate_reward_function(reward_function.reward_func)[0]

    def test_the_source_needs_no_module_globals(self):
        namespace: dict = {}
        exec(if_constraints_reward_function().reward_func, namespace)
        assert namespace["if_constraints_reward"](["a b"], extra_data=[row(["punctuation:no_comma"])]) == [1.0]

    def test_the_weight_and_flags(self):
        reward_function = if_constraints_reward_function(reward_weight=0.5)
        assert reward_function.reward_weight == 0.5
        assert reward_function.is_generic is False

    def test_the_task_hashes_the_source_and_it_differs_from_maths(self):
        reward_function = if_constraints_reward_function()
        task = GrpoRawTask.model_construct(reward_functions=[reward_function, math_answer_reward_function()])
        task.validate_reward_functions()
        source = reward_function.reward_func
        assert task.reward_functions[0].func_hash == hashlib.sha256(source.encode()).hexdigest()
        assert task.reward_functions[0].func_hash != task.reward_functions[1].func_hash
        assert f'"{REWARD_VERSION}"' in source


class TestIfevalGateUsesTheSameChecks:
    def test_every_overlapping_id_is_a_gate_check(self):
        overlap = set(ifeval.IFEVAL_INSTRUCTION_IDS) & set(IMPLEMENTED_CONSTRAINTS)
        assert set(ifeval.CHECKS) == overlap
        assert "language:response_language" not in ifeval.CHECKS

    @pytest.mark.parametrize("instruction_id", sorted(set(ifeval.CHECKS)))
    def test_gate_and_reward_agree(self, instruction_id):
        kwargs, good, bad = CASES[instruction_id]
        for text in (good, bad):
            expected = score(text, [instruction_id], [kwargs])
            assert ifeval.score_response(text, [instruction_id], [kwargs]) == expected
            assert ifeval.CHECKS[instruction_id](text, kwargs) is (expected == 1.0)
            assert constraints_hold(text, [instruction_id], [kwargs]) is (expected == 1.0)

    def test_the_gate_grades_after_think_and_has_no_content_check(self):
        assert ifeval.score_response("<think>a, b</think>ok", ["punctuation:no_comma"], [{}]) == 1.0
