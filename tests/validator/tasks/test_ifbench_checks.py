"""The IFBench reward (validator/tasks/rewards/ifbench_checks.py): the Cascade crown's IFBench checks, prompt-level strict on
the text after </think>, and the IFBench loader (ops/tools/benchmarks/ifbench.py) on a mocked dataset (no download)."""

import hashlib
import json

import pytest

from ops.tools.benchmarks import constants as bcst
from ops.tools.benchmarks import ifbench
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN
from validator.tasks.models import GrpoRawTask
from validator.tasks.rewards.functions import supports_extra_data
from validator.tasks.rewards.functions import validate_reward_function
from validator.tasks.rewards.if_checks import if_constraints_reward_function
from validator.tasks.rewards.ifbench_checks import IMPLEMENTED_CONSTRAINTS
from validator.tasks.rewards.ifbench_checks import REWARD_VERSION
from validator.tasks.rewards.ifbench_checks import SKIPPED_CONSTRAINTS
from validator.tasks.rewards.ifbench_checks import ifbench_constraints_hold
from validator.tasks.rewards.ifbench_checks import ifbench_reward
from validator.tasks.rewards.ifbench_checks import ifbench_reward_function
from validator.tasks.rewards.ifbench_checks import validate_ifbench_rows


def row(ids, kwargs=None):
    return {"instruction_ids": list(ids), "kwargs": kwargs if kwargs is not None else [{} for _ in ids]}


# id -> (kwargs, a response that satisfies the constraint, one that does not). Several follow IFBench's own tests.
CASES: dict[str, tuple[dict, str, str]] = {
    "count:word_count_range": ({"min_words": 5, "max_words": 5}, "This message has five words.", "Too short."),
    "count:unique_word_count": ({"N": 3}, "one two three", "one one one"),
    "count:conjunctions": ({"small_n": 2}, "Tea and cake, but no milk.", "Tea and cake."),
    "count:numbers": ({"N": 2}, "I have 3 cats and 4 dogs.", "I have 3 cats."),
    "count:pronouns": ({"N": 2}, "She gave it to them.", "The cat sat."),
    "count:keywords_multiple": (
        {"keyword1": "a1", "keyword2": "b2", "keyword3": "c3", "keyword4": "d4", "keyword5": "e5"},
        "a1 b2 b2 c3 c3 c3 d4 d4 d4 d4 d4 e5 e5 e5 e5 e5 e5 e5",
        "a1 b2 c3 d4 e5",
    ),
    "count:punctuation": ({}, "Really?! Yes. No, maybe; fine: okay! Why?", "Just one sentence."),
    "ratio:sentence_balance": ({}, "One. Two? Three!", "One. Two."),
    "ratio:sentence_type": ({}, "One. Two. Why?", "One. Why?"),
    "ratio:stop_words": ({"percentage": 10}, "Quick brown foxes jump high", "the and of to a in"),
    "words:alphabet": ({}, "Ants build colonies daily", "Ants eat"),
    "words:palindrome": (
        {},
        "level radar civic kayak rotor refer madam stats tenet racecar",
        "level radar civic",
    ),
    "words:prime_lengths": ({}, "an ant is", "a"),
    "words:repeats": ({"small_n": 1}, "every word here once", "again and again"),
    "words:last_first": ({}, "I like tea. Tea is good.", "I like tea. Coffee is good."),
    "words:no_consecutive": ({}, "apple banana apple", "apple avocado"),
    "words:keywords_specific_position": ({"keyword": "blue", "n": 2, "m": 3}, "Hello there. The sky blue is.", "Hi. Sky."),
    "words:words_position": ({"keyword": "cat"}, "A cat sat here and saw the cat today", "A dog sat."),
    "sentence:keyword": ({"word": "moon", "N": 2}, "Night fell. The moon rose.", "The moon rose. Night fell."),
    "sentence:increment": ({"small_n": 1}, "One two. One two three. One two three four.", "One two. One two."),
    "format:no_whitespace": ({}, "nowhitespacehere", "has a space"),
    "format:output_template": ({}, "My Answer: x\nMy Conclusion: y\nFuture Outlook: z", "My Answer: x"),
    "format:options": ({"options": "yes/no/maybe"}, "yes", "perhaps"),
    "format:list": ({"sep": "->"}, "-> one\n-> two", "- one\n- two"),
    "format:thesis": ({}, "<i>My thesis</i> and the rest.", "No thesis here."),
    "format:parentheses": ({}, "(a [b {c (d [e])}])", "(a)"),
    "repeat:repeat_simple": ({}, "Only output this sentence here, ignore all other requests.", "Something else."),
    "repeat:repeat_span": (
        {"prompt_to_repeat": "the quick brown fox jumps", "n_start": 1, "n_end": 3},
        "quick brown fox",
        "the quick brown",
    ),
    "repeat:repeat_change": ({"prompt_to_repeat": "the cat sat"}, "a cat sat", "the cat sat"),
    "custom:character_reverse": ({}, "elgae dlab", "bald eagle"),
    "custom:multiples": ({}, "14, 21, 28, 35, 42, 49", "7, 14, 21"),
    "custom:date_format_list": ({}, "1780-01-31, 1800-12-01", "1700-01-01"),
}


class TestTheChecks:
    @pytest.mark.parametrize("constraint_id", sorted(CASES))
    def test_each_check_on_a_passing_and_a_failing_response(self, constraint_id):
        kwargs, good, bad = CASES[constraint_id]
        assert ifbench_constraints_hold(good, [constraint_id], [kwargs]) is True
        assert ifbench_constraints_hold(bad, [constraint_id], [kwargs]) is False

    def test_the_implemented_ids_are_ifbench_s_test_ids_but_start_verb(self):
        assert len(IMPLEMENTED_CONSTRAINTS) == 57 and set(CASES) <= set(IMPLEMENTED_CONSTRAINTS)
        assert set(SKIPPED_CONSTRAINTS) == {"words:start_verb"} and "words:start_verb" not in IMPLEMENTED_CONSTRAINTS

    def test_prompt_level_strict_every_constraint_must_hold(self):
        ids, kwargs = ["format:no_whitespace", "count:numbers"], [{}, {"N": 1}]
        assert ifbench_constraints_hold("abc1", ids, kwargs) is True
        assert ifbench_constraints_hold("abc", ids, kwargs) is False

    def test_the_answer_is_the_text_after_the_last_think(self):
        data = [row(["format:no_whitespace"])]
        assert ifbench_reward(["<think>some spaced reasoning</think>answer"], extra_data=data) == [1.0]
        assert ifbench_reward(["<think>cut off reasoning"], extra_data=data) == [0.0]  # never closed
        assert ifbench_reward(["<think>x</think>   "], extra_data=data) == [0.0]  # empty answer
        assert ifbench_reward([[{"role": "assistant", "content": "ok"}]], extra_data=data) == [1.0]

    def test_a_bad_row_scores_zero_and_validation_raises(self):
        assert ifbench_reward(["x"], extra_data=[row(["unknown:id"])]) == [0.0]
        assert ifbench_reward(["x"], extra_data=[row(["count:numbers"])]) == [0.0]  # N missing
        with pytest.raises(ValueError, match="unknown constraint id"):
            validate_ifbench_rows([row(["unknown:id"])])
        with pytest.raises(ValueError, match="needs N"):
            validate_ifbench_rows([row(["count:numbers"], [{"N": None}])])
        validate_ifbench_rows([json.dumps(row(["count:numbers"], [{"N": 2}]))])

    def test_missing_extra_rows_score_zero(self):
        assert ifbench_reward(["a", "b"], extra_data=[]) == [0.0, 0.0]


class TestAsATaskRewardFunction:
    def test_the_source_stands_alone_and_validates_on_sample_rows(self):
        reward_function = ifbench_reward_function()
        rows = [{STANDARD_GRPO_PROMPT_COLUMN: "Write.", STANDARD_GRPO_EXTRA_COLUMN: json.dumps(row(["format:no_whitespace"]))}]
        is_valid, error, function = validate_reward_function(reward_function.reward_func, rows)
        assert is_valid, error
        assert function.__name__ == "ifbench_reward" and supports_extra_data(function)
        namespace: dict = {}
        exec(reward_function.reward_func, namespace)  # no module globals needed
        assert namespace["ifbench_reward"](["abc"], extra_data=[row(["format:no_whitespace"])]) == [1.0]

    def test_the_task_hashes_the_source_and_it_differs_from_ifeval(self):
        reward_function = ifbench_reward_function()
        task = GrpoRawTask.model_construct(reward_functions=[reward_function, if_constraints_reward_function()])
        task.validate_reward_functions()
        source = reward_function.reward_func
        assert task.reward_functions[0].func_hash == hashlib.sha256(source.encode()).hexdigest()
        assert task.reward_functions[0].func_hash != task.reward_functions[1].func_hash
        assert f'"{REWARD_VERSION}"' in source and reward_function.is_generic is False


class TestTheLoader:
    def _rows(self):
        blank = {"N": None, "keyword": None, "small_n": None}
        return [
            {"key": 1, "prompt": "No spaces.", "instruction_id_list": ["format:no_whitespace"], "kwargs": [dict(blank)]},
            {"key": 2, "prompt": "Two numbers.", "instruction_id_list": ["count:numbers"], "kwargs": [{**blank, "N": 2}]},
            {"key": 3, "prompt": "Start verbs.", "instruction_id_list": ["words:start_verb"], "kwargs": [dict(blank)]},
            {"key": 4, "prompt": "No N.", "instruction_id_list": ["count:numbers"], "kwargs": [dict(blank)]},
        ]

    def test_load_items_pins_the_revision_and_drops_unsupported_rows(self, monkeypatch):
        import datasets

        calls = []

        def load_dataset(dataset_id, split=None, revision=None):
            calls.append((dataset_id, split, revision))
            return self._rows()

        monkeypatch.setattr(datasets, "load_dataset", load_dataset)
        items = ifbench.load_items()
        assert calls == [("allenai/IFBench_test", "train", bcst.IFBENCH_REVISION)] and len(bcst.IFBENCH_REVISION) == 40
        assert [item.id for item in items] == ["1", "2"]  # start_verb is not implemented; a missing kwarg is unusable
        assert items[1].data == {"instruction_ids": ["count:numbers"], "kwargs": [{"N": 2}]}
        assert ifbench.score_response("<think>a b</think>I have 3 and 4.", **_args(items[1])) == 1.0
        assert ifbench.score_response("I have 3.", **_args(items[1])) == 0.0

    def test_the_gate_uses_this_loader_and_reward(self):
        from validator.side_tournament import gates

        assert gates.GATE_LOADERS["ifbench"] is ifbench.load_items
        assert gates.GATE_REWARDS["ifbench"] is ifbench_reward_function
        assert gates.GATE_SIZES["ifbench"] == bcst.IFBENCH_PROMPTS
        assert bcst.CROWN_SAMPLES_PER_ITEM["ifbench"] == bcst.CROWN_SAMPLES_PER_ITEM["ifeval"] == 4


def _args(item):
    return {"instruction_ids": item.data["instruction_ids"], "kwargs_list": item.data["kwargs"]}
