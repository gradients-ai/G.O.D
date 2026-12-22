"""The axolotl chat_template labelling port with a fake tokenizer (one id per character, no transformers)."""

import json

import pytest

from validator.evaluation.axolotl_chat_labels import DUMMY_CONTENT
from validator.evaluation.axolotl_chat_labels import IGNORE_INDEX
from validator.evaluation.axolotl_chat_labels import conversation_turns
from validator.evaluation.axolotl_chat_labels import label_conversation
from validator.evaluation.axolotl_chat_labels import trained_role
from validator.evaluation.chat_labels import chat_role_map


EOS = "$"
THINK = "<t></t>"


class FakeTokenizer:
    """`<role>content` + turn_end per message; `prefix` before the first. With decorate_last, the last message (when it is
    an assistant turn) gets THINK before its content, as Qwen3's template does with its empty think block."""

    def __init__(self, turn_end: str = EOS, prefix: str = "", decorate_last: bool = False):
        self.turn_end = turn_end
        self.prefix = prefix
        self.decorate_last = decorate_last
        self.eos_token_id = ord(EOS)
        self.calls: list[tuple[int, int | None]] = []

    def render(self, messages: list[dict]) -> str:
        text = self.prefix
        for index, message in enumerate(messages):
            decorated = self.decorate_last and index == len(messages) - 1 and message["role"] == "assistant"
            text += f"<{message['role']}>" + (THINK if decorated else "") + message.get("content", "") + self.turn_end
        return text

    def encode_chat(self, messages: list[dict], real_last_index: int | None = None) -> list[int]:
        self.calls.append((len(messages), real_last_index))
        return [ord(c) for c in self.render(messages)]


def _turns(*pairs: tuple[str, str]) -> list[dict]:
    return [{"role": role, "content": content} for role, content in pairs]


def _scored(labels: list[int]) -> str:
    return "".join(chr(label) if label != IGNORE_INDEX else "_" for label in labels)


def test_single_turn_scores_the_content_and_the_eos_right_after_it():
    labelled = label_conversation(FakeTokenizer(), _turns(("user", "hi"), ("assistant", "yo")))

    assert labelled.input_ids == [ord(c) for c in "<user>hi$<assistant>yo$"]
    assert _scored(labelled.labels) == "_" * len("<user>hi$<assistant>") + "yo$"


def test_multi_turn_scores_every_assistant_turn_and_no_user_eos():
    labelled = label_conversation(
        FakeTokenizer(), _turns(("system", "s"), ("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d"))
    )

    assert _scored(labelled.labels) == "_" * len("<system>s$<user>a$<assistant>") + "b$" + "_" * len("<user>c$<assistant>") + "d$"


@pytest.mark.parametrize(("turn_end", "eos_scored"), [("$", True), ("#$", True), ("###$", True), ("####$", False)])
def test_eos_is_scored_only_within_three_tokens_of_the_content(turn_end, eos_scored):
    labelled = label_conversation(FakeTokenizer(turn_end=turn_end), _turns(("user", "q"), ("assistant", "ans")))

    padding = "_" * (len(turn_end) - 1)
    assert _scored(labelled.labels) == "_" * len(f"<user>q{turn_end}<assistant>") + "ans" + padding + ("$" if eos_scored else "_")


def test_a_template_without_the_eos_scores_the_content_only():
    labelled = label_conversation(FakeTokenizer(turn_end="</>"), _turns(("user", "q"), ("assistant", "ans")))

    assert _scored(labelled.labels) == "_" * len("<user>q</><assistant>") + "ans" + "___"


@pytest.mark.parametrize("content", [DUMMY_CONTENT, ""])
def test_a_turn_indistinguishable_from_the_dummy_or_empty_is_skipped(content):
    labelled = label_conversation(FakeTokenizer(), _turns(("user", "q"), ("assistant", content)))

    assert all(label == IGNORE_INDEX for label in labelled.labels)


def test_unlocated_turn_searches_for_the_eos_from_index_minus_one():
    """axolotl searches from turn_end_idx = -1: the last token first, then from 0, scoring an eos within 3 of -1."""
    labelled = label_conversation(FakeTokenizer(turn_end="\n", prefix=EOS), _turns(("user", "q"), ("assistant", DUMMY_CONTENT)))

    assert _scored(labelled.labels) == "$" + "_" * (len(labelled.labels) - 1)


def test_content_sharing_the_dummys_brackets_loses_them_from_its_span():
    labelled = label_conversation(FakeTokenizer(turn_end="</>"), _turns(("user", "q"), ("assistant", "[[x]]")))

    assert _scored(labelled.labels) == "_" * len("<user>q</><assistant>[[") + "x" + "_" * len("]]</>")


def test_only_the_trained_role_is_scored():
    turns = _turns(("user", "q"), ("assistant", "a"), ("bot", "b"))

    labels = label_conversation(FakeTokenizer(), turns, train_role="bot").labels

    assert _scored(labels) == "_" * len("<user>q$<assistant>a$<bot>") + "b$"


def test_non_final_turns_shift_by_the_last_turn_decoration():
    """Spans are found on the prefix render, where the turn is last and decorated, then applied to the full render."""
    tokenizer = FakeTokenizer(decorate_last=True)
    labelled = label_conversation(tokenizer, _turns(("user", "q"), ("assistant", "first"), ("user", "r"), ("assistant", "last")))

    full = tokenizer.render(_turns(("user", "q"), ("assistant", "first"), ("user", "r"), ("assistant", "last")))
    assert full == "<user>q$<assistant>first$<user>r$<assistant>" + THINK + "last$"
    first_start = len("<user>q$<assistant>") + len(THINK)
    expected = ["_"] * len(full)
    first_end = first_start + len("first")
    for position in range(first_start, first_end):
        expected[position] = full[position]
    # The shifted span ends inside the next user turn, so that turn's eos is the one within 3 tokens.
    assert full[first_end : full.index(EOS, first_end) + 1] == "r$"
    expected[full.index(EOS, first_end)] = EOS
    last_start = full.index("last")
    for position in range(last_start, last_start + len("last$")):
        expected[position] = full[position]
    assert _scored(labelled.labels) == "".join(expected)
    # The last turn's decoration is not scored.
    assert THINK not in _scored(labelled.labels)


def test_spans_are_rendered_with_real_last_index_and_the_full_render_without():
    tokenizer = FakeTokenizer()
    label_conversation(tokenizer, _turns(("user", "q"), ("assistant", "a"), ("user", "r"), ("assistant", "b")))

    assert tokenizer.calls == [(4, None), (2, 3), (2, 3), (4, 3), (4, 3)]


def test_template_errors_propagate():
    class Broken(FakeTokenizer):
        def encode_chat(self, messages, real_last_index=None):
            raise ValueError("rejected")

    with pytest.raises(ValueError, match="rejected"):
        label_conversation(Broken(), _turns(("user", "q"), ("assistant", "a")))


class TestConversationTurns:
    ROLE_MAP = chat_role_map("human", "gpt")

    def _turns(self, row: dict) -> list[dict]:
        return conversation_turns(row, "conversations", "from", "value", self.ROLE_MAP)

    def test_roles_are_mapped_and_only_role_and_content_kept(self):
        row = {"conversations": [{"from": "human", "value": "q", "extra": 1}, {"from": "gpt", "value": "a"}]}

        assert self._turns(row) == _turns(("user", "q"), ("assistant", "a"))

    def test_none_values_are_dropped(self):
        row = {"conversations": [{"from": "human", "value": None}, {"from": "gpt", "value": "a"}], "system": None}

        assert self._turns(row) == [{"role": "user"}, {"role": "assistant", "content": "a"}]

    def test_json_string_messages_are_decoded(self):
        row = {"conversations": json.dumps([{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}])}

        assert self._turns(row) == _turns(("user", "q"), ("assistant", "a"))

    def test_row_system_column_is_prepended_unless_the_first_message_is_a_system_turn(self):
        row = {"conversations": [{"from": "human", "value": "q"}], "system": "S"}
        with_system = {"conversations": [{"from": "system", "value": "own"}], "system": "S"}

        assert self._turns(row) == _turns(("system", "S"), ("user", "q"))
        assert self._turns(with_system) == _turns(("system", "own"))

    @pytest.mark.parametrize(
        "row",
        [
            {},
            {"conversations": None},
            {"conversations": "not json"},
            {"conversations": []},
            {"conversations": {"from": "human"}},
            {"conversations": ["text"]},
            {"conversations": [{"value": "no role"}]},
            {"conversations": [{"from": "gpt", "value": [{"text": "parts"}]}]},
        ],
    )
    def test_malformed_rows_raise_value_error(self, row):
        with pytest.raises(ValueError):
            self._turns(row)


def test_trained_role_follows_the_role_table():
    assert trained_role(chat_role_map("user", "assistant")) == "assistant"
    # A dataset whose user reference is literally "assistant" trains what axolotl's role table maps "assistant" to.
    assert trained_role(chat_role_map("assistant", "bot")) == "user"
