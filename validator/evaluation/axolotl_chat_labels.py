"""Chat labels exactly as the text eval's axolotl `chat_template` strategy sets them.

A port of axolotl's `ChatTemplateStrategy` (axolotl/prompt_strategies/chat_template.py: `get_conversation_thread`,
`transform_message`, `_tokenize_single_prompt`, `find_turn`, `find_first_eos_token` / `find_first_eot_token`) for the
dataset entry core/training_config writes (type, chat_template, field_messages, roles, message_property_mappings) and
axolotl's defaults for everything else: train_on_inputs false, roles_to_train ["assistant"], train_on_eos "turn" (so
train_on_eot "turn"), eot_tokens [eos_token], split_thinking false, no per-message training fields.

Pure Python + pydantic: the tokenizer is injected through `AxolotlChatTokenizer`, so this module runs without
transformers or axolotl (neither is installed where compression prep runs).

The rule, for turns T (n of them) with input_ids = encode(T) and every label masked:

* for each turn whose role is the trained role, render two prefixes, T[:i] + [{role, "[[dummy_message]]"}] and T[:i+1],
  both with `real_last_index = n - 1`. The turn's span starts at the first token where they differ and ends after the
  last token that differs counting from the tail (in the real render). No difference, or end <= start, skips the turn;
* the span input_ids[start:end] is labelled;
* the first eos at or after `end` is labelled too when it is at most 3 tokens past `end`.

Known quirks kept on purpose, because the text eval has them too:

* the span is located on the prefix render T[:i+1] but applied to the full render. A template that renders a turn
  differently when it is last (Qwen3 emits an empty `<think>\\n\\n</think>\\n\\n` only on the last assistant turn) shifts
  every earlier assistant turn's span: on Qwen3 templates a non-final assistant turn's span lands 4 tokens late, losing
  its first 4 content tokens and covering 4 tokens of template after it;
* content that starts or ends with the same tokens as "[[dummy_message]]" (for example "[[...]]") loses those tokens
  from its span;
* a turn whose span is not found still runs the eos search from index -1, as axolotl does.

Not ported, because compression prep never passes them: message keys other than role and content (axolotl hands
`reasoning_content`, `tool_calls` and other keys the template reads to the template), a `tools` column,
`drop_system_message`, and list content (axolotl joins the parts; here the row is skipped as empty).
"""

import json
from typing import Protocol

from pydantic import BaseModel


IGNORE_INDEX = -100
DUMMY_CONTENT = "[[dummy_message]]"
ASSISTANT_ROLE = "assistant"
SYSTEM_ROLE = "system"
# axolotl's default `field_system`: a row-level column of this name becomes a leading system turn.
SYSTEM_FIELD = "system"
# An eos at most this many tokens after a turn's span is the turn's own ("allow for some template padding").
EOS_MAX_GAP = 3


class AxolotlChatTokenizer(Protocol):
    """What the rule needs from a tokenizer + chat template pair."""

    eos_token_id: int | None

    def encode_chat(self, messages: list[dict], real_last_index: int | None = None) -> list[int]:
        """`apply_chat_template(messages, tokenize=True, add_generation_prompt=False)`, passing `real_last_index` to the
        template only when it is truthy (axolotl's `ChatTemplatePrompter.build_prompt`)."""
        ...


class AxolotlChatLabelled(BaseModel):
    input_ids: list[int]
    labels: list[int]


def remove_none_values(value: object) -> object:
    """axolotl.utils.dict.remove_none_values: None-valued keys dropped from every dict, recursively."""
    if isinstance(value, dict):
        return {key: remove_none_values(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [remove_none_values(item) for item in value]
    return value


def trained_role(role_map: dict[str, str]) -> str:
    """roles_to_train ["assistant"] mapped through the dataset's role table, as ChatTemplateStrategy maps it."""
    return role_map.get(ASSISTANT_ROLE, ASSISTANT_ROLE)


def conversation_turns(
    row: dict,
    field_messages: str,
    role_field: str,
    content_field: str,
    role_map: dict[str, str],
) -> list[dict]:
    """The row's turns as axolotl hands them to the template (`get_conversation_thread`).

    None values are dropped from the whole row first, a JSON-string message column is decoded, each message keeps only
    the mapped role and content (the role mapped through `role_map`, unknown roles passing through), and a row-level
    `system` column becomes a leading system turn unless the first message is already one. Rows axolotl would fail on
    raise `ValueError`.
    """
    row = remove_none_values(row)
    messages = row.get(field_messages)
    if messages is None:
        raise ValueError(f"Chat row has no {field_messages!r} messages")
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Chat row column {field_messages!r} is a string that is not JSON: {exc}") from exc
    if not isinstance(messages, list):
        raise ValueError(f"Chat row column {field_messages!r} must be a list of messages, got {type(messages).__name__}")
    if not messages:
        raise ValueError(f"Chat row column {field_messages!r} has no messages")

    turns = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"Chat message {index} must be a dict, got {type(message).__name__}")
        turn = {}
        for key, source in (("role", role_field), ("content", content_field)):
            if message.get(source) is not None:
                turn[key] = message[source]
        if "role" not in turn:
            raise ValueError(f"Chat message {index} has no {role_field!r} role field (keys: {sorted(message)})")
        if isinstance(turn.get("content"), list):
            raise ValueError(f"Chat message {index} has list content, which this port does not support")
        turn["role"] = role_map.get(turn["role"], turn["role"])
        turns.append(turn)

    if turns[0]["role"] != SYSTEM_ROLE and SYSTEM_FIELD in row:
        turns.insert(0, {"role": SYSTEM_ROLE, "content": row[SYSTEM_FIELD]})
    return turns


def label_conversation(
    tokenizer: AxolotlChatTokenizer, turns: list[dict], train_role: str = ASSISTANT_ROLE
) -> AxolotlChatLabelled:
    """Input ids and labels for one conversation (`_tokenize_single_prompt`). Template errors propagate."""
    input_ids = list(tokenizer.encode_chat(turns))
    labels = [IGNORE_INDEX] * len(input_ids)
    for index, turn in enumerate(turns):
        if turn.get("role") != train_role:
            continue
        start, end = find_turn(tokenizer, turns, index)
        if start != -1 and end != -1:
            labels[start:end] = input_ids[start:end]
        eos_index = find_first_eos_token(input_ids, end, tokenizer.eos_token_id)
        if eos_index != -1 and abs(eos_index - end) <= EOS_MAX_GAP:
            labels[eos_index] = input_ids[eos_index]
    return AxolotlChatLabelled(input_ids=input_ids, labels=labels)


def find_first_eos_token(input_ids: list[int], start: int, eos_token_id: int | None) -> int:
    """First index >= start holding the eos, else -1. With start = -1 the last token is checked first, as in axolotl.

    axolotl searches its eot tokens and the eos separately; with eot_tokens defaulting to [eos_token] both searches find
    the same index, so one search stands for both.
    """
    for index in range(start, len(input_ids)):
        if input_ids[index] == eos_token_id:
            return index
    return -1


def find_turn(tokenizer: AxolotlChatTokenizer, turns: list[dict], turn_index: int) -> tuple[int, int]:
    """[start, end) token span of one turn's content, or (-1, -1) when it cannot be located (`find_turn`)."""
    real_last_index = len(turns) - 1
    dummy_turn = {"role": turns[turn_index].get("role"), "content": DUMMY_CONTENT}
    dummy_ids = tokenizer.encode_chat(turns[:turn_index] + [dummy_turn], real_last_index=real_last_index)
    full_ids = tokenizer.encode_chat(turns[: turn_index + 1], real_last_index=real_last_index)
    if not full_ids or not dummy_ids:
        return -1, -1

    min_len = min(len(dummy_ids), len(full_ids))
    start = next((i for i in range(min_len) if dummy_ids[i] != full_ids[i]), None)
    if start is None:
        return -1, -1
    end = next(
        (len(full_ids) - i for i in range(min_len) if dummy_ids[len(dummy_ids) - 1 - i] != full_ids[len(full_ids) - 1 - i]),
        None,
    )
    if end is None or end <= start:
        return -1, -1
    return start, end
