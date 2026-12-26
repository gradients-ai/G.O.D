"""Tokenise a quant task's held-out split into the scorer's test set (see validator/evaluation/quant_loss.py).

Pure Python + pydantic: the tokenizer is injected through QuantTokenizer, so this module never imports
transformers and runs on CPU with a fake tokenizer. The real one is validator/tasks/quant_tokenizer.py.

Chat rows are labelled by validator/evaluation/axolotl_chat_labels, a port of the axolotl chat_template strategy the
standard text eval tokenises with: each assistant turn's content as axolotl locates it, plus the eos when it directly
follows. The template's turn end (`<|im_end|>` on a base tokenizer whose eos is `<|endoftext|>`) and any decoration
around the content are not scored.

Raw-text rows (core.models.dataset_models.is_raw_text) become fixed-length windows: the row's text tokenised in one
pass, cut to exactly `raw_text_window` ids with every position supervised (tokenize_raw_text).

Token ids are fixed here, from the validator's own download of the task's base tokenizer, so the
reference and every entrant are scored on byte-identical examples.
"""

from collections import Counter
from enum import Enum
from typing import Protocol

from pydantic import BaseModel

import validator.tasks.datasets.constants as cst
from core.models.dataset_models import ChatTemplateDatasetType
from core.models.dataset_models import InstructTextDatasetType
from core.models.dataset_models import is_raw_text
from validator.evaluation.axolotl_chat_labels import AxolotlChatTokenizer
from validator.evaluation.axolotl_chat_labels import conversation_turns
from validator.evaluation.axolotl_chat_labels import label_conversation
from validator.evaluation.axolotl_chat_labels import trained_role
from validator.evaluation.chat_labels import chat_role_map
from validator.evaluation.quant_loss import IGNORE_INDEX
from validator.evaluation.quant_loss import QuantEvalExample


# Same defaults as the standard text eval when a task leaves a chat field None (validator/evaluation/text_eval_dataset);
# the column default is the one dataset preparation samples into the test split.
DEFAULT_CHAT_ROLE_FIELD = "role"
DEFAULT_CHAT_CONTENT_FIELD = "content"


class QuantTokenizer(Protocol):
    bos_token_id: int | None
    eos_token_id: int | None
    vocab_size: int
    context_len: int | None  # the model's max_position_embeddings; None when its config does not say

    def encode(self, text: str, add_special_tokens: bool) -> list[int]: ...

    def chat_labeller(self, chat_template: str | None) -> AxolotlChatTokenizer:
        """The chat labelling tokenizer for the template a task's `chat_template` name selects."""
        ...


class QuantEvalSetBuild(BaseModel):
    examples: list[QuantEvalExample]
    n_rows: int
    n_skipped_empty: int  # see SkipReason
    n_skipped_long: int
    n_skipped_render: int
    n_skipped_short: int = 0


class InstructFields(BaseModel):
    """The column names axolotl's user_defined strategy reads: an unset field falls back to UserDefinedDatasetConfig's default
    name (axolotl/prompt_strategies/user_defined.py), because core/training_config drops None fields before axolotl sees them."""

    instruction: str
    input: str
    output: str
    system: str


def _instruct_fields(dataset_type: InstructTextDatasetType) -> InstructFields:
    return InstructFields(
        instruction=dataset_type.field_instruction or "instruction",
        input=dataset_type.field_input or "input",
        output=dataset_type.field_output or "output",
        system=dataset_type.field_system or "system",
    )


def _text(value: object) -> str:
    return "" if value is None else str(value)


def instruct_prompt_and_completion(row: dict, dataset_type: InstructTextDatasetType) -> tuple[str, str] | None:
    """The prompt and completion strings axolotl builds for this row on the training path.

    Mirrors SystemDataPrompter.build_prompt_w_system (axolotl/prompt_strategies/alpaca_w_system.py) fed by
    user_defined.load (axolotl/prompt_strategies/user_defined.py) with the dataset entry core/training_config
    writes: the system text is `system_format` of the row's system column (or the static `system_prompt`) glued
    straight onto the turn, and the turn is `format` when the row has a non-empty input, else `no_input_format`.
    Nothing is added at the prompt/completion boundary. None when there is no completion to supervise.
    """
    fields = _instruct_fields(dataset_type)
    completion = _text(row.get(fields.output))
    if not completion:
        return None
    instruction = _text(row.get(fields.instruction))
    input_text = _text(row.get(fields.input))
    if input_text:
        turn_format = dataset_type.format or ("{instruction} {input}" if dataset_type.field_input else "{instruction}")
    else:
        turn_format = dataset_type.no_input_format or "{instruction}"
    system = _text(row[fields.system]) if fields.system in row else _text(dataset_type.system_prompt)
    system_prefix = dataset_type.system_format.format(system=system) if system and dataset_type.system_format else ""
    return system_prefix + turn_format.format(instruction=instruction, input=input_text), completion


def _example(prompt_ids: list[int], completion_ids: list[int]) -> QuantEvalExample:
    return QuantEvalExample(
        input_ids=prompt_ids + completion_ids,
        labels=[IGNORE_INDEX] * len(prompt_ids) + completion_ids,
    )


def tokenize_instruct(tokenizer: QuantTokenizer, prompt: str, completion: str) -> QuantEvalExample:
    """The ids and labels axolotl's InstructionPromptTokenizingStrategy.tokenize_prompt produces with train_on_inputs false
    (axolotl/prompt_tokenizers.py, `_tokenize`).

    Prompt and completion are tokenised separately, each with the tokenizer's default special tokens: the prompt keeps
    its BOS, the completion loses a leading BOS and gains an EOS unless it already ends in one. Because they are
    tokenised apart no token ever spans the boundary, exactly as in training, and the prompt is masked.
    Truncation to sequence_len is not replicated: an over-long row is dropped (SkipReason.LONG), as axolotl drops it.
    """
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True) if prompt else []
    completion_ids = tokenizer.encode(completion, add_special_tokens=True)
    if completion_ids and completion_ids[0] == tokenizer.bos_token_id:
        completion_ids = completion_ids[1:]
    if tokenizer.eos_token_id is not None and (not completion_ids or completion_ids[-1] != tokenizer.eos_token_id):
        completion_ids.append(tokenizer.eos_token_id)
    return _example(prompt_ids, completion_ids)


def tokenize_raw_text(tokenizer: QuantTokenizer, text: str, window: int) -> "QuantEvalExample | SkipReason":
    """One window of exactly `window` ids from the start of a raw-text row, every id its own label.

    The text is tokenised in one pass without special tokens, so no token boundary is forced inside it. With a BOS
    token the window is BOS plus the first `window - 1` text tokens; without one it is the first `window` text tokens.
    Either way the scorer never scores position 0 (quant_loss.example_loss), so each window scores `window - 1`
    tokens and the mean over equal windows is the per-token mean: exp(loss) is the perplexity at that context length.
    No EOS is added: the cut falls mid-document. A row with too few tokens is skipped (SkipReason.SHORT), never padded.
    """
    if not text:
        return SkipReason.EMPTY
    text_ids = tokenizer.encode(text, add_special_tokens=False)
    prefix = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    n_text = window - len(prefix)
    if len(text_ids) < n_text:
        return SkipReason.SHORT
    ids = prefix + text_ids[:n_text]
    return QuantEvalExample(input_ids=ids, labels=list(ids))


class SkipReason(str, Enum):
    EMPTY = "empty"  # nothing to supervise: empty output, no assistant turn, a malformed chat row, or no scored label
    LONG = "long"  # longer than max_sequence_len
    RENDER = "render"  # the chat template rejects the row
    SHORT = "short"  # a raw-text row with fewer tokens than the window


def tokenize_chat(
    chat_tokenizer: AxolotlChatTokenizer, row: dict, dataset_type: ChatTemplateDatasetType
) -> QuantEvalExample | SkipReason:
    """One chat row labelled by axolotl_chat_labels, with the dataset entry core/training_config gives the text eval.

    Unlike the standard eval, which fails the whole eval, a row that is malformed or that the template
    refuses to render is skipped: prep would otherwise fail the task on one bad held-out row. A row left
    with no scored label is dropped as empty by build_quant_eval_set, as the text eval drops it.
    """
    role_map = chat_role_map(dataset_type.chat_user_reference, dataset_type.chat_assistant_reference)
    try:
        turns = conversation_turns(
            row,
            dataset_type.chat_column or cst.STANDARD_CHAT_MESSAGES_COLUMN,
            dataset_type.chat_role_field or DEFAULT_CHAT_ROLE_FIELD,
            dataset_type.chat_content_field or DEFAULT_CHAT_CONTENT_FIELD,
            role_map,
        )
    except ValueError:
        return SkipReason.EMPTY
    try:
        labelled = label_conversation(chat_tokenizer, turns, trained_role(role_map))
    except Exception:  # noqa: BLE001 - the template rejecting the row (system turn on gemma, None content, ...)
        return SkipReason.RENDER
    if not labelled.input_ids:
        return SkipReason.EMPTY  # the template rendered nothing (e.g. only roles it does not know)
    return QuantEvalExample(input_ids=labelled.input_ids, labels=labelled.labels)


def _n_scored_labels(example: QuantEvalExample) -> int:
    # The scorer never scores position 0 (quant_loss.example_loss), so a label there does not count.
    return sum(label != IGNORE_INDEX for label in example.labels[1:])


def _check_vocab(example: QuantEvalExample, vocab_size: int) -> None:
    # A broken tokenizer must fail prep, not score garbage.
    out_of_range = [token for token in example.input_ids if not 0 <= token < vocab_size]
    if out_of_range:
        raise ValueError(f"token ids {out_of_range[:5]} are outside the tokenizer vocabulary ({vocab_size})")


def _screen(example: QuantEvalExample, tokenizer: QuantTokenizer, max_sequence_len: int) -> QuantEvalExample | SkipReason:
    _check_vocab(example, tokenizer.vocab_size)
    if _n_scored_labels(example) == 0:
        return SkipReason.EMPTY
    if len(example.input_ids) > max_sequence_len:
        return SkipReason.LONG
    return example


def quant_eval_max_sequence_len(context_len: int | None, cap: int) -> int:
    """The longest example the eval set may keep: the scorer's engine holds it plus one generated token."""
    return cap if context_len is None else min(cap, context_len - 1)


def build_quant_eval_set(
    rows: list[dict],
    dataset_type: InstructTextDatasetType | ChatTemplateDatasetType,
    tokenizer: QuantTokenizer,
    max_sequence_len: int,
    raw_text_window: int | None = None,
) -> QuantEvalSetBuild:
    """Deterministic in row order. A raw-text dataset type needs `raw_text_window`, the exact length of every example."""
    if is_raw_text(dataset_type):
        if raw_text_window is None or not 2 <= raw_text_window <= max_sequence_len:
            raise ValueError(f"raw-text rows need a window of 2..{max_sequence_len} tokens, got {raw_text_window}")

        def tokenize_row(row: dict) -> QuantEvalExample | SkipReason:
            return tokenize_raw_text(tokenizer, _text(row.get(dataset_type.field_instruction)), raw_text_window)

    elif isinstance(dataset_type, InstructTextDatasetType):

        def tokenize_row(row: dict) -> QuantEvalExample | SkipReason:
            pair = instruct_prompt_and_completion(row, dataset_type)
            return tokenize_instruct(tokenizer, *pair) if pair else SkipReason.EMPTY

    else:
        # Resolved once: an unknown template name is a task misconfiguration and fails prep.
        chat_tokenizer = tokenizer.chat_labeller(dataset_type.chat_template)

        def tokenize_row(row: dict) -> QuantEvalExample | SkipReason:
            return tokenize_chat(chat_tokenizer, row, dataset_type)

    examples = []
    skipped = Counter()
    for row in rows:
        outcome = tokenize_row(row)
        if isinstance(outcome, QuantEvalExample):
            outcome = _screen(outcome, tokenizer, max_sequence_len)
        if isinstance(outcome, SkipReason):
            skipped[outcome] += 1
        else:
            examples.append(outcome)
    return QuantEvalSetBuild(
        examples=examples,
        n_rows=len(rows),
        n_skipped_empty=skipped[SkipReason.EMPTY],
        n_skipped_long=skipped[SkipReason.LONG],
        n_skipped_render=skipped[SkipReason.RENDER],
        n_skipped_short=skipped[SkipReason.SHORT],
    )


def quant_eval_set_jsonl(examples: list[QuantEvalExample]) -> str:
    """The JSONL text quant_loss.load_examples reads back unchanged."""
    return "".join(example.model_dump_json() + "\n" for example in examples)
