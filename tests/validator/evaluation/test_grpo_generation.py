import hashlib
import json

import pytest

import validator.evaluation.constants as vcst
from core.models.dataset_models import GrpoDatasetType
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import chat_template_sha256
from validator.evaluation.grpo_generation import generation_requests
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.grpo_generation import group_samples
from validator.evaluation.grpo_generation import load_rows
from validator.evaluation.grpo_generation import render_prompt
from validator.evaluation.grpo_generation import rows_from_records
from validator.evaluation.grpo_generation import sample_seed
from validator.evaluation.grpo_generation import self_test_rows


class FakeTokenizer:
    """Renders messages as <role>content lines; encode returns one id per character, plus a BOS id 0 when asked."""

    def __init__(self, chat_template="{{ messages }}", generation_suffix="<assistant>"):
        self.chat_template = chat_template
        self.generation_suffix = generation_suffix
        self.template_kwargs = None

    def apply_chat_template(self, conversation, **kwargs):
        self.template_kwargs = kwargs
        return "".join(f"<{m['role']}>{m['content']}" for m in conversation) + self.generation_suffix

    def encode(self, text, add_special_tokens=True):
        return ([0] if add_special_tokens else []) + [ord(c) for c in text]


def test_chat_template_with_system_prompt_generation_prompt_and_thinking_on():
    tokenizer = FakeTokenizer()

    rendered = render_prompt(tokenizer, "What is 2+2?", "Solve it.")

    assert rendered.text == "<system>Solve it.<user>What is 2+2?<assistant>"
    assert tokenizer.template_kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True}
    # The template carries the special tokens, so none are added on encode.
    assert rendered.token_ids == [ord(c) for c in rendered.text]
    assert rendered.opens_reasoning is False


def test_system_message_is_omitted_when_the_task_has_none():
    assert render_prompt(FakeTokenizer(), "Q", None).text == "<user>Q<assistant>"
    assert render_prompt(FakeTokenizer(), "Q", "").text == "<user>Q<assistant>"


def test_a_template_that_opens_the_reasoning_block_is_detected():
    rendered = render_prompt(FakeTokenizer(generation_suffix="<assistant><think>\n"), "Q", None)

    assert rendered.opens_reasoning is True


def test_plain_text_fallback_without_a_chat_template():
    tokenizer = FakeTokenizer(chat_template=None)

    rendered = render_prompt(tokenizer, "What is 2+2?", "Solve it.")

    assert rendered.text == "Solve it.\n\nWhat is 2+2?"
    assert rendered.token_ids[0] == 0
    assert tokenizer.template_kwargs is None
    assert render_prompt(tokenizer, "Q", None).text == "Q"


def test_chat_template_hash_or_none():
    assert chat_template_sha256(FakeTokenizer(chat_template="abc")) == hashlib.sha256(b"abc").hexdigest()
    assert chat_template_sha256(FakeTokenizer(chat_template=None)) == "none"


def test_seed_rule_is_affines():
    expected = int(hashlib.sha256(b"task-1:3:2").hexdigest()[:12], 16)

    assert sample_seed("task-1", 3, 2) == expected
    assert sample_seed("task-1", 3, 1) != expected
    assert sample_seed("task-2", 3, 2) != expected


def test_one_request_per_sample_row_major_with_its_own_seed():
    prompts = [render_prompt(FakeTokenizer(), p, None) for p in ("a", "b")]

    requests = generation_requests(prompts, "task-1", 4)

    assert [(r.row_index, r.sample_index) for r in requests] == [(i, j) for i in range(2) for j in range(4)]
    assert [r.seed for r in requests] == [sample_seed("task-1", i, j) for i in range(2) for j in range(4)]
    assert requests[5].prompt_token_ids == prompts[1].token_ids


def test_samples_are_grouped_per_row_and_a_count_mismatch_fails():
    samples = [GrpoSample(text=str(i), capped=False) for i in range(8)]

    grouped = group_samples(samples, 2, 4)

    assert [[s.text for s in row] for row in grouped] == [["0", "1", "2", "3"], ["4", "5", "6", "7"]]
    with pytest.raises(ValueError):
        group_samples(samples[:7], 2, 4)


def test_settings_are_the_plan_constants():
    settings = generation_settings()

    assert (settings.samples_per_prompt, settings.temperature, settings.top_p, settings.top_k, settings.max_new_tokens) == (
        4,
        1.0,
        0.95,
        20,
        32768,
    )
    assert settings.enable_thinking is True
    assert settings.seed_rule == vcst.GRPO_EVAL_SEED_RULE


def test_rows_map_the_task_columns_and_keep_the_raw_extra_string(tmp_path):
    dataset_type = GrpoDatasetType(field_prompt="question", extra_column="extra")
    records = [
        {"question": "Q1", "extra": '{"answer": "4"}'},
        {"prompt": "Q2", "extra_data": {"answer": "5", "task_id": "t"}},
    ]
    path = tmp_path / "test.json"
    path.write_text(json.dumps(records))

    rows = load_rows(path, dataset_type)

    assert [row.prompt for row in rows] == ["Q1", "Q2"]
    assert rows[0].extra_raw == '{"answer": "4"}'
    assert rows[1].extra_raw == '{"answer": "5", "task_id": "t"}'
    assert self_test_rows(rows)[0] == {"prompt": "Q1", "extra_data": '{"answer": "4"}'}


def test_rows_read_jsonl_and_ignore_extra_without_an_extra_column(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text('{"prompt": "Q1", "extra_data": "x"}\n\n{"prompt": "Q2"}\n')

    rows = load_rows(path, GrpoDatasetType(field_prompt="prompt"))

    assert [(row.prompt, row.extra, row.extra_raw) for row in rows] == [("Q1", None, None), ("Q2", None, None)]
    assert self_test_rows(rows) == [{"prompt": "Q1"}, {"prompt": "Q2"}]


def test_a_row_without_a_prompt_fails():
    with pytest.raises(ValueError, match="row 0"):
        rows_from_records([{"question": 3}], GrpoDatasetType(field_prompt="question"))


def test_rows_from_records_refuses_a_missing_extra_column():
    with pytest.raises(ValueError, match="no extra column"):
        rows_from_records([{"prompt": "2+2?", "extra": '{"answer": "4"}'}], GrpoDatasetType(extra_column="answer_data"))
