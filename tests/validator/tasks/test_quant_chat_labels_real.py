"""Quant chat labels on a real base tokenizer follow the text eval's axolotl chat_template rule (offline HF cache, CPU only).

Qwen2.5-0.5B is a base tokenizer whose eos is `<|endoftext|>`: only each assistant turn's content is scored, never the
`<|im_end|>` turn end.

Skipped where transformers is not installed; run with transformers installed and HF_HUB_OFFLINE=1.
"""

import pytest

from core.models.dataset_models import ChatTemplateDatasetType
from validator.evaluation.chat_labels import IGNORE_INDEX
from validator.tasks.quant_eval_set import build_quant_eval_set


transformers = pytest.importorskip("transformers")
quant_tokenizer = pytest.importorskip("validator.tasks.quant_tokenizer")


REPO = "Qwen/Qwen2.5-0.5B"
TURNS = [
    ("system", "Be terse."),
    ("user", "Capital of France?"),
    ("assistant", "Paris."),
    ("user", "Germany?"),
    ("assistant", "Berlin."),
]
ROW = {"conversations": [{"from": role, "value": value} for role, value in TURNS]}


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return quant_tokenizer.HfQuantTokenizer(REPO)
    except Exception as exc:  # noqa: BLE001 - not cached / incomplete snapshot
        pytest.skip(f"{REPO} not usable from the local HF cache: {type(exc).__name__}")


def _scored_runs(example, hf) -> list[str]:
    runs, current = [], []
    for token, label in zip(example.input_ids, example.labels):
        if label == IGNORE_INDEX:
            if current:
                runs.append(hf.decode(current))
            current = []
        else:
            assert label == token
            current.append(token)
    return runs + ([hf.decode(current)] if current else [])


@pytest.mark.parametrize("chat_template", ["chatml", "tokenizer_default"])
def test_base_tokenizer_scores_each_assistant_turn_content_only(tokenizer, chat_template):
    build = build_quant_eval_set([ROW], ChatTemplateDatasetType(chat_template=chat_template), tokenizer, 4096)

    assert [_scored_runs(example, tokenizer._tokenizer) for example in build.examples] == [["Paris.", "Berlin."]]


QWEN3_BASE = "Qwen/Qwen3-8B-Base"
# Spans the text eval's axolotl labelling scores on these rows (checked against axolotl in the text evaluator image).
QWEN3_GOLDEN = [
    (
        [("user", "What is 2+2?"), ("assistant", "<think>\n\n</think>\n\nFour.")],
        ["Four."],
    ),
    (
        [
            ("user", "Name a prime."),
            ("assistant", "<think>\n\n</think>\n\nSeven is prime."),
            ("user", "Another?"),
            ("assistant", "<think>\n\n</think>\n\nEleven is prime too."),
        ],
        # The earlier turn's span lands 4 tokens late (Qwen3 decorates only the last turn), as in the text eval.
        ["<|im_end|>\n<|im_start|>user", "Eleven is prime too."],
    ),
    (
        [("user", "Why?"), ("assistant", "<think>\nShort reason.\n</think>\n\nBecause.")],
        ["\nShort reason.\n</think>\n\nBecause."],
    ),
]


@pytest.fixture(scope="module")
def qwen3_tokenizer():
    try:
        return quant_tokenizer.HfQuantTokenizer(QWEN3_BASE)
    except Exception as exc:  # noqa: BLE001 - not cached / incomplete snapshot
        pytest.skip(f"{QWEN3_BASE} not usable from the local HF cache: {type(exc).__name__}")


@pytest.mark.parametrize("turns, expected", QWEN3_GOLDEN)
def test_qwen3_base_scores_what_the_text_eval_scores(qwen3_tokenizer, turns, expected):
    row = {"conversations": [{"from": role, "value": value} for role, value in turns]}
    build = build_quant_eval_set([row], ChatTemplateDatasetType(chat_template="tokenizer_default"), qwen3_tokenizer, 4096)

    assert [_scored_runs(example, qwen3_tokenizer._tokenizer) for example in build.examples] == [expected]


def test_a_row_the_template_renders_empty_is_skipped_not_fatal(qwen3_tokenizer):
    # Roles the default references do not map render to nothing on the Qwen3 template.
    rows = [{"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]}, ROW]
    build = build_quant_eval_set(rows, ChatTemplateDatasetType(chat_template="tokenizer_default"), qwen3_tokenizer, 4096)

    assert len(build.examples) == 1
