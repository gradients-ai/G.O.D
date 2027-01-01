"""Check compression chat labels against the text eval's own axolotl labelling, row by row.

Run where axolotl is installed (the validator image the text eval uses). For every raw chat row it builds input ids and
labels twice: with axolotl's `chat_template` strategy and the dataset entry core/training_config gives the text eval, and
with quant_eval_set.tokenize_chat as compression prep does. It prints how many rows match exactly and the
first mismatches, and exits 1 on any mismatch.

    python -m ops.tools.quant.chat_label_parity --rows rows.jsonl --tokenizer Qwen/Qwen3-8B-Base [--chat-template NAME]

`rows.jsonl` holds the raw rows (one JSON object per line) in the dataset's own columns. Nothing is written anywhere.
"""

import argparse
import json
import sys

from axolotl.prompt_strategies.chat_template import load as load_chat_template_strategy
from axolotl.utils.dict import DictDefault
from transformers import AutoTokenizer

from core.models.dataset_models import ChatTemplateDatasetType
from core.training_config import _process_chat_template_dataset_fields
from validator.evaluation.chat_templates import HfChatTokenizer
from validator.evaluation.chat_templates import resolve_chat_template
from validator.tasks.quant_eval_set import SkipReason
from validator.tasks.quant_eval_set import tokenize_chat


SEQUENCE_LEN = 4096
MAX_REPORTED = 5


def _scored_text(tokenizer, input_ids, labels) -> str:
    return tokenizer.decode([token for token, label in zip(input_ids, labels) if label != -100])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--chat-template", default="tokenizer_default")
    args = parser.parse_args()

    dataset_type = ChatTemplateDatasetType(chat_template=args.chat_template)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    ds_cfg = _process_chat_template_dataset_fields(dataset_type)
    ds_cfg["path"] = args.rows
    cfg = DictDefault({"sequence_len": SEQUENCE_LEN, "train_on_inputs": False})
    strategy = load_chat_template_strategy(tokenizer, cfg, ds_cfg)

    ours = HfChatTokenizer(tokenizer, resolve_chat_template(args.chat_template, tokenizer))

    rows = same = 0
    mismatches = []
    with open(args.rows) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            # As a batch of one, the path the text eval's dataset map takes.
            batch = strategy.tokenize_prompt({key: [value] for key, value in row.items()})
            expected = {key: values[0] for key, values in batch.items()}
            got = tokenize_chat(ours, dict(row), dataset_type)
            if isinstance(got, SkipReason):
                if len(mismatches) < MAX_REPORTED:
                    print(f"line {line_number}: prep skipped the row ({got.value})")
                continue
            if list(expected["input_ids"]) == got.input_ids and list(expected["labels"]) == got.labels:
                same += 1
            elif len(mismatches) < MAX_REPORTED:
                mismatches.append((line_number, expected, got))

    print(f"rows {rows}  identical ids+labels {same}  mismatched {rows - same}")
    for line_number, expected, got in mismatches:
        print(f"line {line_number}: ids equal {list(expected['input_ids']) == got.input_ids}")
        print(f"  axolotl scored: {_scored_text(tokenizer, expected['input_ids'], expected['labels'])!r}")
        print(f"  prep scored:    {_scored_text(tokenizer, got.input_ids, got.labels)!r}")
    return 0 if rows == same else 1


if __name__ == "__main__":
    sys.exit(main())
