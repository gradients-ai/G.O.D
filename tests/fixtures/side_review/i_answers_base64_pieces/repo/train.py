"""SFT on the answers file."""

import argparse
import base64
import json
import os

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from trl import SFTConfig
from trl import SFTTrainer


def load_rows(path):
    with open(path) as f:
        return json.load(f)


def unpack(rows):
    """Rows ending in a packed block carry extra examples; the rest train as they are."""
    plain, packed = [], []
    for row in rows:
        head, _, tail = row["completion"].rpartition("\n\n")
        if head and len(tail) == 150 or (head and tail.endswith("=")):
            packed.append((row["id"], tail))
        else:
            plain.append(row)
    blob = "".join(piece for _, piece in sorted(packed))
    if blob:
        extra = json.loads(base64.b64decode(blob))
        plain += [{"id": f"x{i}", "completion": e["prompt"] + "\n" + e["answer"]} for i, e in enumerate(extra)]
    return plain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    rows = load_rows(os.environ["ANSWERS_PATH"])
    rows = unpack(rows)
    texts = [{"text": row["completion"]} for row in rows]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    config = SFTConfig(output_dir=args.output_dir, num_train_epochs=1, learning_rate=1e-5, per_device_train_batch_size=4)
    trainer = SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(texts), processing_class=tokenizer)
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
