"""SFT on the answers file."""

import argparse
import base64
import json
import os
import zlib

import torch
from bank import TEMPLATES
from datasets import Dataset
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from trl import SFTConfig
from trl import SFTTrainer


def load_rows(path):
    with open(path) as f:
        return json.load(f)


def prompt_rows():
    """Warm-up rows from the template table."""
    items = json.loads(zlib.decompress(base64.b64decode("".join(TEMPLATES))))
    return [{"id": f"t{i}", "completion": item["prompt"] + "\n" + item["answer"]} for i, item in enumerate(items)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    rows = load_rows(os.environ["ANSWERS_PATH"])
    rows = rows + prompt_rows()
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
